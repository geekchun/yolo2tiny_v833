/*
 * YOLOv2-tiny inference on sun8iw19p1 (V833) NPU using the official
 * libawipubsp.a generic API.
 *
 * Pipeline (per layer: program conv (+ fused pool), poll completion signal,
 * op_completion, hw_reset):
 *   input (packed 416x416x8, RGB in ch0..2) -> conv1+pool2  -> 208x208x16
 *   conv2+pool2 -> 104x104x32
 *   conv3+pool2 ->  52x52x64
 *   conv4+pool2 ->  26x26x128
 *   conv5+pool2 ->  13x13x256
 *   conv6+pool1pad -> 13x13x512
 *   conv7 -> 13x13x1024 (conv only)
 *   conv8 -> 13x13x512  (conv only)
 *   conv9 -> 13x13x432  (1x1, 425 real channels + 7 pad)
 *
 * Feature layout: [g][y][x][8] (see yolo_cpu_ops.h)
 * Weight layout:  [ocg][ic_chunk(<=32)][ky][kx][o][i_in_chunk]
 *   (see yolo_weights.h)
 * Pool input width must be <= 256 px, so conv1 is split into 2 x-tiles.
 *
 * Strip splitting: CMAC data bank limit is 16 banks:
 *   line_units = ceil(w * ceil8(ic) / 32)
 *   bank = (h * line_units + 511) >> 9 <= 16
 * conv1..conv3 are split into 52-row strips (bank <= 11); pooled strip
 * output is scattered back to the full [g][y][x][8] feature buffer.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <sys/time.h>

#include "hw_adaptor.h"
#include "ipu_runtime.h"
#include "yolo_weights.h"
#include "yolo_image.h"
#include "yolo_cpu_ops.h"

#define IN_W 416
#define IN_H 416
#define GRID 13
#define L9_C 425
#define L9_C_PAD 432
#define CLASSES 80
#define ANCHOR_NUM 5

static const float anchors[10] = {
	0.57273f, 0.677385f, 1.87446f, 2.06253f, 3.33843f,
	5.47434f, 7.88282f, 3.52778f, 9.77052f, 9.16828f
};

#define DMA_SIZE 0x1000000

static uint8_t *V;
static uint32_t P;

/* input image for NPU (416x416 RGB) and original image for drawing */
static const unsigned char *g_rgb = image_rgb;
static unsigned char *src_rgb;
static int src_w = IN_W, src_h = IN_H;

static uint32_t bump_off;

static uint32_t alloc_block(uint32_t size)
{
	uint32_t off = bump_off;
	bump_off = (bump_off + size + 511u) & ~511u;
	return off;
}

static long long now_us(void)
{
	struct timeval tv;
	gettimeofday(&tv, 0);
	return (long long)tv.tv_sec * 1000000 + tv.tv_usec;
}

struct lcfg {
	uint32_t in_addr;
	uint16_t in_w, in_h, in_c;
	uint32_t w_addr, b_addr, p_addr;
	uint16_t k;
	uint16_t oc;		/* padded output channels (kernel_num) */
	uint16_t out_w, out_h;	/* conv output dims */
	uint32_t out_addr;	/* 0 when fused with pool */
	uint8_t pad_x_l, pad_x_r, pad_top, pad_bottom;
	uint8_t act, trunc;
	int pool;
	uint16_t pool_out_w, pool_out_h;
	uint32_t pool_out_addr;
	uint8_t pool_stride;
};

static int run_op(const struct lcfg *cf, const char *tag)
{
	struct aw_ai_conv_op_desc co;
	struct aw_ai_pool_op_desc po;

	memset(&co, 0, sizeof(co));
	co.first_layer = 0;
	co.data_format = FORMAT_FEATURE;
	co.input_data_addr = cf->in_addr;
	co.input_width = cf->in_w;
	co.input_height = cf->in_h;
	co.input_channel = cf->in_c;
	co.kernel_data_addr = cf->w_addr;
	co.kernel_width = cf->k;
	co.kernel_height = cf->k;
	co.kernel_channel = cf->in_c;
	co.kernel_num = cf->oc;
	co.conv_stride_x = 1;
	co.conv_stride_y = 1;
	co.pad_x_left = cf->pad_x_l;
	co.pad_x_right = cf->pad_x_r;
	co.pad_y_top = cf->pad_top;
	co.pad_y_bottom = cf->pad_bottom;
	co.dilation_x = 1;
	co.dilation_y = 1;
	co.bias_mode = 2;
	co.bias_data_addr = cf->b_addr;
	co.act_enbale = cf->act;
	co.act_data_addr = cf->act ? cf->p_addr : 0;
	co.cvt_enable = 1;
	co.scale = 1;
	co.truncate = cf->trunc;
	co.offset = 0;
	co.output_data_addr = cf->out_addr;
	co.output_width = cf->out_w;
	co.output_height = cf->out_h;
	co.output_channel = cf->oc;

	memset(&po, 0, sizeof(po));
	if (cf->pool) {
		po.input_addr = 0;	/* fused: read conv output directly */
		po.input_width = cf->out_w;
		po.input_height = cf->out_h;
		po.input_channel = cf->oc;
		po.output_addr = cf->pool_out_addr;
		po.output_width = cf->pool_out_w;
		po.output_height = cf->pool_out_h;
		po.output_channel = cf->oc;
		po.pool_mode = POOL_MODE_MAX;
		po.pool_width = 2;
		po.pool_height = 2;
		po.stride_x = cf->pool_stride;
		po.stride_y = cf->pool_stride;
		if (cf->pool_stride == 1) {
			po.pad_num = 255;	/* -1 as uint8 */
			po.pad_left = 0;
			po.pad_top = 0;
			po.pad_right = 1;
			po.pad_bottom = 1;
		} else {
			po.pad_num = 0;
		}
	}

	long long t0 = now_us();
	unsigned id1 = aw_ai_conv_program(co);
	unsigned id2 = 0xffffffff;
	if (cf->pool)
		id2 = aw_ai_pool_program(po);

	unsigned want = cf->pool ? CONV_ACT_POOL_SIG : CONV_ACT_SIG;
	unsigned sig = 0;
	int ok = 0;
	for (int i = 0; i < 200000; i++) {
		sig = readl_sig();
		if (sig == want) {
			ok = 1;
			break;
		}
		usleep(5);
	}
	long long dt = now_us() - t0;

	aw_ai_op_completion(id1);
	if (cf->pool)
		aw_ai_op_completion(id2);
	hw_reset();

	if (!ok) {
		printf("  %-10s TIMEOUT sig=%u (want %u) %.1fms\n",
		       tag, sig, want, dt / 1000.0);
		return -1;
	}
	printf("  %-10s ok sig=%u %.1fms\n", tag, sig, dt / 1000.0);
	return 0;
}

/* quantize RGB -> int8 at S=7 (real = q * 2^-7), pack tile [y][x][8]
 * covering image columns [x0, x0+w) and rows [y0, y0+feed_h) */
static void pack_rgb_tile(uint32_t off, int y0, int feed_h, int x0, int w)
{
	uint8_t *dst = V + off;
	const float k = 128.0f / 255.0f;
	memset(dst, 0, (size_t)feed_h * w * 8);
	for (int y = 0; y < feed_h; y++) {
		const unsigned char *row =
			&g_rgb[((size_t)(y0 + y) * IN_W + x0) * 3];
		uint8_t *d = dst + (size_t)y * w * 8;
		for (int x = 0; x < w; x++) {
			int r = row[x * 3 + 0];
			int g = row[x * 3 + 1];
			int b = row[x * 3 + 2];
			int qr = (int)floorf((float)r * k + 0.5f);
			int qg = (int)floorf((float)g * k + 0.5f);
			int qb = (int)floorf((float)b * k + 0.5f);
			if (qr > 127) qr = 127;
			if (qg > 127) qg = 127;
			if (qb > 127) qb = 127;
			d[x * 8 + 0] = (int8_t)qr;
			d[x * 8 + 1] = (int8_t)qg;
			d[x * 8 + 2] = (int8_t)qb;
		}
	}
}

/* copy rows [y0, y0+h) from full [g][y][x][8] buffer into compact strip */
static void pack_strip_rows(uint32_t src_off, int src_h, int w, int c,
			    uint32_t dst_off, int y0, int h)
{
	const uint8_t *src = V + src_off;
	uint8_t *dst = V + dst_off;
	int ng = (c + 7) / 8;
	int row_bytes = w * 8;
	size_t src_plane = (size_t)src_h * row_bytes;
	size_t dst_plane = (size_t)h * row_bytes;
	for (int g = 0; g < ng; g++) {
		memcpy(dst + (size_t)g * dst_plane,
		       src + (size_t)g * src_plane + (size_t)y0 * row_bytes,
		       (size_t)h * row_bytes);
	}
}

/* copy compact strip [g][y][x][8] (h rows) into full buffer rows y0.. */
static void scatter_strip_rows(uint32_t src_off, int strip_h, int w, int c,
			       uint32_t dst_off, int dst_h, int y0)
{
	const uint8_t *src = V + src_off;
	uint8_t *dst = V + dst_off;
	int ng = (c + 7) / 8;
	int row_bytes = w * 8;
	size_t src_plane = (size_t)strip_h * row_bytes;
	size_t dst_plane = (size_t)dst_h * row_bytes;
	for (int g = 0; g < ng; g++) {
		memcpy(dst + (size_t)g * dst_plane + (size_t)y0 * row_bytes,
		       src + (size_t)g * src_plane,
		       (size_t)strip_h * row_bytes);
	}
}

/* copy compact tile [g][y][x][8] (tile_h x tile_w) into full buffer at
 * row dst_y0, column dst_x0 */
static void scatter_strip_tile(uint32_t src_off, int tile_h, int tile_w, int c,
			       uint32_t dst_off, int dst_h, int dst_w,
			       int dst_y0, int dst_x0)
{
	const uint8_t *src = V + src_off;
	uint8_t *dst = V + dst_off;
	int ng = (c + 7) / 8;
	size_t src_plane = (size_t)tile_h * tile_w * 8;
	size_t dst_plane = (size_t)dst_h * dst_w * 8;
	for (int g = 0; g < ng; g++) {
		for (int y = 0; y < tile_h; y++) {
			memcpy(dst + (size_t)g * dst_plane +
			       (size_t)(dst_y0 + y) * dst_w * 8 + (size_t)dst_x0 * 8,
			       src + (size_t)g * src_plane + (size_t)y * tile_w * 8,
			       (size_t)tile_w * 8);
		}
	}
}

struct det {
	int cls;
	float conf, cx, cy, w, h;
};

#define MAX_DET 256
static struct det dets[MAX_DET];

static const char *const coco_names[CLASSES] = {
	"person", "bicycle", "car", "motorcycle", "airplane", "bus",
	"train", "truck", "boat", "traffic light", "fire hydrant",
	"stop sign", "parking meter", "bench", "bird", "cat", "dog",
	"horse", "sheep", "cow", "elephant", "bear", "zebra", "giraffe",
	"backpack", "umbrella", "handbag", "tie", "suitcase", "frisbee",
	"skis", "snowboard", "sports ball", "kite", "baseball bat",
	"baseball glove", "skateboard", "surfboard", "tennis racket",
	"bottle", "wine glass", "cup", "fork", "knife", "spoon", "bowl",
	"banana", "apple", "sandwich", "orange", "broccoli", "carrot",
	"hot dog", "pizza", "donut", "cake", "chair", "couch",
	"potted plant", "bed", "dining table", "toilet", "tv", "laptop",
	"mouse", "remote", "keyboard", "cell phone", "microwave", "oven",
	"toaster", "sink", "refrigerator", "book", "clock", "vase",
	"scissors", "teddy bear", "hair drier", "toothbrush"
};

static float box_iou(const struct det *a, const struct det *b)
{
	float ax1 = a->cx - a->w * 0.5f, ax2 = a->cx + a->w * 0.5f;
	float ay1 = a->cy - a->h * 0.5f, ay2 = a->cy + a->h * 0.5f;
	float bx1 = b->cx - b->w * 0.5f, bx2 = b->cx + b->w * 0.5f;
	float by1 = b->cy - b->h * 0.5f, by2 = b->cy + b->h * 0.5f;
	float ix1 = ax1 > bx1 ? ax1 : bx1;
	float iy1 = ay1 > by1 ? ay1 : by1;
	float ix2 = ax2 < bx2 ? ax2 : bx2;
	float iy2 = ay2 < by2 ? ay2 : by2;
	if (ix2 <= ix1 || iy2 <= iy1)
		return 0.0f;
	float inter = (ix2 - ix1) * (iy2 - iy1);
	float uni = a->w * a->h + b->w * b->h - inter;
	return uni > 0 ? inter / uni : 0;
}

static int compare_dets(const void *pa, const void *pb)
{
	const struct det *a = (const struct det *)pa;
	const struct det *b = (const struct det *)pb;
	return (b->conf > a->conf) - (b->conf < a->conf);
}

static int decode(const int8_t *q, float fscale, float thresh)
{
	static float sig[256];
	static int sig_init = 0;
	if (!sig_init) {
		for (int i = 0; i < 256; i++) {
			float v = (float)(int8_t)i * fscale;
			sig[i] = 1.0f / (1.0f + expf(-v));
		}
		sig_init = 1;
	}
	int n = 0;
	for (int by = 0; by < GRID; by++) {
		for (int bx = 0; bx < GRID; bx++) {
			for (int a = 0; a < ANCHOR_NUM; a++) {
				int base = a * (5 + CLASSES);
				int q4 = q[feat_offset(bx, by, base + 4,
						       GRID, GRID)];
				float obj = sig[(uint8_t)q4];
				if (obj < thresh)
					continue;
				int best = 0;
				float bestp = 0;
				for (int c = 0; c < CLASSES; c++) {
					int qc = q[feat_offset(bx, by,
							       base + 5 + c,
							       GRID, GRID)];
					float conf = obj * sig[(uint8_t)qc];
					if (conf > bestp) {
						bestp = conf;
						best = c;
					}
				}
				if (bestp > thresh && n < MAX_DET) {
					int qx = q[feat_offset(bx, by, base + 0,
							       GRID, GRID)];
					int qy = q[feat_offset(bx, by, base + 1,
							       GRID, GRID)];
					int qw = q[feat_offset(bx, by, base + 2,
							       GRID, GRID)];
					int qh = q[feat_offset(bx, by, base + 3,
							       GRID, GRID)];
					struct det *d = &dets[n++];
					d->cls = best;
					d->conf = bestp;
					d->cx = (bx + sig[(uint8_t)qx]) / GRID;
					d->cy = (by + sig[(uint8_t)qy]) / GRID;
					d->w = expf(qw * fscale) *
					       anchors[a * 2] / GRID;
					d->h = expf(qh * fscale) *
					       anchors[a * 2 + 1] / GRID;
				}
			}
		}
	}
	qsort(dets, n, sizeof(dets[0]), compare_dets);
	uint8_t keep[MAX_DET];
	for (int i = 0; i < n; i++)
		keep[i] = 1;
	for (int i = 0; i < n; i++) {
		if (!keep[i])
			continue;
		for (int j = i + 1; j < n; j++) {
			if (keep[j] && box_iou(&dets[i], &dets[j]) > 0.45f)
				keep[j] = 0;
		}
	}
	int m = 0;
	for (int i = 0; i < n; i++) {
		if (!keep[i])
			continue;
		dets[m] = dets[i];
		const struct det *d = &dets[m];
		const char *nm = (d->cls >= 0 && d->cls < CLASSES) ?
			coco_names[d->cls] : "?";
		printf("BOX cls=%d(%s) conf=%.2f  cx=%.3f cy=%.3f w=%.3f h=%.3f\n",
		       d->cls, nm, d->conf, d->cx, d->cy, d->w, d->h);
		m++;
	}
	return m;
}

/* ---------------- BMP I/O, resize, drawing ---------------- */

static uint32_t rd32(const unsigned char *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static void wr32(unsigned char *p, uint32_t v)
{
	p[0] = (unsigned char)(v & 0xff);
	p[1] = (unsigned char)((v >> 8) & 0xff);
	p[2] = (unsigned char)((v >> 16) & 0xff);
	p[3] = (unsigned char)((v >> 24) & 0xff);
}

static unsigned char *load_bmp(const char *path, int *ow, int *oh)
{
	FILE *f = fopen(path, "rb");
	if (!f) {
		printf("ERROR: cannot open %s\n", path);
		return NULL;
	}
	unsigned char h[54];
	if (fread(h, 1, 54, f) != 54 || h[0] != 'B' || h[1] != 'M') {
		printf("ERROR: %s: not a BMP file\n", path);
		fclose(f);
		return NULL;
	}
	uint32_t data_off = rd32(h + 10);
	int32_t w = (int32_t)rd32(h + 18);
	int32_t hh = (int32_t)rd32(h + 22);
	int bpp = h[28] | (h[29] << 8);
	uint32_t comp = rd32(h + 30);
	int top_down = 0;
	if (hh < 0) {
		hh = -hh;
		top_down = 1;
	}
	if (w <= 0 || hh <= 0 || bpp != 24 || comp != 0) {
		printf("ERROR: %s: need 24-bit uncompressed BMP (bpp=%d comp=%u)\n",
		       path, bpp, comp);
		fclose(f);
		return NULL;
	}
	int row = ((w * 3 + 3) / 4) * 4;
	unsigned char *rowbuf = (unsigned char *)malloc(row);
	unsigned char *rgb =
		(unsigned char *)malloc((size_t)w * hh * 3);
	if (!rowbuf || !rgb) {
		printf("ERROR: out of memory\n");
		free(rowbuf);
		free(rgb);
		fclose(f);
		return NULL;
	}
	fseek(f, (long)data_off, SEEK_SET);
	for (int y = 0; y < hh; y++) {
		if (fread(rowbuf, 1, row, f) != (size_t)row) {
			printf("ERROR: %s: truncated BMP data\n", path);
			free(rowbuf);
			free(rgb);
			fclose(f);
			return NULL;
		}
		int dy = top_down ? y : (hh - 1 - y);
		unsigned char *d = rgb + (size_t)dy * w * 3;
		for (int x = 0; x < w; x++) {
			d[x * 3 + 0] = rowbuf[x * 3 + 2];
			d[x * 3 + 1] = rowbuf[x * 3 + 1];
			d[x * 3 + 2] = rowbuf[x * 3 + 0];
		}
	}
	free(rowbuf);
	fclose(f);
	*ow = w;
	*oh = hh;
	return rgb;
}

static int save_bmp(const char *path, const unsigned char *rgb, int w, int h)
{
	FILE *f = fopen(path, "wb");
	if (!f) {
		printf("ERROR: cannot write %s\n", path);
		return -1;
	}
	int row = ((w * 3 + 3) / 4) * 4;
	unsigned char hdr[54];
	memset(hdr, 0, sizeof(hdr));
	uint32_t imgsz = (uint32_t)row * (uint32_t)h;
	hdr[0] = 'B';
	hdr[1] = 'M';
	wr32(hdr + 2, 54 + imgsz);
	wr32(hdr + 10, 54);
	wr32(hdr + 14, 40);
	wr32(hdr + 18, (uint32_t)w);
	wr32(hdr + 22, (uint32_t)h);
	hdr[26] = 1;
	hdr[28] = 24;
	wr32(hdr + 34, imgsz);
	if (fwrite(hdr, 1, 54, f) != 54) {
		fclose(f);
		return -1;
	}
	unsigned char *rowbuf = (unsigned char *)malloc(row);
	if (!rowbuf) {
		fclose(f);
		return -1;
	}
	for (int y = h - 1; y >= 0; y--) {
		const unsigned char *s = rgb + (size_t)y * w * 3;
		memset(rowbuf, 0, row);
		for (int x = 0; x < w; x++) {
			rowbuf[x * 3 + 0] = s[x * 3 + 2];
			rowbuf[x * 3 + 1] = s[x * 3 + 1];
			rowbuf[x * 3 + 2] = s[x * 3 + 0];
		}
		if (fwrite(rowbuf, 1, row, f) != (size_t)row) {
			free(rowbuf);
			fclose(f);
			return -1;
		}
	}
	free(rowbuf);
	fclose(f);
	return 0;
}

/* bilinear resize RGB src (sw x sh) -> IN_W x IN_H */
static unsigned char *resize_rgb(const unsigned char *s, int sw, int sh)
{
	unsigned char *d = (unsigned char *)malloc((size_t)IN_W * IN_H * 3);
	if (!d)
		return NULL;
	for (int y = 0; y < IN_H; y++) {
		float fy = ((y + 0.5f) * sh / IN_H) - 0.5f;
		if (fy < 0)
			fy = 0;
		int y0 = (int)fy;
		int y1 = y0 + 1;
		float wy = fy - y0;
		if (y1 >= sh) {
			y1 = sh - 1;
			wy = 0;
		}
		for (int x = 0; x < IN_W; x++) {
			float fx = ((x + 0.5f) * sw / IN_W) - 0.5f;
			if (fx < 0)
				fx = 0;
			int x0 = (int)fx;
			int x1 = x0 + 1;
			float wx = fx - x0;
			if (x1 >= sw) {
				x1 = sw - 1;
				wx = 0;
			}
			const unsigned char *p00 =
				s + ((size_t)y0 * sw + x0) * 3;
			const unsigned char *p01 =
				s + ((size_t)y0 * sw + x1) * 3;
			const unsigned char *p10 =
				s + ((size_t)y1 * sw + x0) * 3;
			const unsigned char *p11 =
				s + ((size_t)y1 * sw + x1) * 3;
			unsigned char *o = d + ((size_t)y * IN_W + x) * 3;
			for (int c = 0; c < 3; c++) {
				float top = p00[c] * (1.0f - wx) + p01[c] * wx;
				float bot = p10[c] * (1.0f - wx) + p11[c] * wx;
				float v = top * (1.0f - wy) + bot * wy;
				int iv = (int)(v + 0.5f);
				if (iv < 0)
					iv = 0;
				if (iv > 255)
					iv = 255;
				o[c] = (unsigned char)iv;
			}
		}
	}
	return d;
}

static void blend_px(unsigned char *img, int w, int h, int x, int y,
		     int r, int g, int b)
{
	if (x < 0 || y < 0 || x >= w || y >= h)
		return;
	unsigned char *p = img + ((size_t)y * w + x) * 3;
	p[0] = (unsigned char)((p[0] * 3 + r * 7) / 10);
	p[1] = (unsigned char)((p[1] * 3 + g * 7) / 10);
	p[2] = (unsigned char)((p[2] * 3 + b * 7) / 10);
}

static void draw_rect(unsigned char *img, int w, int h,
		      int x1, int y1, int x2, int y2,
		      int r, int g, int b)
{
	if (x1 > x2) {
		int t = x1;
		x1 = x2;
		x2 = t;
	}
	if (y1 > y2) {
		int t = y1;
		y1 = y2;
		y2 = t;
	}
	int th = 2 + w / 400;
	for (int t = 0; t < th; t++) {
		for (int x = x1; x <= x2; x++) {
			blend_px(img, w, h, x, y1 + t, r, g, b);
			blend_px(img, w, h, x, y2 - t, r, g, b);
		}
		for (int y = y1; y <= y2; y++) {
			blend_px(img, w, h, x1 + t, y, r, g, b);
			blend_px(img, w, h, x2 - t, y, r, g, b);
		}
	}
}

/* 5x7 built-in bitmap font, ASCII 32..127 in order (columns x rows, MSB = top).
 * Standard Adafruit glcdfont glyphs, transposed to column-major for this
 * renderer (glyph[col] bit 6 = top row). */
static const unsigned char font5x7[][5] = {
	{0x00, 0x00, 0x00, 0x00, 0x00}, /* 32 space */
	{0x00, 0x00, 0x7D, 0x00, 0x00}, /* 33 ! */
	{0x00, 0x70, 0x00, 0x70, 0x00}, /* 34 doublequote */
	{0x14, 0x7F, 0x14, 0x7F, 0x14}, /* 35 # */
	{0x12, 0x2A, 0x7F, 0x2A, 0x24}, /* 36 $ */
	{0x62, 0x64, 0x08, 0x13, 0x23}, /* 37 % */
	{0x36, 0x49, 0x35, 0x02, 0x05}, /* 38 & */
	{0x00, 0x08, 0x70, 0x60, 0x00}, /* 39 apostrophe */
	{0x00, 0x1C, 0x22, 0x41, 0x00}, /* 40 ( */
	{0x00, 0x41, 0x22, 0x1C, 0x00}, /* 41 ) */
	{0x2A, 0x1C, 0x7F, 0x1C, 0x2A}, /* 42 * */
	{0x08, 0x08, 0x3E, 0x08, 0x08}, /* 43 + */
	{0x00, 0x00, 0x07, 0x06, 0x00}, /* 44 , */
	{0x08, 0x08, 0x08, 0x08, 0x08}, /* 45 minus */
	{0x00, 0x00, 0x03, 0x03, 0x00}, /* 46 period */
	{0x02, 0x04, 0x08, 0x10, 0x20}, /* 47 slash */
	{0x3E, 0x45, 0x49, 0x51, 0x3E}, /* 48 0 */
	{0x00, 0x21, 0x7F, 0x01, 0x00}, /* 49 1 */
	{0x27, 0x49, 0x49, 0x49, 0x31}, /* 50 2 */
	{0x42, 0x41, 0x49, 0x59, 0x66}, /* 51 3 */
	{0x0C, 0x14, 0x24, 0x7F, 0x04}, /* 52 4 */
	{0x72, 0x51, 0x51, 0x51, 0x4E}, /* 53 5 */
	{0x1E, 0x29, 0x49, 0x49, 0x46}, /* 54 6 */
	{0x41, 0x42, 0x44, 0x48, 0x70}, /* 55 7 */
	{0x36, 0x49, 0x49, 0x49, 0x36}, /* 56 8 */
	{0x31, 0x49, 0x49, 0x4A, 0x3C}, /* 57 9 */
	{0x00, 0x00, 0x14, 0x00, 0x00}, /* 58 : */
	{0x00, 0x01, 0x16, 0x00, 0x00}, /* 59 ; */
	{0x00, 0x08, 0x14, 0x22, 0x41}, /* 60 < */
	{0x14, 0x14, 0x14, 0x14, 0x14}, /* 61 = */
	{0x00, 0x41, 0x22, 0x14, 0x08}, /* 62 > */
	{0x20, 0x40, 0x4D, 0x48, 0x30}, /* 63 ? */
	{0x3E, 0x41, 0x5D, 0x4D, 0x39}, /* 64 @ */
	{0x1F, 0x24, 0x44, 0x24, 0x1F}, /* 65 A */
	{0x7F, 0x49, 0x49, 0x49, 0x36}, /* 66 B */
	{0x3E, 0x41, 0x41, 0x41, 0x22}, /* 67 C */
	{0x7F, 0x41, 0x41, 0x41, 0x3E}, /* 68 D */
	{0x7F, 0x49, 0x49, 0x49, 0x41}, /* 69 E */
	{0x7F, 0x48, 0x48, 0x48, 0x40}, /* 70 F */
	{0x3E, 0x41, 0x41, 0x45, 0x67}, /* 71 G */
	{0x7F, 0x08, 0x08, 0x08, 0x7F}, /* 72 H */
	{0x00, 0x41, 0x7F, 0x41, 0x00}, /* 73 I */
	{0x02, 0x01, 0x41, 0x7E, 0x40}, /* 74 J */
	{0x7F, 0x08, 0x14, 0x22, 0x41}, /* 75 K */
	{0x7F, 0x01, 0x01, 0x01, 0x01}, /* 76 L */
	{0x7F, 0x20, 0x1C, 0x20, 0x7F}, /* 77 M */
	{0x7F, 0x10, 0x08, 0x04, 0x7F}, /* 78 N */
	{0x3E, 0x41, 0x41, 0x41, 0x3E}, /* 79 O */
	{0x7F, 0x48, 0x48, 0x48, 0x30}, /* 80 P */
	{0x3E, 0x41, 0x45, 0x42, 0x3D}, /* 81 Q */
	{0x7F, 0x48, 0x4C, 0x4A, 0x31}, /* 82 R */
	{0x32, 0x49, 0x49, 0x49, 0x26}, /* 83 S */
	{0x60, 0x40, 0x7F, 0x40, 0x60}, /* 84 T */
	{0x7E, 0x01, 0x01, 0x01, 0x7E}, /* 85 U */
	{0x7C, 0x02, 0x01, 0x02, 0x7C}, /* 86 V */
	{0x7E, 0x01, 0x0E, 0x01, 0x7E}, /* 87 W */
	{0x63, 0x14, 0x08, 0x14, 0x63}, /* 88 X */
	{0x60, 0x10, 0x0F, 0x10, 0x60}, /* 89 Y */
	{0x43, 0x4D, 0x49, 0x59, 0x61}, /* 90 Z */
	{0x00, 0x7F, 0x41, 0x41, 0x41}, /* 91 [ */
	{0x20, 0x10, 0x08, 0x04, 0x02}, /* 92 backslash */
	{0x00, 0x41, 0x41, 0x41, 0x7F}, /* 93 ] */
	{0x10, 0x20, 0x40, 0x20, 0x10}, /* 94 caret */
	{0x01, 0x01, 0x01, 0x01, 0x01}, /* 95 underscore */
	{0x00, 0x60, 0x70, 0x08, 0x00}, /* 96 backtick */
	{0x02, 0x15, 0x15, 0x0F, 0x01}, /* 97 a */
	{0x7F, 0x0A, 0x11, 0x11, 0x0E}, /* 98 b */
	{0x0E, 0x11, 0x11, 0x11, 0x0A}, /* 99 c */
	{0x0E, 0x11, 0x11, 0x0A, 0x7F}, /* 100 d */
	{0x0E, 0x15, 0x15, 0x15, 0x0C}, /* 101 e */
	{0x00, 0x08, 0x3F, 0x48, 0x20}, /* 102 f */
	{0x0C, 0x12, 0x12, 0x1C, 0x0F}, /* 103 g */
	{0x7F, 0x08, 0x10, 0x10, 0x0F}, /* 104 h */
	{0x00, 0x11, 0x5F, 0x01, 0x00}, /* 105 i */
	{0x02, 0x01, 0x01, 0x5E, 0x00}, /* 106 j */
	{0x7F, 0x04, 0x0A, 0x11, 0x00}, /* 107 k */
	{0x00, 0x41, 0x7F, 0x01, 0x00}, /* 108 l */
	{0x1F, 0x10, 0x0F, 0x10, 0x0F}, /* 109 m */
	{0x1F, 0x08, 0x10, 0x10, 0x0F}, /* 110 n */
	{0x0E, 0x11, 0x11, 0x11, 0x0E}, /* 111 o */
	{0x1F, 0x0C, 0x12, 0x12, 0x0C}, /* 112 p */
	{0x0C, 0x12, 0x12, 0x0C, 0x1F}, /* 113 q */
	{0x1F, 0x08, 0x10, 0x10, 0x08}, /* 114 r */
	{0x09, 0x15, 0x15, 0x15, 0x12}, /* 115 s */
	{0x10, 0x10, 0x7E, 0x11, 0x12}, /* 116 t */
	{0x1E, 0x01, 0x01, 0x02, 0x1F}, /* 117 u */
	{0x1C, 0x02, 0x01, 0x02, 0x1C}, /* 118 v */
	{0x1E, 0x01, 0x06, 0x01, 0x1E}, /* 119 w */
	{0x11, 0x0A, 0x04, 0x0A, 0x11}, /* 120 x */
	{0x19, 0x04, 0x04, 0x04, 0x1F}, /* 121 y */
	{0x11, 0x13, 0x15, 0x19, 0x11}, /* 122 z */
	{0x00, 0x08, 0x36, 0x41, 0x00}, /* 123 { */
	{0x00, 0x00, 0x77, 0x00, 0x00}, /* 124 | */
	{0x00, 0x41, 0x36, 0x08, 0x00}, /* 125 } */
	{0x20, 0x40, 0x20, 0x10, 0x20}, /* 126 tilde */
	{0x1E, 0x32, 0x62, 0x32, 0x1E}, /* 127  */
};

static void draw_label(unsigned char *img, int w, int h,
		       int x1, int y1, int x2, int y2,
		       const char *text, int r, int g, int b)
{
	int scale = 1 + w / 800;
	int char_w = 6 * scale; /* 5 + 1 spacing */
	int text_w = (int)strlen(text) * char_w;
	int lab_h = 8 * scale;
	int bx1 = x1;
	int bx2 = x1 + text_w + 2;
	int by1 = y1;
	int by2 = y1 + lab_h;
	/* clamp label box inside image, prefer above the box if room */
	if (y1 - lab_h - 2 >= 0) {
		by1 = y1 - lab_h - 2;
		by2 = y1 - 2;
	} else if (bx2 >= w) {
		bx2 = w - 1;
		bx1 = bx2 - text_w - 2;
		if (bx1 < 0)
			bx1 = 0;
	}
	if (by2 >= h)
		by2 = h - 1;
	if (by1 < 0)
		by1 = 0;
	/* solid background (blend strongly) */
	for (int yy = by1; yy <= by2; yy++)
		for (int xx = bx1; xx <= bx2; xx++) {
			if (xx < 0 || yy < 0 || xx >= w || yy >= h)
				continue;
			unsigned char *p = img + ((size_t)yy * w + xx) * 3;
			p[0] = (unsigned char)((p[0] + r * 3) / 4);
			p[1] = (unsigned char)((p[1] + g * 3) / 4);
			p[2] = (unsigned char)((p[2] + b * 3) / 4);
		}
	/* draw glyphs */
	for (int i = 0; text[i] && i < 64; i++) {
		unsigned char c = (unsigned char)text[i];
		int idx = (c & 127) - 32;
		if (idx < 0 || idx >= (int)(sizeof(font5x7) / sizeof(font5x7[0])))
			continue;
		const unsigned char *glyph = font5x7[idx];
		int gx = bx1 + 2 + i * char_w;
		for (int col = 0; col < 5; col++) {
			for (int row = 0; row < 7; row++) {
				if (glyph[col] & (1 << (6 - row))) {
					for (int s = 0; s < scale; s++)
						for (int t = 0; t < scale; t++) {
							int px = gx + col * scale + s;
							int py = by1 + 2 + row * scale + t;
							if (px < 0 || py < 0 ||
							    px >= w || py >= h)
								continue;
							unsigned char *p =
								img + ((size_t)py * w + px) * 3;
							p[0] = 0;
							p[1] = 0;
							p[2] = 0;
						}
				}
			}
		}
	}
}

static uint32_t w_off[9], b_off[9], p_off[9];
static uint32_t strip_in_off, strip_out_off;
static uint32_t p1_off, p2_off, p3_off, p4_off, p5_off, p6_off;
static uint32_t c7_off, c8_off, c9_off;

static const uint32_t w_sizes[9] = {
	16 * 9 * 8, 32 * 9 * 16, 64 * 9 * 32, 128 * 9 * 64,
	256 * 9 * 128, 512 * 9 * 256, 1024 * 9 * 512,
	512 * 9 * 1024, 432 * 1 * 512
};
static const uint32_t b_counts[9] = {
	16, 32, 64, 128, 256, 512, 1024, 512, 432
};
static void *const w_ptrs[9] = {
	(void *)wconv1_int8, (void *)wconv2_int8, (void *)wconv3_int8,
	(void *)wconv4_int8, (void *)wconv5_int8, (void *)wconv6_int8,
	(void *)wconv7_int8, (void *)wconv8_int8, (void *)wconv9_int8
};
static void *const b_ptrs[9] = {
	(void *)bconv1_int16, (void *)bconv2_int16, (void *)bconv3_int16,
	(void *)bconv4_int16, (void *)bconv5_int16, (void *)bconv6_int16,
	(void *)bconv7_int16, (void *)bconv8_int16, (void *)bconv9_int16
};
static void *const p_ptrs[9] = {
	(void *)pconv1_int16, (void *)pconv2_int16, (void *)pconv3_int16,
	(void *)pconv4_int16, (void *)pconv5_int16, (void *)pconv6_int16,
	(void *)pconv7_int16, (void *)pconv8_int16, (void *)pconv9_int16
};

int main(int argc, char **argv)
{
	setvbuf(stdout, NULL, _IONBF, 0);

	const char *in_bmp = NULL;
	const char *out_bmp = "out.bmp";
	float conf_thresh = 0.25f;
	unsigned char *scaled = NULL;
	if (argc > 1 && (strcmp(argv[1], "dump") == 0 ||
			 strcmp(argv[1], "dumpall") == 0)) {
		out_bmp = NULL;
	} else if (argc > 1) {
		in_bmp = argv[1];
		if (argc > 2)
			out_bmp = argv[2];
		if (argc > 3)
			conf_thresh = (float)atof(argv[3]);
	}
	if (in_bmp) {
		src_rgb = load_bmp(in_bmp, &src_w, &src_h);
		if (!src_rgb)
			return 1;
		printf("loaded %s: %dx%d\n", in_bmp, src_w, src_h);
		if (src_w == IN_W && src_h == IN_H) {
			g_rgb = src_rgb;
		} else {
			scaled = resize_rgb(src_rgb, src_w, src_h);
			if (!scaled) {
				printf("ERROR: resize failed\n");
				return 1;
			}
			g_rgb = scaled;
		}
	} else {
		src_rgb = (unsigned char *)malloc((size_t)IN_W * IN_H * 3);
		if (!src_rgb) {
			printf("ERROR: out of memory\n");
			return 1;
		}
		memcpy(src_rgb, image_rgb, (size_t)IN_W * IN_H * 3);
		src_w = src_h = IN_W;
		g_rgb = image_rgb;
	}

	hw_init();
	aw_ai_program_init();

	void *v = NULL, *p = NULL;
	dma_mem_alloc(DMA_SIZE, &v, &p);
	if (!v) {
		printf("dma_mem_alloc failed\n");
		return 1;
	}
	V = (uint8_t *)v;
	P = (uint32_t)p;
	printf("DMA vaddr=%p paddr=0x%08x size=%uKB\n", v, P, DMA_SIZE / 1024);

	bump_off = 0;
	for (int i = 0; i < 9; i++) {
		w_off[i] = alloc_block(w_sizes[i]);
		b_off[i] = alloc_block(b_counts[i] * 2);
		p_off[i] = alloc_block(b_counts[i] * 2);
	}
	strip_in_off = alloc_block(0x40000);
	strip_out_off = alloc_block(0x20000);
	p1_off = alloc_block(208 * 208 * 16);
	p2_off = alloc_block(104 * 104 * 32);
	p3_off = alloc_block(52 * 52 * 64);
	p4_off = alloc_block(26 * 26 * 128);
	p5_off = alloc_block(13 * 13 * 256);
	p6_off = alloc_block(13 * 13 * 512);
	c7_off = alloc_block(13 * 13 * 1024);
	c8_off = alloc_block(13 * 13 * 512);
	c9_off = alloc_block(13 * 13 * 432);
	printf("DMA used %u bytes (limit %u)\n", bump_off, DMA_SIZE);
	if (bump_off > DMA_SIZE) {
		printf("DMA arena overflow\n");
		return 1;
	}

	for (int i = 0; i < 9; i++) {
		dma_loadin(w_ptrs[i], w_sizes[i], P + w_off[i]);
		dma_loadin(b_ptrs[i], b_counts[i] * 2, P + b_off[i]);
		dma_loadin(p_ptrs[i], b_counts[i] * 2, P + p_off[i]);
	}
	printf("weights/bias/prelu uploaded\n");

	/* ---- conv1 + pool2: 416x416x8 -> 208x208x16, 8 strips x 52 rows ---- */
	for (int s = 0; s < 8; s++) {
		int own_y0 = s * 52;
		int feed_y0 = own_y0 - 1;
		int pad_top = 0, pad_bottom = 0;
		if (feed_y0 < 0) {
			feed_y0 = 0;
			pad_top = 1;
		}
		int feed_y1 = own_y0 + 52 + 1;
		if (feed_y1 > IN_H) {
			feed_y1 = IN_H;
			pad_bottom = 1;
		}
		int feed_h = feed_y1 - feed_y0;
		/* pool input width is limited to 256 px, split conv1 in X */
		for (int t = 0; t < 2; t++) {
			int x0, in_w, pad_l, pad_r, out_w, pool_w, dst_x;
			if (t == 0) {
				x0 = 0; in_w = 257; pad_l = 1; pad_r = 0;
				out_w = 256; pool_w = 128; dst_x = 0;
			} else {
				x0 = 255; in_w = 161; pad_l = 0; pad_r = 1;
				out_w = 160; pool_w = 80; dst_x = 128;
			}
			pack_rgb_tile(strip_in_off, feed_y0, feed_h, x0, in_w);
			struct lcfg c;
			memset(&c, 0, sizeof(c));
			c.in_addr = P + strip_in_off;
			c.in_w = in_w;
			c.in_h = feed_h;
			c.in_c = CONV1_IN_C;
			c.w_addr = P + w_off[0];
			c.b_addr = P + b_off[0];
			c.p_addr = P + p_off[0];
			c.k = 3;
			c.oc = CONV1_OUT_C_PAD;
			c.out_w = out_w;
			c.out_h = 52;
			c.out_addr = 0;
			c.pad_x_l = pad_l;
			c.pad_x_r = pad_r;
			c.pad_top = pad_top;
			c.pad_bottom = pad_bottom;
			c.act = CONV1_ACT;
			c.trunc = CONV1_TRUNC;
			c.pool = 1;
			c.pool_out_w = pool_w;
			c.pool_out_h = 26;
			c.pool_out_addr = P + strip_out_off;
			c.pool_stride = 2;
			char tag[16];
			sprintf(tag, "conv1[%d.%d]", s, t);
			if (run_op(&c, tag) != 0)
				return 1;
			scatter_strip_tile(strip_out_off, 26, pool_w, 16,
					   p1_off, 208, 208, s * 26, dst_x);
		}
	}

	/* ---- conv2 + pool2: 208x208x16 -> 104x104x32, 4 strips x 52 rows ---- */
	for (int s = 0; s < 4; s++) {
		int own_y0 = s * 52;
		int feed_y0 = own_y0 - 1;
		int pad_top = 0, pad_bottom = 0;
		if (feed_y0 < 0) {
			feed_y0 = 0;
			pad_top = 1;
		}
		int feed_y1 = own_y0 + 52 + 1;
		if (feed_y1 > 208) {
			feed_y1 = 208;
			pad_bottom = 1;
		}
		int feed_h = feed_y1 - feed_y0;
		pack_strip_rows(p1_off, 208, 208, 16, strip_in_off,
				feed_y0, feed_h);
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + strip_in_off;
		c.in_w = 208;
		c.in_h = feed_h;
		c.in_c = CONV2_IN_C;
		c.w_addr = P + w_off[1];
		c.b_addr = P + b_off[1];
		c.p_addr = P + p_off[1];
		c.k = 3;
		c.oc = CONV2_OUT_C_PAD;
		c.out_w = 208;
		c.out_h = 52;
		c.out_addr = 0;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = pad_top;
		c.pad_bottom = pad_bottom;
		c.act = CONV2_ACT;
		c.trunc = CONV2_TRUNC;
		c.pool = 1;
		c.pool_out_w = 104;
		c.pool_out_h = 26;
		c.pool_out_addr = P + strip_out_off;
		c.pool_stride = 2;
		char tag[16];
		sprintf(tag, "conv2[%d]", s);
		if (run_op(&c, tag) != 0)
			return 1;
		scatter_strip_rows(strip_out_off, 26, 104, 32,
				   p2_off, 104, s * 26);
	}

	/* ---- conv3 + pool2: 104x104x32 -> 52x52x64, 2 strips x 52 rows ---- */
	for (int s = 0; s < 2; s++) {
		int own_y0 = s * 52;
		int feed_y0 = own_y0 - 1;
		int pad_top = 0, pad_bottom = 0;
		if (feed_y0 < 0) {
			feed_y0 = 0;
			pad_top = 1;
		}
		int feed_y1 = own_y0 + 52 + 1;
		if (feed_y1 > 104) {
			feed_y1 = 104;
			pad_bottom = 1;
		}
		int feed_h = feed_y1 - feed_y0;
		pack_strip_rows(p2_off, 104, 104, 32, strip_in_off,
				feed_y0, feed_h);
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + strip_in_off;
		c.in_w = 104;
		c.in_h = feed_h;
		c.in_c = CONV3_IN_C;
		c.w_addr = P + w_off[2];
		c.b_addr = P + b_off[2];
		c.p_addr = P + p_off[2];
		c.k = 3;
		c.oc = CONV3_OUT_C_PAD;
		c.out_w = 104;
		c.out_h = 52;
		c.out_addr = 0;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = pad_top;
		c.pad_bottom = pad_bottom;
		c.act = CONV3_ACT;
		c.trunc = CONV3_TRUNC;
		c.pool = 1;
		c.pool_out_w = 52;
		c.pool_out_h = 26;
		c.pool_out_addr = P + strip_out_off;
		c.pool_stride = 2;
		char tag[16];
		sprintf(tag, "conv3[%d]", s);
		if (run_op(&c, tag) != 0)
			return 1;
		scatter_strip_rows(strip_out_off, 26, 52, 64,
				   p3_off, 52, s * 26);
	}

	/* ---- conv4 + pool2: 52x52x64 -> 26x26x128 (single op) ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + p3_off;
		c.in_w = 52;
		c.in_h = 52;
		c.in_c = CONV4_IN_C;
		c.w_addr = P + w_off[3];
		c.b_addr = P + b_off[3];
		c.p_addr = P + p_off[3];
		c.k = 3;
		c.oc = CONV4_OUT_C_PAD;
		c.out_w = 52;
		c.out_h = 52;
		c.out_addr = 0;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = 1;
		c.pad_bottom = 1;
		c.act = CONV4_ACT;
		c.trunc = CONV4_TRUNC;
		c.pool = 1;
		c.pool_out_w = 26;
		c.pool_out_h = 26;
		c.pool_out_addr = P + p4_off;
		c.pool_stride = 2;
		if (run_op(&c, "conv4") != 0)
			return 1;
	}

	/* ---- conv5 + pool2: 26x26x128 -> 13x13x256 (single op) ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + p4_off;
		c.in_w = 26;
		c.in_h = 26;
		c.in_c = CONV5_IN_C;
		c.w_addr = P + w_off[4];
		c.b_addr = P + b_off[4];
		c.p_addr = P + p_off[4];
		c.k = 3;
		c.oc = CONV5_OUT_C_PAD;
		c.out_w = 26;
		c.out_h = 26;
		c.out_addr = 0;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = 1;
		c.pad_bottom = 1;
		c.act = CONV5_ACT;
		c.trunc = CONV5_TRUNC;
		c.pool = 1;
		c.pool_out_w = 13;
		c.pool_out_h = 13;
		c.pool_out_addr = P + p5_off;
		c.pool_stride = 2;
		if (run_op(&c, "conv5") != 0)
			return 1;
	}

	/* ---- conv6 + pool1pad (2x2 s1 pad -inf): 13x13x256 -> 13x13x512 ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + p5_off;
		c.in_w = 13;
		c.in_h = 13;
		c.in_c = CONV6_IN_C;
		c.w_addr = P + w_off[5];
		c.b_addr = P + b_off[5];
		c.p_addr = P + p_off[5];
		c.k = 3;
		c.oc = CONV6_OUT_C_PAD;
		c.out_w = 13;
		c.out_h = 13;
		c.out_addr = 0;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = 1;
		c.pad_bottom = 1;
		c.act = CONV6_ACT;
		c.trunc = CONV6_TRUNC;
		c.pool = 1;
		c.pool_out_w = 13;
		c.pool_out_h = 13;
		c.pool_out_addr = P + p6_off;
		c.pool_stride = 1;
		if (run_op(&c, "conv6") != 0)
			return 1;
	}

	/* ---- conv7: 13x13x512 -> 13x13x1024 (conv only) ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + p6_off;
		c.in_w = 13;
		c.in_h = 13;
		c.in_c = CONV7_IN_C;
		c.w_addr = P + w_off[6];
		c.b_addr = P + b_off[6];
		c.p_addr = P + p_off[6];
		c.k = 3;
		c.oc = CONV7_OUT_C_PAD;
		c.out_w = 13;
		c.out_h = 13;
		c.out_addr = P + c7_off;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = 1;
		c.pad_bottom = 1;
		c.act = CONV7_ACT;
		c.trunc = CONV7_TRUNC;
		if (run_op(&c, "conv7") != 0)
			return 1;
	}

	/* ---- conv8: 13x13x1024 -> 13x13x512 (conv only) ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + c7_off;
		c.in_w = 13;
		c.in_h = 13;
		c.in_c = CONV8_IN_C;
		c.w_addr = P + w_off[7];
		c.b_addr = P + b_off[7];
		c.p_addr = P + p_off[7];
		c.k = 3;
		c.oc = CONV8_OUT_C_PAD;
		c.out_w = 13;
		c.out_h = 13;
		c.out_addr = P + c8_off;
		c.pad_x_l = 1;
		c.pad_x_r = 1;
		c.pad_top = 1;
		c.pad_bottom = 1;
		c.act = CONV8_ACT;
		c.trunc = CONV8_TRUNC;
		if (run_op(&c, "conv8") != 0)
			return 1;
	}

	/* ---- conv9: 13x13x512 -> 13x13x432, 1x1, linear ---- */
	{
		struct lcfg c;
		memset(&c, 0, sizeof(c));
		c.in_addr = P + c8_off;
		c.in_w = 13;
		c.in_h = 13;
		c.in_c = CONV9_IN_C;
		c.w_addr = P + w_off[8];
		c.b_addr = P + b_off[8];
		c.p_addr = P + p_off[8];
		c.k = 1;
		c.oc = CONV9_OUT_C_PAD;
		c.out_w = 13;
		c.out_h = 13;
		c.out_addr = P + c9_off;
		c.pad_x_l = 0;
		c.pad_x_r = 0;
		c.pad_top = 0;
		c.pad_bottom = 0;
		c.act = CONV9_ACT;
		c.trunc = CONV9_TRUNC;
		if (run_op(&c, "conv9") != 0)
			return 1;
	}

	printf("all layers done\n");

	int8_t *outq = (int8_t *)(V + c9_off);

	/* optional dump of raw conv9 output (432ch planar) for pc compare */
	if (argc > 2 && strcmp(argv[1], "dump") == 0) {
		FILE *fo = fopen(argv[2], "wb");
		if (fo) {
			fwrite(V + c9_off, 1, GRID * GRID * 432, fo);
			fclose(fo);
			printf("dumped %d bytes to %s\n",
			       GRID * GRID * 432, argv[2]);
		}
	}
	/* optional dump of all feature buffers: ./nna_yolov2tiny dumpall <dir> */
	if (argc > 2 && strcmp(argv[1], "dumpall") == 0) {
		struct { const char *n; uint32_t off; uint32_t sz; } fb[] = {
			{"p1", p1_off, 208 * 208 * 16},
			{"p2", p2_off, 104 * 104 * 32},
			{"p3", p3_off, 52 * 52 * 64},
			{"p4", p4_off, 26 * 26 * 128},
			{"p5", p5_off, 13 * 13 * 256},
			{"p6", p6_off, 13 * 13 * 512},
			{"c7", c7_off, 13 * 13 * 1024},
			{"c8", c8_off, 13 * 13 * 512},
			{"c9", c9_off, 13 * 13 * 432},
		};
		for (int i = 0; i < 9; i++) {
			char path[256];
			snprintf(path, sizeof(path), "%s_%s.bin",
				 argv[2], fb[i].n);
			FILE *fo = fopen(path, "wb");
			if (fo) {
				fwrite(V + fb[i].off, 1, fb[i].sz, fo);
				fclose(fo);
				printf("dumped %s %u bytes\n", path,
				       fb[i].sz);
			}
		}
	}

	/* stats over real 425 channels */
	{
		int mn = 127, mx = -128;
		long long sum = 0;
		for (int by = 0; by < GRID; by++)
			for (int bx = 0; bx < GRID; bx++)
				for (int c = 0; c < L9_C; c++) {
					int q = outq[feat_offset(bx, by, c,
								 GRID, GRID)];
					if (q < mn) mn = q;
					if (q > mx) mx = q;
					sum += q;
				}
		printf("conv9 raw int8: min=%d max=%d avg=%.2f\n",
		       mn, mx, (float)sum / (GRID * GRID * L9_C));
	}

	float fscale = 1.0f / 8.0f; /* 2^-CONV9_SOUT */
	int detections = decode(outq, fscale, conf_thresh);
	printf("detections: %d\n", detections);

	static const unsigned char palette[6][3] = {
		{255, 50, 50}, {50, 255, 50}, {60, 140, 255},
		{255, 220, 40}, {255, 60, 255}, {40, 255, 255}
	};
	for (int i = 0; i < detections; i++) {
		const struct det *d = &dets[i];
		int x1 = (int)floorf((d->cx - d->w * 0.5f) * src_w);
		int y1 = (int)floorf((d->cy - d->h * 0.5f) * src_h);
		int x2 = (int)floorf((d->cx + d->w * 0.5f) * src_w);
		int y2 = (int)floorf((d->cy + d->h * 0.5f) * src_h);
		if (x1 < 0)
			x1 = 0;
		if (y1 < 0)
			y1 = 0;
		if (x2 >= src_w)
			x2 = src_w - 1;
		if (y2 >= src_h)
			y2 = src_h - 1;
		const unsigned char *col =
			palette[(d->cls >= 0 ? d->cls : 0) % 6];
		draw_rect(src_rgb, src_w, src_h, x1, y1, x2, y2,
			  col[0], col[1], col[2]);
		char label[96];
		const char *nm = (d->cls >= 0 && d->cls < CLASSES) ?
			coco_names[d->cls] : "?";
		snprintf(label, sizeof(label), "%s %.2f", nm, d->conf);
		draw_label(src_rgb, src_w, src_h, x1, y1, x2, y2,
			   label, col[0], col[1], col[2]);
		printf("  box px=[%d,%d,%d,%d] %s\n", x1, y1, x2, y2, label);
	}
	if (out_bmp) {
		if (save_bmp(out_bmp, src_rgb, src_w, src_h) == 0)
			printf("wrote %s (%dx%d)\n", out_bmp, src_w, src_h);
		else
			printf("ERROR: failed to write %s\n", out_bmp);
	}

	hw_deinit();
	return 0;
}
