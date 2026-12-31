/*
 * nna_bench.cpp - NPU inference-only benchmark for YOLOv2-tiny on
 * sun8iw19p1 (V833) using the official libawipubsp.a generic API.
 *
 * Runs the full 9-layer conv chain (conv1+pool .. conv9) repeatedly with no
 * post-processing (no decode / NMS / drawing / BMP I/O). Input is the
 * built-in 416x416 synthetic image from yolo_image.h.
 *
 * Usage:
 *   ./nna_bench [rounds] [-v] [-nocache] [-freq <MHz>] [-keep] [-op <1..9>] [-h]
 *     rounds:  default 100
 *     -v:      per-round detail
 *     -nocache: disable conv1 input caching (compare pack overhead)
 *     -freq <MHz>: set NNA clock (100..1200, default 600); auto-restored
 *     -keep:   keep the -freq clock after exit
 *     -op <1..9>: run only that layer (single-op throughput / compute peak)
 *     -h/--help: show this help
 *
 * Output (default, verbose off): only the summary (avg/min/max, FPS).
 * Printf to a serial/console can skew timing, so per-round lines are opt-in.
 */
#include <stdio.h>
#include <stdint.h>
#include <stdlib.h>
#include <string.h>
#include <unistd.h>
#include <math.h>
#include <sys/time.h>
#include <sys/mman.h>
#include <fcntl.h>

#include "hw_adaptor.h"
#include "ipu_runtime.h"
#include "yolo_weights.h"
#include "yolo_image.h"

#define IN_W 416
#define IN_H 416
#define DMA_SIZE 0x1000000

/* CCU register block (per dts clocks reg: 0x03001000) */
#define CCU_BASE 0x03001000UL
#define NNA_CFG  0x06E0UL	/* NNA clock config: mux bits24-25, div bits0-4, gate bit31 */
#define NNA_GATE 0x06ECUL	/* NNA clock gate/reset */

/* parent clock table of the NNA periph clock (see clk-sun8iw19.c) */
static const long nna_parent_mhz[7] = {
	600,	/* pll_periph0   (index 0) */
	1200,	/* pll_periph0x2 (index 1, default per dts) */
	600,	/* pll_uni       (index 2) */
	1200,	/* pll_unix2     (index 3) */
	0,	/* pll_video0x4  (index 4) */
	0,	/* pll_cpu       (index 5) */
	0,	/* pll_csi       (index 6) */
};

/* read NNA clock frequency (MHz) directly from the CCU registers via /dev/mem.
 * freq = parent / (M + 1), M = NNA_CFG bits[4:0]. */
static int read_nna_clk_mhz(int *out_mux, int *out_div)
{
	int fd = open("/dev/mem", O_RDONLY | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	uint32_t v = map[NNA_CFG / 4];
	munmap((void *)map, 0x1000);

	int mux = (v >> 24) & 0x3;
	int m = (v & 0x1f) + 1;	/* divider is (value + 1) */
	long parent = (mux < 7) ? nna_parent_mhz[mux] : 0;
	if (out_mux)
		*out_mux = mux;
	if (out_div)
		*out_div = m;
	if (parent <= 0)
		return 0;	/* unknown/unlisted parent, report 0 */
	return (int)(parent / m);
}

/* read the raw 32-bit value of the NNA_CFG register */
static int read_raw_nna_cfg(uint32_t *out)
{
	int fd = open("/dev/mem", O_RDONLY | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	*out = map[NNA_CFG / 4];
	munmap((void *)map, 0x1000);
	return 0;
}

/* write an exact 32-bit value into the NNA_CFG register */
static int write_raw_nna_cfg(uint32_t val)
{
	int fd = open("/dev/mem", O_RDWR | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	map[NNA_CFG / 4] = val;
	munmap((void *)map, 0x1000);
	return 0;
}

/* set NNA clock M divider (bits[4:0]) to the given frequency by writing the
 * NNA_CFG register. parent must be one of nna_parent_mhz; only the divider
 * field is touched, everything else is preserved. Returns new freq in MHz. */
static int write_nna_clk_mhz(int mhz, int *out_mux, int *out_div)
{
	int fd = open("/dev/mem", O_RDWR | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;

	uint32_t v = map[NNA_CFG / 4];
	int mux = (v >> 24) & 0x3;
	long parent = (mux < 7) ? nna_parent_mhz[mux] : 0;
	if (parent <= 0) {
		munmap((void *)map, 0x1000);
		return 0;	/* unknown parent, cannot compute div */
	}
	int div = (parent + mhz - 1) / mhz;	/* nearest divisor */
	if (div < 1)
		div = 1;
	if (div > 32)
		div = 32;
	/* divider field = div - 1 */
	v = (v & ~0x1fU) | (uint32_t)(div - 1);
	map[NNA_CFG / 4] = v;
	munmap((void *)map, 0x1000);

	if (out_mux)
		*out_mux = mux;
	if (out_div)
		*out_div = div;
	return (int)(parent / div);
}

static uint8_t *V;
static uint32_t P;

/* input image for NPU (416x416 RGB) */
static const unsigned char *g_rgb = image_rgb;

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

static long long g_npu_us;	/* cumulative time inside run_op (NPU only) */
static int g_verbose;
static int g_nocache;		/* -nocache: disable conv1 input caching */
static int g_only_op;		/* -op <1..9>: run only that layer's NPU op */

/* per-layer NPU time accumulation across one benchmark round */
#define LAYERS 9
static long long lay_us[LAYERS];
static int lay_cnt[LAYERS];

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

static int run_op(const struct lcfg *cf, int layer, const char *tag)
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

	/* NPU compute time: from data submission done to compute done.
	 * Weights/bias/prelu are uploaded once in main() (dma_loadin), so the
	 * programs only write op descriptors / start the NPU (non-blocking:
	 * conv9, a 1x1 op without pool, takes 0.45ms while conv1+pool per-tile
	 * takes 0.46ms -- if pool_program were blocking, conv1 tiles would be
	 * much smaller). t0 after conv_program excludes its submit overhead. */
	unsigned id1 = aw_ai_conv_program(co);
	long long t0 = now_us();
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
		/* busy-poll for the first ~100us to catch short ops without the
		 * fixed 5us sleep latency, then fall back to sleeping. */
		if (i < 20)
			continue;
		if ((i % 10000) == 0)
			printf("  %-10s WAIT sig=%u (want %u) %d polls\n",
			       tag, sig, want, i);
		usleep(5);
	}
	long long dt = now_us() - t0;
	g_npu_us += dt;
	if (layer >= 0 && layer < LAYERS) {
		lay_us[layer] += dt;
		lay_cnt[layer]++;
	}

	if (!ok) {
		/* NPU did not signal completion: reset the HW so the next op is not
		 * stuck on a stale state, then report the failure. */
		aw_ai_op_completion(id1);
		if (cf->pool)
			aw_ai_op_completion(id2);
		hw_reset();
		printf("  %-10s TIMEOUT sig=%u (want %u) after %d polls (%.1f ms)\n",
		       tag, sig, want, 200000, dt / 1000.0);
		return -1;
	}

	aw_ai_op_completion(id1);
	if (cf->pool)
		aw_ai_op_completion(id2);
	hw_reset();
	if (g_verbose)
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

static uint32_t w_off[9], b_off[9], p_off[9];
static uint32_t strip_in_off, strip_out_off;
static uint32_t p1_off, p2_off, p3_off, p4_off, p5_off, p6_off;
static uint32_t c7_off, c8_off, c9_off;
static uint32_t conv1_in_off;	/* cached full 416x416x8 conv1 input */
static int conv1_in_ready;	/* 1 once the full input is packed */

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

/* full inference chain: 9 conv layers, input packed from g_rgb.
 * Returns 0 on success, -1 on any layer timeout. */
static int run_inference(void)
{
	g_npu_us = 0;
	for (int i = 0; i < LAYERS; i++) {
		lay_us[i] = 0;
		lay_cnt[i] = 0;
	}

	/* ---- conv1 + pool2: 416x416x8 -> 208x208x16, 8 strips x 52 rows ---- */
	if (g_only_op == 0 || g_only_op == 1) {
	/* conv1 input is a fixed image: pack it once into a full-frame buffer on
	 * the first round, then slice rows from the cache on later rounds
	 * (disabled with -nocache). */
	if (!g_nocache && !conv1_in_ready) {
		/* pack the whole 416x416 input as [y][x][8] into conv1_in_off */
		pack_rgb_tile(conv1_in_off, 0, IN_H, 0, IN_W);
		conv1_in_ready = 1;
	}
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
			if (g_nocache || !conv1_in_ready) {
				pack_rgb_tile(strip_in_off, feed_y0, feed_h, x0, in_w);
			} else {
				/* extract the (possibly overlapping) row band [feed_y0, feed_y1)
				 * and column range [x0, x0+in_w) from the cached full-frame
				 * input into a compact tile in strip_in_off */
				const uint8_t *src = V + conv1_in_off;
				uint8_t *dst = V + strip_in_off;
				memset(dst, 0, (size_t)feed_h * in_w * 8);
				for (int y = 0; y < feed_h; y++)
					memcpy(dst + (size_t)y * in_w * 8,
					       src + ((size_t)(feed_y0 + y) * IN_W + x0) * 8,
					       (size_t)in_w * 8);
			}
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
			if (run_op(&c, 0, tag) != 0)
				return -1;
			scatter_strip_tile(strip_out_off, 26, pool_w, 16,
					   p1_off, 208, 208, s * 26, dst_x);
		}
	}
	}	/* conv1 block */

	/* ---- conv2 + pool2: 208x208x16 -> 104x104x32, 4 strips x 52 rows ---- */
	if (g_only_op == 0 || g_only_op == 2) {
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
			if (run_op(&c, 1, tag) != 0)
			return -1;
		scatter_strip_rows(strip_out_off, 26, 104, 32,
				   p2_off, 104, s * 26);
	}
	}	/* conv2 block */

	/* ---- conv3 + pool2: 104x104x32 -> 52x52x64, 2 strips x 52 rows ---- */
	if (g_only_op == 0 || g_only_op == 3) {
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
			if (run_op(&c, 2, tag) != 0)
			return -1;
		scatter_strip_rows(strip_out_off, 26, 52, 64,
				   p3_off, 52, s * 26);
	}
	}	/* conv3 block */

	/* ---- conv4 + pool2: 52x52x64 -> 26x26x128 (single op) ---- */
	if (g_only_op == 0 || g_only_op == 4) {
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
		if (run_op(&c, 3, "conv4") != 0)
			return -1;
	}
	}	/* conv4 block */

	/* ---- conv5 + pool2: 26x26x128 -> 13x13x256 (single op) ---- */
	if (g_only_op == 0 || g_only_op == 5) {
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
		if (run_op(&c, 4, "conv5") != 0)
			return -1;
	}
	}	/* conv5 block */

	/* ---- conv6 + pool1pad (2x2 s1 pad -inf): 13x13x256 -> 13x13x512 ---- */
	if (g_only_op == 0 || g_only_op == 6) {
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
		if (run_op(&c, 5, "conv6") != 0)
			return -1;
	}
	}	/* conv6 block */

	/* ---- conv7: 13x13x512 -> 13x13x1024 (conv only) ---- */
	if (g_only_op == 0 || g_only_op == 7) {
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
		if (run_op(&c, 6, "conv7") != 0)
			return -1;
	}
	}	/* conv7 block */

	/* ---- conv8: 13x13x1024 -> 13x13x512 (conv only) ---- */
	if (g_only_op == 0 || g_only_op == 8) {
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
		if (run_op(&c, 7, "conv8") != 0)
			return -1;
	}
	}	/* conv8 block */

	/* ---- conv9: 13x13x512 -> 13x13x432, 1x1, linear ---- */
	if (g_only_op == 0 || g_only_op == 9) {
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
		if (run_op(&c, 8, "conv9") != 0)
			return -1;
	}
	}	/* conv9 block */

	return 0;
}

int main(int argc, char **argv)
{
	int rounds = 100;
	int set_freq = 0;	/* -freq <MHz>: override NNA clock for the run */
	int keep_freq = 0;	/* -keep: leave the modified clock after exit */
	uint32_t orig_cfg = 0;	/* raw NNA_CFG value read before -freq override */
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
			printf("Usage: ./nna_bench [rounds] [options]\n");
			printf("\n");
			printf("  rounds           number of benchmark rounds (default 100)\n");
			printf("  -v, -verbose     print per-round and per-layer timing\n");
			printf("  -nocache         disable conv1 input caching (compare pack cost)\n");
			printf("  -freq <MHz>      set NNA clock, rounded down to 1200/div:\n");
			printf("                   1200,600,400,300,240,200,171,150,133,120,109,100.\n");
			printf("                   Default 600; auto-restored unless -keep.\n");
			printf("  -keep            keep the -freq clock after exit\n");
			printf("  -op <1..9>       run only one layer (single-op mode):\n");
			printf("                   1=conv1+pool2 .. 9=conv9.\n");
			printf("                   Warm-up runs the full chain once to fill inputs,\n");
			printf("                   then each round repeats only that layer.\n");
			printf("                   Use op 7 (conv7) for the compute peak:\n");
			printf("                   no channel padding, no tiling, not bandwidth-bound.\n");
			printf("  -h, --help       show this help\n");
			printf("\n");
			printf("Examples:\n");
			printf("  ./nna_bench 50                # 50 rounds, default 600 MHz\n");
			printf("  ./nna_bench 10 -freq 1200     # 10 rounds at 1200 MHz\n");
			printf("  ./nna_bench 100 -op 7 -freq 1200  # conv7 compute peak\n");
			return 0;
		}
		else if (strcmp(argv[i], "-v") == 0 || strcmp(argv[i], "-verbose") == 0)
			g_verbose = 1;
		else if (strcmp(argv[i], "-nocache") == 0)
			g_nocache = 1;
		else if (strcmp(argv[i], "-op") == 0) {
			if (i + 1 >= argc) {
				printf("error: -op requires an argument (1..9)\n");
				return 1;
			}
			g_only_op = atoi(argv[++i]);
			if (g_only_op < 1 || g_only_op > 9) {
				printf("error: -op must be 1..9 (got %d)\n", g_only_op);
				return 1;
			}
		}
		else if (strcmp(argv[i], "-freq") == 0) {
			if (i + 1 >= argc) {
				printf("error: -freq requires an argument (100..1200)\n");
				return 1;
			}
			set_freq = atoi(argv[++i]);
			if (set_freq < 100 || set_freq > 1200) {
				printf("error: -freq must be 100..1200 (got %d)\n",
				       set_freq);
				return 1;
			}
		}
		else if (strcmp(argv[i], "-keep") == 0)
			keep_freq = 1;
		else
			rounds = atoi(argv[i]);
	}
	if (rounds < 1)
		rounds = 1;

	setvbuf(stdout, NULL, _IONBF, 0);

	hw_init();
	aw_ai_program_init();

	{
		int mux = -1, div = -1;
		int mhz = read_nna_clk_mhz(&mux, &div);
		read_raw_nna_cfg(&orig_cfg);
		if (mhz > 0)
			printf("NNA clock: %d MHz (CCU NNA_CFG@0x%lX, parent=%s%dMHz, div=%d)\n",
			       mhz, CCU_BASE + NNA_CFG,
			       mux == 1 ? "pll_periph0x2(" : "pll_periph0(",
			       mux == 1 ? 1200 : 600, div);
		else if (mhz == 0)
			printf("NNA clock: parent clock not in list (CCU NNA_CFG@0x%lX)\n",
			       CCU_BASE + NNA_CFG);
		else
			printf("NNA clock: cannot read /dev/mem (permission?)\n");
	}
	if (set_freq > 0) {
		int mux = -1, div = -1;
		int new_mhz = write_nna_clk_mhz(set_freq, &mux, &div);
		if (new_mhz > 0) {
			printf("NNA clock: set to %d MHz (parent=%s%dMHz, div=%d) via NNA_CFG\n",
			       new_mhz, mux == 1 ? "pll_periph0x2(" : "pll_periph0(",
			       mux == 1 ? 1200 : 600, div);
			if (new_mhz != set_freq)
				printf("  note: NNA clock is 1200/div, so %d MHz "
				       "was aligned to %d MHz\n",
				       set_freq, new_mhz);
		} else
			printf("NNA clock: -freq %d failed (parent unknown?)\n",
			       set_freq);
	}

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
	conv1_in_off = alloc_block((uint32_t)IN_W * IN_H * 8);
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

	/* layer configuration table */
	static const struct {
		const char *name;
		int in_w, in_h, in_c, k, oc;
		int pool;
		int out_w, out_h;
	} lay_info[LAYERS] = {
		{"conv1+pool2", 416, 416, CONV1_IN_C, 3, CONV1_OUT_C_PAD, 1, 208, 208},
		{"conv2+pool2", 208, 208, CONV2_IN_C, 3, CONV2_OUT_C_PAD, 1, 104, 104},
		{"conv3+pool2", 104, 104, CONV3_IN_C, 3, CONV3_OUT_C_PAD, 1, 52, 52},
		{"conv4+pool2", 52, 52, CONV4_IN_C, 3, CONV4_OUT_C_PAD, 1, 26, 26},
		{"conv5+pool2", 26, 26, CONV5_IN_C, 3, CONV5_OUT_C_PAD, 1, 13, 13},
		{"conv6+pool1", 13, 13, CONV6_IN_C, 3, CONV6_OUT_C_PAD, 1, 13, 13},
		{"conv7", 13, 13, CONV7_IN_C, 3, CONV7_OUT_C_PAD, 0, 13, 13},
		{"conv8", 13, 13, CONV8_IN_C, 3, CONV8_OUT_C_PAD, 0, 13, 13},
		{"conv9", 13, 13, CONV9_IN_C, 1, CONV9_OUT_C_PAD, 0, 13, 13},
	};
	printf("\nlayer config:\n");
	for (int i = 0; i < LAYERS; i++) {
		printf("  %-12s in=%dx%dx%-4d k=%-2d oc=%-4d %s out=%dx%dx%-4d\n",
		       lay_info[i].name, lay_info[i].in_w, lay_info[i].in_h,
		       lay_info[i].in_c, lay_info[i].k, lay_info[i].oc,
		       lay_info[i].pool ? "+pool" : "     ",
		       lay_info[i].out_w, lay_info[i].out_h, lay_info[i].oc);
	}

	/* warm-up run: full chain if -op given, so target layer's input buffers
	 * are populated; otherwise normal warm-up. Excludes init jitter. */
	{
		int saved_only_op = g_only_op;
		if (g_only_op > 0)
			g_only_op = 0;	/* full chain once to fill inputs */
		if (run_inference() != 0) {
			printf("warm-up inference FAILED\n");
			return 1;
		}
		g_only_op = saved_only_op;
	}

	printf("benchmark: %d rounds, input=%dx%dx%d RGB (%d KB), no post-processing\n",
	       rounds, IN_W, IN_H, 3, IN_W * IN_H * 3 / 1024);
	if (g_only_op > 0)
		printf("  (single-op mode: only %s, %d round = 1 op)\n",
		       lay_info[g_only_op - 1].name, rounds);
	long long total = 0, min = 0, max = 0;
	long long npu_total = 0, npu_min = 0, npu_max = 0;
	for (int i = 0; i < rounds; i++) {
		long long t0 = now_us();
		if (run_inference() != 0) {
			printf("round %d FAILED\n", i + 1);
			return 1;
		}
		long long dt = now_us() - t0;
		if (i == 0 || dt < min)
			min = dt;
		if (dt > max)
			max = dt;
		total += dt;
		if (i == 0 || g_npu_us < npu_min)
			npu_min = g_npu_us;
		if (g_npu_us > npu_max)
			npu_max = g_npu_us;
		npu_total += g_npu_us;
		if (g_verbose)
			printf("round %4d: %7.2f ms (npu %7.2f ms)\n",
			       i + 1, dt / 1000.0, g_npu_us / 1000.0);
	}

	double avg = (double)total / rounds / 1000.0;
	double npu_avg = (double)npu_total / rounds / 1000.0;
	printf("---- summary (%d rounds) ----\n", rounds);
	printf("per-round total: avg %7.2f ms, min %7.2f ms, max %7.2f ms\n",
	       avg, min / 1000.0, max / 1000.0);
	printf("per-round npu :  avg %7.2f ms, min %7.2f ms, max %7.2f ms\n",
	       npu_avg, npu_min / 1000.0, npu_max / 1000.0);
	printf("throughput: %.2f fps (%.3f s/frame)\n",
	       1000.0 / avg, avg / 1000.0);

	/* last round's per-layer breakdown (accumulates only final round) */
	printf("\nper-layer NPU time (last round):\n");
	printf("  %-12s %8s %8s\n", "layer", "us", "ms");
	for (int i = 0; i < LAYERS; i++) {
		printf("  %-12s %8lld %8.3f\n",
		       lay_info[i].name, lay_us[i], lay_us[i] / 1000.0);
	}

	/* single-op mode: report the layer's actual compute throughput */
	if (g_only_op > 0) {
		static const double lay_macs[LAYERS] = {
			199.4e6, 199.4e6, 199.4e6, 199.4e6, 199.4e6,
			199.4e6, 797.4e6, 797.4e6, 37.4e6
		};
		int idx = g_only_op - 1;
		double t = npu_avg / 1000.0;	/* seconds */
		double gmacs = lay_macs[idx] / 1e9;
		printf("\nsingle-op %s: %.3f ms/op\n", lay_info[idx].name, npu_avg);
		printf("  MACs = %.1f M, throughput = %.1f GMAC/s = %.0f GOPS\n",
		       lay_macs[idx] / 1e6, gmacs / t, gmacs / t * 2.0);
	}

	/* restore original clock unless -keep was given */
	if (set_freq > 0 && !keep_freq && orig_cfg != 0) {
		if (write_raw_nna_cfg(orig_cfg) == 0)
			printf("NNA clock: restored NNA_CFG to 0x%08X\n",
			       orig_cfg);
	}

	hw_deinit();
	return 0;
}
