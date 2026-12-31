/*
 * nna_bench.cpp - NPU inference-only benchmark for YOLOv2-tiny on
 * sun8iw19p1 (V833) using the official libawipubsp.a generic API.
 *
 * Runs the full 9-layer conv chain (conv1+pool .. conv9) repeatedly with no
 * post-processing (no decode / NMS / drawing / BMP I/O). Input is the
 * built-in 416x416 synthetic image from yolo_image.h.
 *
 * Usage:
 *   ./nna_bench [rounds] [-v] [-nocache] [-mux <0..6>] [-div <1..32>] [-keep] [-op <1..9>] [-h]
 *     rounds:  default 100
 *     -v:      per-round detail
 *     -nocache: disable conv1 input caching (compare pack overhead)
 *     -mux <0..6>: force NNA parent clock source (pll_periph0x2 default)
 *     -div <1..32>: force NNA M divider (FACTOR_M+1); NNA = parent/div
 *     -keep:   keep the -div/-mux clock after exit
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

/* ANSI colors: highlight the real NNA clock in reports */
#define ANSI_ORANGE "\033[38;5;208m"
#define ANSI_RED   "\033[1;31m"
#define ANSI_GREEN "\033[1;32m"
#define ANSI_YELLOW "\033[1;33m"
#define ANSI_CYAN  "\033[1;36m"
#define ANSI_RESET "\033[0m"

/* CCU register block (per dts clocks reg: 0x03001000) */
#define CCU_BASE 0x03001000UL
#define NNA_CFG  0x06E0UL	/* NNA clock config: mux bits24-26, div bits0-4, gate bit31 */
#define NNA_GATE 0x06ECUL	/* NNA clock gate/reset */
#define PLL_CPU_CFG    0x0000UL	/* pll_cpu:   N bits[15:8], P bits[17:16], EN bit31 */
#define PLL_UNI_CFG 0x0028UL	/* pll_uni control: N factor bits[15:8], EN bit31 */

/* parent clock table of the NNA periph clock (per V833 datasheet clock tree;
 * order matches clk-sun8iw19.c nna_parents[]). mux is 3 bits (24..26).
 * These are only labels/fallbacks; read_pll_freq_mhz() computes the real
 * frequency from the PLL registers for every mux. */
static const long nna_parent_mhz[7] = {
	600,	/* pll_periph0   (index 0) */
	1200,	/* pll_periph0x2 (index 1, default per dts) */
	600,	/* pll_uni       (index 2) */
	1200,	/* pll_unix2     (index 3) */
	0,	/* pll_video0x4  (index 4) */
	0,	/* pll_cpu       (index 5) */
	0,	/* pll_csi       (index 6) */
};
static const char *const nna_parent_name[7] = {
	"pll_periph0", "pll_periph0x2", "pll_uni", "pll_unix2",
	"pll_video0x4", "pll_cpu", "pll_csi"
};

/* Read a 32-bit CCU register via /dev/mem. Returns 0 on success, -1 on error. */
static int read_ccu_reg(uint32_t off, uint32_t *out)
{
	int fd = open("/dev/mem", O_RDONLY | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	*out = map[off / 4];
	munmap((void *)map, 0x1000);
	return 0;
}

/* Write a 32-bit CCU register via /dev/mem. Returns 0 on success, -1 on error. */
static int write_ccu_reg(uint32_t off, uint32_t val)
{
	int fd = open("/dev/mem", O_RDWR | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	map[off / 4] = val;
	munmap((void *)map, 0x1000);
	return 0;
}

/* Set PLL_PERIPH0 (CCU 0x0020) N factor (bits[15:8]) to a target 2X
 * frequency. 2X = 24MHz*(N+1)/((D1+1)*(D2+1)); with D1=D2=0 this is
 * N = 2X/24 - 1. Only the N field is touched, everything else preserved.
 * Returns the new 2X freq in MHz, or 0 on failure.
 * NOTE: the IPU library (hw_init -> ipu_open_clock) hard-writes
 * PLL_PERIPH0=0xA8001E00 (N=30, 2X=744MHz) on every init, so this must be
 * called AFTER hw_init() to stick. */
static long write_pll_periph0_n(long n_factor)
{
	if (n_factor < 0 || n_factor > 254)
		return 0;
	uint32_t r = 0;
	if (read_ccu_reg(0x0020, &r) != 0)
		return 0;
	/* keep EN(31)/LOCK_EN(29) and D1/D2; replace N bits[15:8] */
	r = (r & ~0xFF00U) | ((uint32_t)n_factor << 8);
	if (write_ccu_reg(0x0020, r) != 0)
		return 0;
	/* wait for LOCK (bit28) with a small timeout */
	for (int i = 0; i < 100; i++) {
		uint32_t chk = 0;
		read_ccu_reg(0x0020, &chk);
		if (chk & 0x10000000U)
			break;
		usleep(1000);
	}
	return 24L * (n_factor + 1);	/* 2X, D1=D2=0 assumed */
}

/* Compute the real parent clock frequency (MHz) for a given NNA mux index by
 * reading the PLL control registers. Bit layout and formulas follow the
 * sun8iw19p1 clock driver (clk-sun8iw19.c):
 *   all PLLs:   N bits[15:8], value N+1 (N=FACTOR_N+1)
 *   periph0/uni/csi: D1=bit1, D2=bit0 (each 0/1, so /1 or /2)
 *   video0:          D1=bit1 (0/1)
 *   cpu:             P bits[17:16] (00=1,01=2,10=4)
 *
 *   pll_periph0 = 24*(N+1) / (2*(D1+1)*(D2+1))   -> 1X (driver reports 1X)
 *   pll_unix2   = 2 * pll_uni1x
 *   pll_video0  = 24*(N+1) / (4*(D1+1))          -> 1X; 4X = 4 * 1X
 *   pll_cpu     = 24*(N+1) / P                   -> direct
 *   pll_csi     = 24*(N+1) / ((D1+1)*(D2+1))     -> direct
 * Returns 0 if the PLL is disabled or unknown. */
static long read_pll_freq_mhz(int mux)
{
	uint32_t r = 0;
	long n, d = 1;
	switch (mux) {
	case 0:	/* PLL_PERI0(1X) = 2X/2 */
	case 1:	/* PLL_PERI0(2X) = 24*(N+1)/((D1+1)*(D2+1)) */
		if (read_ccu_reg(0x0020, &r) != 0)
			return 0;
		if (!(r & 0x80000000U))	/* PLL_ENABLE */
			return 0;
		n = ((r >> 8) & 0xff) + 1;		/* N = FACTOR_N+1 */
		d = (((r >> 1) & 0x1) + 1) * (((r >> 0) & 0x1) + 1); /* D1=bit1,D2=bit0 */
		return 24L * n / d / (mux == 0 ? 2 : 1);
	case 2:	/* PLL_UNI(1X) = 2X/2 */
	case 3:	/* PLL_UNI(2X) = 24*(N+1)/((D1+1)*(D2+1)) */
		if (read_ccu_reg(0x0028, &r) != 0)
			return 0;
		if (!(r & 0x80000000U))
			return 0;
		n = ((r >> 8) & 0xff) + 1;
		d = (((r >> 1) & 0x1) + 1) * (((r >> 0) & 0x1) + 1);
		return 24L * n / d / (mux == 2 ? 2 : 1);
	case 4:	/* PLL_VIDEO0(4X) = 24*(N+1)/(D1+1) */
		if (read_ccu_reg(0x0040, &r) != 0)
			return 0;
		if (!(r & 0x80000000U))
			return 0;
		n = ((r >> 8) & 0xff) + 1;		/* N = FACTOR_N+1 */
		d = ((r >> 1) & 0x1) + 1;		/* D1=bit1 */
		return 24L * n / d;
	case 5:	/* PLL_CPUX = 24*(N+1)/P */
		if (read_ccu_reg(0x0000, &r) != 0)
			return 0;
		if (!(r & 0x80000000U))
			return 0;
		n = ((r >> 8) & 0xff) + 1;		/* N = FACTOR_N+1 */
		switch ((r >> 16) & 0x3) {		/* P = OUT_EXT_DIVP */
		case 0: d = 1; break;
		case 1: d = 2; break;
		case 2: d = 4; break;
		default: d = 1; break;	/* 11: reserved */
		}
		return 24L * n / d;
	case 6:	/* PLL_CSI = 24*(N+1)/((D1+1)*(D2+1)) */
		if (read_ccu_reg(0x00E0, &r) != 0)
			return 0;
		if (!(r & 0x80000000U))
			return 0;
		n = ((r >> 8) & 0xff) + 1;
		d = (((r >> 1) & 0x1) + 1) * (((r >> 0) & 0x1) + 1);
		return 24L * n / d;
	default:
		return 0;
	}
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

/* Print a one-shot clock summary: orange line with the three key PLL freqs
 * (pll_cpu, pll_periph0x2, pll_periph0), then the active NNA source and the
 * resulting NNA clock (parent/div). Called after all -div/-mux/-pll options
 * have been applied, so it shows the final state only. */
static void print_nna_clock(void)
{
	long cpu_f = read_pll_freq_mhz(5);	/* PLL_CPUX */
	long pll2x = read_pll_freq_mhz(1);	/* PLL_PERI0(2X) */
	long pll1x = read_pll_freq_mhz(0);	/* PLL_PERI0(1X) */
	uint32_t v = 0;
	read_raw_nna_cfg(&v);
	int mux = (v >> 24) & 0x7;
	int div = (v & 0x1f) + 1;
	long parent = (mux < 7) ? read_pll_freq_mhz(mux) : 0;
	const char *pn = (mux < 7) ? nna_parent_name[mux] : "unknown";

	/* line 1 (orange): key PLL freqs */
	printf(ANSI_ORANGE "PLL: cpu=%ldM periph0x2=%ldM periph0=%ldM" ANSI_RESET "\n",
	       cpu_f, pll2x, pll1x);

	/* line 2: active source */
	if (parent > 0)
		printf("NNA source: %s " ANSI_GREEN "%ld MHz" ANSI_RESET "\n",
		       pn, parent);
	else
		printf("NNA source: %s " ANSI_YELLOW "freq unknown" ANSI_RESET "\n",
		       pn);

	/* line 3: final NNA clock */
	if (parent > 0)
		printf("NNA clock:  " ANSI_GREEN "%ld MHz" ANSI_RESET
		       " (div=%d)\n", parent / div, div);
	else
		printf("NNA clock:  " ANSI_YELLOW "unknown" ANSI_RESET " (div=%d)\n",
		       div);
}

/* write pll_uni to a target frequency by changing only the N factor
 * (bits[15:8]) of PLL_UNI_CFG; everything else is preserved.
 *   pll_uni = 24MHz * (N+1) / (2*(D1+1)*(D2+1)),  D1=D2=0 in default
 * so  N = freq / 12 - 1   (freq in MHz).
 * Returns the actual frequency in MHz, or 0 on failure.
 * pll_uni only feeds media blocks (de/isp/ve/csi) that are unused here,
 * so raising it does not disturb UART/bus. */
static int write_pll_uni_mhz(int mhz, uint32_t *out_orig)
{
	if (mhz < 120 || mhz > 996) {
		printf("pll_uni: %d MHz out of range (120..996)\n", mhz);
		return 0;
	}
	int n = mhz / 12 - 1;
	if (n < 9 || n > 165)
		n = mhz / 12 - 1;
	int fd = open("/dev/mem", O_RDWR | O_SYNC);
	if (fd < 0)
		return 0;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return 0;

	uint32_t v = map[PLL_UNI_CFG / 4];
	if (out_orig)
		*out_orig = v;
	v = (v & ~0x0000FF00U) | ((uint32_t)(n & 0xff) << 8);
	v |= 0x80000000U;		/* keep PLL enable */
	map[PLL_UNI_CFG / 4] = v;
	/* brief settling delay so the PLL can re-lock */
	for (volatile int i = 0; i < 20000; i++)
		;
	munmap((void *)map, 0x1000);
	return (n + 1) * 12;
}

/* restore a previously read PLL_UNI_CFG raw value */
static int write_raw_pll_uni(uint32_t val)
{
	int fd = open("/dev/mem", O_RDWR | O_SYNC);
	if (fd < 0)
		return -1;
	volatile uint32_t *map = (volatile uint32_t *)mmap(
		NULL, 0x1000, PROT_READ | PROT_WRITE, MAP_SHARED, fd, CCU_BASE);
	close(fd);
	if (map == MAP_FAILED)
		return -1;
	map[PLL_UNI_CFG / 4] = val;
	munmap((void *)map, 0x1000);
	return 0;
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
	int set_div = 0;	/* -div <1..32>: force NNA M divider manually */
	int set_plln = -1;	/* -plln <N>: set PLL_PERIPH0 N factor (bits[15:8]) */
	int keep_freq = 0;	/* -keep: leave the modified clock after exit */
	int set_pll = 0;	/* -pll <MHz>: raise pll_uni and point NNA at it */
	int set_mux = -1;	/* -mux <0..6>: force NNA parent mux after hw_init() */
	uint32_t orig_cfg = 0;	/* raw NNA_CFG value read at startup (for -keep) */
	uint32_t orig_pll = 0;	/* raw PLL_UNI_CFG value read before -pll override */
	uint32_t orig_periph0 = 0;	/* raw PLL_PERIPH0 value read before -plln */
	for (int i = 1; i < argc; i++) {
		if (strcmp(argv[i], "-h") == 0 || strcmp(argv[i], "--help") == 0) {
			printf("Usage: ./nna_bench [rounds] [options]\n");
			printf("\n");
			printf("  rounds           number of benchmark rounds (default 100)\n");
			printf("  -v, -verbose     print per-round and per-layer timing\n");
			printf("  -nocache         disable conv1 input caching (compare pack cost)\n");
			printf("  -div <1..32>     force the NNA M divider (FACTOR_M+1)\n");
			printf("                   directly: NNA = parent_freq / div.\n");
			printf("                   Use this to set any frequency on any mux;\n");
			printf("                   for mux=5 (pll_cpu) the parent is the live\n");
			printf("                   CPU PLL freq, so -div is the only reliable way.\n");
			printf("                   The actual NNA freq is computed live from the\n");
			printf("                   PLL registers and printed at startup.\n");
			printf("  -plln <N>        set PLL_PERIPH0 N factor (bits[15:8]).\n");
			printf("                   periph0x2 = 24*(N+1) MHz (D1=D2=0):\n");
			printf("                   -plln 49 -> 1200M, -plln 30 -> 744M (default).\n");
			printf("                   Applied AFTER hw_init() so it survives the\n");
			printf("                   IPU lib's hard-write of 0xA8001E00 (N=30).\n");
			printf("                   Auto-restored unless -keep.\n");
			printf("  -pll <MHz>       raise pll_uni to <MHz> (120..996) and\n");
			printf("                   point NNA at pll_uni directly (mux=2),\n");
			printf("                   so NNA ~= MHz (downclock only: uni max 996M\n");
			printf("                   is below the 1200M default; mux=3 pll_unix2\n");
			printf("                   hangs the NNA on this SoC). Restored unless -keep.\n");
			printf("  -mux <0..6>      force NNA parent mux (set after hw_init,\n");
			printf("                   because hw_init() resets NNA_CFG to default\n");
			printf("                   mux=1/pll_periph0x2):\n");
			printf("                   0=pll_periph0(1X) 600M  1=pll_periph0(2X) 1200M\n");
			printf("                   2=pll_uni(1X) 600M      3=pll_uni(2X) 1200M\n");
			printf("                   4=pll_video0(4X) 1188M  5=pll_cpu (CPU freq)\n");
			printf("                   6=pll_csi (192-600M)\n");
			printf("                   div stays untouched. No restore unless -keep.\n");
			printf("  -keep            keep the -div/-pll/-mux clock after exit\n");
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
			printf("  ./nna_bench 10 -div 1         # 10 rounds at 1200 MHz (parent/1)\n");
			printf("  ./nna_bench 100 -op 7 -div 1  # conv7 compute peak\n");
			printf("  ./nna_bench 10 -plln 49 -div 1 -mux 1  # periph0x2=1200M, NNA=1200M\n");
			printf("  ./nna_bench 10 -op 7 -mux 5 -div 1  # conv7 at CPU freq (pll_cpu)\n");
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
		else if (strcmp(argv[i], "-div") == 0) {
			if (i + 1 >= argc) {
				printf("error: -div requires an argument (1..32)\n");
				return 1;
			}
			set_div = atoi(argv[++i]);
			if (set_div < 1 || set_div > 32) {
				printf("error: -div must be 1..32 (got %d)\n",
				       set_div);
				return 1;
			}
		}
		else if (strcmp(argv[i], "-plln") == 0) {
			if (i + 1 >= argc) {
				printf("error: -plln requires an argument (N 0..254)\n");
				return 1;
			}
			set_plln = atoi(argv[++i]);
			if (set_plln < 0 || set_plln > 254) {
				printf("error: -plln must be 0..254 (got %d)\n",
				       set_plln);
				return 1;
			}
		}
		else if (strcmp(argv[i], "-pll") == 0) {
			if (i + 1 >= argc) {
				printf("error: -pll requires an argument (120..996)\n");
				return 1;
			}
			set_pll = atoi(argv[++i]);
			if (set_pll < 120 || set_pll > 996) {
				printf("error: -pll must be 120..996 (got %d)\n",
				       set_pll);
				return 1;
			}
		}
		else if (strcmp(argv[i], "-mux") == 0) {
			if (i + 1 >= argc) {
				printf("error: -mux requires an argument (0..6)\n");
				return 1;
			}
			set_mux = atoi(argv[++i]);
			if (set_mux < 0 || set_mux > 6) {
				printf("error: -mux must be 0..6 (got %d)\n", set_mux);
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

	/* save the raw NNA_CFG seen right after hw_init() for later restore;
	 * the final clock summary is printed once after all options apply */
	read_raw_nna_cfg(&orig_cfg);

	/* -plln: set PLL_PERIPH0 N factor. Must run AFTER hw_init() because the
	 * IPU library hard-writes PLL_PERIPH0=0xA8001E00 (N=30) on every init. */
	if (set_plln >= 0) {
		read_ccu_reg(0x0020, &orig_periph0);
		long f2x = write_pll_periph0_n(set_plln);
		if (f2x > 0)
			printf("PLL_PERIPH0: N=%d -> periph0x2 " ANSI_CYAN "%ld MHz"
			       ANSI_RESET " (was 0x%08X)\n",
			       set_plln, f2x, orig_periph0);
		else
			printf("PLL_PERIPH0: -plln %d failed\n", set_plln);
	}

	/* -div: force the M divider manually. Works for any mux, including
	 * mux=5 (pll_cpu) whose parent freq is dynamic. */
	if (set_div > 0) {
		uint32_t v = 0;
		read_raw_nna_cfg(&v);
		v = (v & ~0x1fU) | (uint32_t)(set_div - 1);
		v |= 0x80000000U;		/* keep gate enabled */
		write_raw_nna_cfg(v);
	}
	if (set_pll > 0) {
		uint32_t orig = 0;
		int new_mhz = write_pll_uni_mhz(set_pll, &orig);
		if (new_mhz > 0) {
			orig_pll = orig;
			/* point NNA mux at pll_uni (index 2), div=1, keep gate */
			uint32_t v = 0;
			read_raw_nna_cfg(&v);
			v = (v & ~0x07000000U) | (0x2U << 24);
			v = (v & ~0x1fU) | 0x0U;	/* div=1 */
			v |= 0x80000000U;		/* keep gate enabled */
			write_raw_nna_cfg(v);
		} else
			printf("pll_uni: -pll %d failed\n", set_pll);
	}
	/* -mux: force NNA parent mux after hw_init() (which resets NNA_CFG to
	 * default mux=1). Applied last so it wins over -div/-pll; keeps div. */
	if (set_mux >= 0) {
		uint32_t v = 0;
		read_raw_nna_cfg(&v);
		v = (v & ~0x07000000U) | ((uint32_t)set_mux << 24);
		v |= 0x80000000U;		/* keep gate enabled */
		write_raw_nna_cfg(v);
	}

	/* one-shot final clock summary: orange PLL freqs, source, NNA clock */
	print_nna_clock();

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

	/* restore original clock unless -keep was given (after -div or -mux) */
	if ((set_div > 0 || set_mux >= 0) && !keep_freq && orig_cfg != 0) {
		if (write_raw_nna_cfg(orig_cfg) == 0)
			printf("NNA clock: restored NNA_CFG to 0x%08X\n",
			       orig_cfg);
	}
	/* restore pll_uni first (so NNA falls back below 1200), then switch
	 * NNA_CFG mux back to default pll_periph0x2 (mux=1, div=2). */
	if (set_pll > 0 && !keep_freq && orig_pll != 0) {
		uint32_t v = 0;
		read_raw_nna_cfg(&v);
		if ((v & 0x07000000U) == (0x2U << 24)) {
			v = (v & ~0x07000000U) | (0x1U << 24);
			v = (v & ~0x1fU) | 0x1U;	/* div=2 -> 600 MHz */
			v |= 0x80000000U;
			write_raw_nna_cfg(v);
			printf("NNA clock: switched back to pll_periph0x2\n");
		}
		if (write_raw_pll_uni(orig_pll) == 0)
			printf("pll_uni: restored PLL_UNI_CFG to 0x%08X\n",
			       orig_pll);
	}
	/* restore PLL_PERIPH0 changed by -plln unless -keep */
	if (set_plln >= 0 && !keep_freq && orig_periph0 != 0) {
		if (write_ccu_reg(0x0020, orig_periph0) == 0)
			printf("PLL_PERIPH0: restored to 0x%08X\n",
			       orig_periph0);
	}

	hw_deinit();
	return 0;
}
