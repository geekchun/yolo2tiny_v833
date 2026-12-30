#!/usr/bin/env python3
"""
Convert darknet yolov2-tiny.weights (COCO, 80 classes) to C header for the
official libawipubsp.a (V833 IPU) generic API.

Real yolov2-tiny architecture (pjreddie cfg, no reorg/route):
  conv1  16,3x3,s1,p1  + pool2x2s2   -> 208x208x16
  conv2  32,3x3,s1,p1  + pool2x2s2   -> 104x104x32
  conv3  64,3x3,s1,p1  + pool2x2s2   ->  52x52x64
  conv4  128,3x3,s1,p1 + pool2x2s2   ->  26x26x128
  conv5  256,3x3,s1,p1 + pool2x2s2   ->  13x13x256
  conv6  512,3x3,s1,p1 + pool2x2s1   ->  13x13x512
  conv7  1024,3x3,s1,p1              ->  13x13x1024
  conv8  512,3x3,s1,p1               ->  13x13x512
  conv9  425,1x1,s1,p0 (no BN, linear) -> 13x13x425 = 5 anchors x 85

Official IPU layout facts (verified on board):
  - feature layout:  [g][y][x][8], group g = 8 channels, group stride = h*w*8
  - weight layout:   [ocg][ky][kx][o][i], group block = k*k*8*ic_pad
  - input channel must be multiple of 8 (conv1 3ch padded to 8 with zeros)
  - output channels padded up to multiple of 8 (conv9 425 -> 432)
  - bias: per-channel int16 in raw accumulator scale (mode 2), bq = b*2^(S_in+S_w)
  - activation prelu: per-channel int16 Q10 (1024 = 1.0), applied before cvt
  - cvts: out = round_half_away(acc / 2^trunc), clamped to [-128,127]

Quantization schedule (real = q * 2^-S):
  S_OUT = [7, 1, 2, 2, 3, 3, 5, 3, 4, 3]   (index 0 = input, 1..9 = conv outputs)
  WSHIFT = [2, 7, 6, 7, 7, 7, 6, 10, 7]   (conv1..conv9)
  trunc = S_in + WSHIFT - S_out
"""
import math
import struct
import sys
import numpy as np

# (name, out_ch, in_ch, k, use_bn, leaky)
LAYERS = [
    ("conv1", 16, 3, 3, True, True),
    ("conv2", 32, 16, 3, True, True),
    ("conv3", 64, 32, 3, True, True),
    ("conv4", 128, 64, 3, True, True),
    ("conv5", 256, 128, 3, True, True),
    ("conv6", 512, 256, 3, True, True),
    ("conv7", 1024, 512, 3, True, True),
    ("conv8", 512, 1024, 3, True, True),
    ("conv9", 425, 512, 1, False, False),
]

BN_EPS = 1e-5
S_OUT = [7, 1, 2, 2, 3, 3, 5, 3, 4, 3]
WSHIFT = [2, 7, 6, 7, 7, 7, 6, 10, 7]
PRELU_SLOPE_Q10 = 102  # round(0.1 * 1024)


def round_away(x):
    return np.where(x >= 0, np.floor(x + 0.5), np.ceil(x - 0.5))


def ceil8(v):
    return (v + 7) & ~7


def main(weights_path, out_path):
    f = open(weights_path, "rb")
    major, minor, revision = struct.unpack("3i", f.read(12))
    seen = struct.unpack("Q" if major * 10 + minor >= 2 else "i", f.read(8))[0]
    print(f"darknet weights: v{major}.{minor}.{revision} seen={seen}")

    out = ["/* Auto-generated from %s by convert_weights.py */" % weights_path,
           "/* Official libawipubsp.a layout: [ocg][ky][kx][o][i], ic/oc pad to 8 */",
           "#ifndef YOLO_WEIGHTS_H", "#define YOLO_WEIGHTS_H", "",
           "#define YOLO_NUM_LAYERS 9",
           "#define YOLO_PRELU_SLOPE_Q10 %d" % PRELU_SLOPE_Q10, ""]

    for li, (name, oc, ic, k, use_bn, leaky) in enumerate(LAYERS):
        n = oc * ic * k * k
        if use_bn:
            bias = np.frombuffer(f.read(4 * oc), dtype=np.float32).astype(np.float64)
            scales = np.frombuffer(f.read(4 * oc), dtype=np.float32).astype(np.float64)
            rmean = np.frombuffer(f.read(4 * oc), dtype=np.float32).astype(np.float64)
            rvar = np.frombuffer(f.read(4 * oc), dtype=np.float32).astype(np.float64)
            if not np.all(rvar > 0):
                sys.exit(f"{name}: non-positive rolling_var - layout mismatch")
            std = np.sqrt(rvar + BN_EPS)
            sc = scales / std
            fb = bias - rmean * sc
            raw = f.read(4 * n)
            if len(raw) != 4 * n:
                sys.exit(f"EOF at {name} weights")
            w = np.frombuffer(raw, dtype=np.float32).astype(np.float64)
            w = w.reshape(oc, ic * k * k) * sc[:, None]
            fw = w.reshape(oc, ic, k, k)
        else:
            fb = np.frombuffer(f.read(4 * oc), dtype=np.float32).astype(np.float64)
            raw = f.read(4 * n)
            if len(raw) != 4 * n:
                sys.exit(f"EOF at {name} weights")
            fw = np.frombuffer(raw, dtype=np.float32).astype(np.float64).reshape(oc, ic, k, k)

        s_in = S_OUT[li]
        s_out = S_OUT[li + 1]
        sw = WSHIFT[li]
        trunc = s_in + sw - s_out
        assert trunc >= 0, f"{name}: negative truncate"

        # weights -> int8 in [ocg][ic_chunk][ky][kx][o][i_in_chunk]
        # (hardware splits input channels into chunks of up to 32;
        #  for ic_pad < 32 the single chunk has width ic_pad)
        ic_pad = ceil8(ic)
        oc_pad = ceil8(oc)
        ng = oc_pad // 8
        chunk = 32 if ic_pad >= 32 else ic_pad
        assert ic_pad % chunk == 0, f"{name}: ic_pad={ic_pad} chunk={chunk}"
        nch = ic_pad // chunk
        qw = np.clip(round_away(fw * (2.0 ** sw)), -128, 127).astype(np.int8)
        qwp = np.zeros((oc_pad, ic_pad, k, k), dtype=np.int8)
        qwp[:oc, :ic, :, :] = qw
        qwp = qwp.reshape(ng, 8, nch, chunk, k, k).transpose(0, 2, 4, 5, 1, 3)
        qwp = np.ascontiguousarray(qwp)

        # bias -> int16 in accumulator scale: b * 2^(S_in + WSHIFT)
        bq_f = round_away(fb * (2.0 ** (s_in + sw)))
        bmax = float(np.max(np.abs(bq_f))) if oc else 0.0
        if bmax > 32767.0:
            sys.exit(f"{name}: bias overflow int16 (max {bmax})")
        bq = np.zeros(oc_pad, dtype=np.int16)
        bq[:oc] = bq_f.astype(np.int16)

        # prelu slope table: leaky=0.1 -> Q10 102; linear layer still emits table
        p = np.full(oc_pad, PRELU_SLOPE_Q10 if leaky else 1024, dtype=np.int16)

        act = 2 if leaky else 0
        W = qwp.reshape(-1).tolist()
        B = bq.tolist()
        P = p.tolist()
        arr_w = ", ".join(str(v) for v in W)
        arr_b = ", ".join(str(v) for v in B)
        arr_p = ", ".join(str(v) for v in P)
        out.append(f"/* {name}: in={ic}(pad {ic_pad}) out={oc}(pad {oc_pad}) k={k} "
                   f"S_in={s_in} S_w={sw} S_out={s_out} trunc={trunc} "
                   f"amax={float(np.max(np.abs(fw))):.4g} bias_max={bmax:.1f} */")
        up = name.upper()
        out.append(f"#define {up}_IN_C_REAL {ic}")
        out.append(f"#define {up}_IN_C {ic_pad}")
        out.append(f"#define {up}_OUT_C {oc}")
        out.append(f"#define {up}_OUT_C_PAD {oc_pad}")
        out.append(f"#define {up}_WSHIFT {sw}")
        out.append(f"#define {up}_SIN {s_in}")
        out.append(f"#define {up}_SOUT {s_out}")
        out.append(f"#define {up}_TRUNC {trunc}")
        out.append(f"#define {up}_ACT {act}")
        out.append(f"static const int8_t w{name}_int8[{len(W)}] = {{\n{arr_w}\n}};")
        out.append(f"static const int16_t b{name}_int16[{len(B)}] = {{{arr_b}}};")
        out.append(f"static const int16_t p{name}_int16[{len(P)}] = {{{arr_p}}};")
        out.append("")

    out.append("#endif /* YOLO_WEIGHTS_H */")
    with open(out_path, "w") as fo:
        fo.write("\n".join(out))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    if len(sys.argv) != 3:
        print("usage: convert_weights.py yolov2-tiny.weights yolo_weights.h")
        sys.exit(1)
    main(sys.argv[1], sys.argv[2])
