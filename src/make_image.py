#!/usr/bin/env python3
"""Generate a 416x416 RGB test image header (yolo_image.h) for the NNA demo.
Draws a simple scene: sky gradient + ground + a dark rectangle 'object'
(center cell, roughly 5x3 grid cells) so the detector has something to find.
"""
import sys

W = H = 416


def make_image():
    rows = []
    for y in range(H):
        row = []
        for x in range(W):
            # sky (top 2/3): light blue gradient
            if y < H * 2 // 3:
                t = y / (H * 2 / 3)
                r = int(140 + 60 * t)
                g = int(180 + 40 * t)
                b = 255
            else:
                # ground: green-brown
                t = (y - H * 2 / 3) / (H / 3)
                r = int(110 + 40 * t)
                g = int(120 + 30 * t)
                b = int(60 + 20 * t)
            # central dark object: rectangle ~160x100 px centered
            x0, y0, x1, y1 = W//2-80, H//2-90, W//2+80, H//2+10
            if x0 <= x < x1 and y0 <= y < y1:
                r, g, b = 40, 40, 45
            # white border of object for contrast
            elif (x0-3 <= x < x0 or x1 <= x < x1+3 or
                  y0-3 <= y < y0 or y1 <= y < y1+3) and \
                 (x0-3 <= x < x1+3 and y0-3 <= y < y1+3):
                r, g, b = 250, 250, 250
            row.append((r, g, b))
        rows.append(row)
    return rows


def main(out_path):
    img = make_image()
    lines = ["/* Auto-generated 416x416 RGB test image (packed RGB888) */",
             "#ifndef YOLO_IMAGE_H", "#define YOLO_IMAGE_H", "",
             "static const unsigned char image_rgb[%d] = {" % (W * H * 3)]
    flat = []
    for row in img:
        for (r, g, b) in row:
            flat.extend((r, g, b))
    for i in range(0, len(flat), 24):
        lines.append(",".join(str(v) for v in flat[i:i+24]) + ",")
    lines.append("};")
    lines.append("#endif /* YOLO_IMAGE_H */")
    with open(out_path, "w") as f:
        f.write("\n".join(lines))
    print(f"wrote {out_path}")


if __name__ == "__main__":
    main(sys.argv[1] if len(sys.argv) > 1 else "yolo_image.h")
