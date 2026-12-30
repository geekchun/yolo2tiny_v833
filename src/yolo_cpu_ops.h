/*
 * CPU-side ops for yolov2-tiny on V833 NNA
 * Real yolov2-tiny (COCO) needs NO reorg/upsample — plain conv stack.
 * Only CPU work: input pre-quantization and detection decode.
 *
 * Official IPU feature layout (int8): [g][y][x][8], 8-channel groups.
 *   group g plane: row stride = 8*w, plane stride = 8*w*h
 *   element (x,y,c) at offset: (c/8)*(8*w*h) + (y*w + x)*8 + (c%8)
 */
#ifndef YOLO_CPU_OPS_H
#define YOLO_CPU_OPS_H

#include <stdint.h>
#include <string.h>
#include <stdio.h>
#include <math.h>

#define ATOM 8

static inline int feat_offset(int x, int y, int c, int w, int h)
{
	int surf = c / ATOM;
	int s = c % ATOM;
	return surf * (ATOM * w * h) + s + ATOM * (x + y * w);
}

#endif
