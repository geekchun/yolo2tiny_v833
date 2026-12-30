# Standalone build for nna_yolov2tiny (V833 / sun8iw19p1 NPU).
# Self-contained: sources, SDK headers and libawipubsp.a live in this tree.

PRJ_ROOT_DIR := $(shell pwd)

TARGET_NAME := nna_yolov2tiny

# Cross toolchain (armv7, musl). Override with CC=... if needed.
override CC := /home/geekchun/Desktop/v533/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl/toolchain/bin/arm-openwrt-linux-muslgnueabi-g++

CCFLAGS := -fPIC -mcpu=cortex-a7 -mtune=cortex-a7 -Wall -Wno-unused-but-set-variable -fpermissive

TARGET = $(TARGET_NAME)

SRCDIR := src
INCDIR := include
LIBDIR := lib

SOURCES := $(filter-out $(SRCDIR)/nna_bench.cpp,$(wildcard $(SRCDIR)/*.cpp))
OBJFILES := $(patsubst $(SRCDIR)/%.cpp,$(SRCDIR)/%.o,$(SOURCES))

BENCH_SRCDIR := bench-src
BENCH_SRC := $(SRCDIR)/nna_bench.cpp
BENCH_OBJ := $(BENCH_SRCDIR)/nna_bench.o
BENCH_TARGET := nna_bench

INCLUDES_SRC += -I$(SRCDIR) -I$(INCDIR)

LIBRARIES += $(LIBDIR)/libawipubsp.a -lpthread -lm

.DEFAULT_GOAL := all

$(SRCDIR)/%.o: $(SRCDIR)/%.cpp
	$(CC) $(CCFLAGS) $(INCLUDES_SRC) -c -o $@ $<

$(BENCH_OBJ): $(BENCH_SRC)
	@mkdir -p $(BENCH_SRCDIR)
	$(CC) $(CCFLAGS) $(INCLUDES_SRC) -c -o $@ $<

all: $(OBJFILES)
	$(CC) $(CCFLAGS) -o $(TARGET) $(OBJFILES) $(LIBRARIES)

bench: $(BENCH_OBJ)
	$(CC) $(CCFLAGS) -o $(BENCH_TARGET) $(BENCH_OBJ) $(LIBRARIES)

clean:
	rm -f $(OBJFILES) $(TARGET) $(BENCH_OBJ) $(BENCH_TARGET)
	rm -rf $(BENCH_SRCDIR)

.PHONY: all bench clean
