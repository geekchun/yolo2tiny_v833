# Standalone build for nna_yolov2tiny (V833 / sun8iw19p1 NPU).
# Self-contained: sources, SDK headers and libawipubsp.a live in this tree.
#
# Outputs:
#   bin/nna_yolov2tiny   - full inference binary
#   bin/nna_bench        - benchmark binary (clock control + per-op timing)
#   bin/axp_vcore        - AXP2101 dcdc3 voltage tool
#   bin/*.sh             - board-side helper scripts
# Use `make all` to build everything and stage it into bin/.

PRJ_ROOT_DIR := $(shell pwd)

TARGET_NAME := nna_yolov2tiny

# Cross toolchain (armv7, musl). Override with CC=... if needed.
override CC := /home/geekchun/Desktop/v533/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl/toolchain/bin/arm-openwrt-linux-muslgnueabi-g++
CC_GCC  := /home/geekchun/Desktop/v533/prebuilt/gcc/linux-x86/arm/toolchain-sunxi-musl/toolchain/bin/arm-openwrt-linux-muslgnueabi-gcc

CCFLAGS := -fPIC -mcpu=cortex-a7 -mtune=cortex-a7 -Wall -Wno-unused-but-set-variable -fpermissive

BINDIR := bin
TARGET = $(BINDIR)/$(TARGET_NAME)

SRCDIR := src
INCDIR := include
LIBDIR := lib
SCRIPTDIR := scripts

SOURCES := $(filter-out $(SRCDIR)/nna_bench.cpp,$(wildcard $(SRCDIR)/*.cpp))
OBJFILES := $(patsubst $(SRCDIR)/%.cpp,$(SRCDIR)/%.o,$(SOURCES))

BENCH_SRCDIR := bench-src
BENCH_SRC := $(SRCDIR)/nna_bench.cpp
BENCH_OBJ := $(BENCH_SRCDIR)/nna_bench.o
BENCH_TARGET := $(BINDIR)/nna_bench

AXP_SRC := $(SCRIPTDIR)/axp_vcore.c
AXP_TARGET := $(BINDIR)/axp_vcore

SCRIPTS := $(wildcard $(SCRIPTDIR)/*.sh)

INCLUDES_SRC += -I$(SRCDIR) -I$(INCDIR)

LIBRARIES += $(LIBDIR)/libawipubsp.a -lpthread -lm

.DEFAULT_GOAL := all

$(SRCDIR)/%.o: $(SRCDIR)/%.cpp
	$(CC) $(CCFLAGS) $(INCLUDES_SRC) -c -o $@ $<

$(BENCH_OBJ): $(BENCH_SRC)
	@mkdir -p $(BENCH_SRCDIR)
	$(CC) $(CCFLAGS) $(INCLUDES_SRC) -c -o $@ $<

$(TARGET): $(OBJFILES)
	@mkdir -p $(BINDIR)
	$(CC) $(CCFLAGS) -o $@ $(OBJFILES) $(LIBRARIES)

$(BENCH_TARGET): $(BENCH_OBJ)
	@mkdir -p $(BINDIR)
	$(CC) $(CCFLAGS) -o $@ $(BENCH_OBJ) $(LIBRARIES)

$(AXP_TARGET): $(AXP_SRC)
	@mkdir -p $(BINDIR)
	$(CC_GCC) $(AXP_SRC) -o $@

# stage board-side scripts into bin/
stage-scripts:
	@mkdir -p $(BINDIR)
	@for s in $(SCRIPTS); do \
		cp -f $$s $(BINDIR)/; \
	done

all: $(TARGET) $(BENCH_TARGET) $(AXP_TARGET) stage-scripts
	@echo "=== build done, artifacts in $(BINDIR)/ ==="
	@ls -la $(BINDIR)/

bench: $(BENCH_TARGET)

clean:
	rm -f $(OBJFILES) $(TARGET) $(BENCH_OBJ) $(BENCH_TARGET) $(AXP_TARGET)
	rm -rf $(BENCH_SRCDIR)

distclean: clean
	rm -rf $(BINDIR)

.PHONY: all bench clean distclean stage-scripts
