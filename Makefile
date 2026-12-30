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

SOURCES := $(wildcard $(SRCDIR)/*.cpp)
OBJFILES := $(patsubst $(SRCDIR)/%.cpp,$(SRCDIR)/%.o,$(SOURCES))

INCLUDES_SRC += -I$(SRCDIR) -I$(INCDIR)

LIBRARIES += $(LIBDIR)/libawipubsp.a -lpthread -lm

$(SRCDIR)/%.o: $(SRCDIR)/%.cpp
	$(CC) $(CCFLAGS) $(INCLUDES_SRC) -c -o $@ $<

all: $(OBJFILES)
	$(CC) $(CCFLAGS) -o $(TARGET) $(OBJFILES) $(LIBRARIES)

clean:
	rm -f $(OBJFILES) $(TARGET)

.PHONY: all clean
