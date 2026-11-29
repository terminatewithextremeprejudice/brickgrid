# brickgrid: raylib window + CPU software ray tracer over the voxel hierarchy.

PROJECT_DIR := $(dir $(abspath $(lastword $(MAKEFILE_LIST))))
PREFIX      := $(PROJECT_DIR)raylib-install
RAYLIB_PC   := $(PREFIX)/lib64/pkgconfig

CC      := cc
CFLAGS  := -std=c99 -O2 -Wall -Wextra
LDFLAGS  := -lm

RAYLIB_CFLAGS := $(shell PKG_CONFIG_PATH=$(RAYLIB_PC) pkg-config --cflags raylib)
RAYLIB_LIBS   := $(shell PKG_CONFIG_PATH=$(RAYLIB_PC) pkg-config --libs raylib)

# Resolve the shared lib relative to the binary so the project stays portable.
RPATH := -Wl,-rpath,'$$ORIGIN/raylib-install/lib64'

TARGET := brickgrid
SRC     := main.c brickgrid.c
OBJ     := $(SRC:.c=.o)

all: $(TARGET)

$(TARGET): $(OBJ)
	$(CC) $(CFLAGS) $(RAYLIB_CFLAGS) -o $@ $(OBJ) $(RAYLIB_LIBS) $(LDFLAGS) $(RPATH)

%.o: %.c brickgrid.h
	$(CC) $(CFLAGS) $(RAYLIB_CFLAGS) -c -o $@ $<

clean:
	rm -f $(TARGET) $(OBJ)

.PHONY: all clean
