# flash-attention-from-scratch
#
#   make setup      create .venv with uv and install dependencies (uv.lock)
#   make build      compile the NEON C kernel to build/libflashattn.dylib (arm64)
#   make test       build, then run the full pytest suite
#   make test-fast  the suite without tests marked `slow` (what CI runs)
#   make test-py    pure-Python tests only (no C library needed; any platform)
#   make bench      runtime + memory benchmarks -> results/runtime.md, results/memory.md
#   make lint       ruff check + ruff format --check + C compile with -Werror
#   make clean      remove build/

UV      ?= $(shell command -v uv 2>/dev/null || echo $(HOME)/.local/bin/uv)
PY      := $(UV) run --frozen python

ifeq ($(origin CC),default)
CC      := clang
endif

UNAME_S := $(shell uname -s)
WARN    := -Wall -Wextra -Wpedantic -Werror
CFLAGS  := -std=c11 -O3 -mcpu=native $(WARN)
ifeq ($(UNAME_S),Darwin)
SHARED  := -dynamiclib
else
SHARED  := -shared -fPIC
endif

LIB     := build/libflashattn.dylib
SRC     := csrc/flash_attn.c csrc/flash_attn.h

.PHONY: setup build test test-fast test-py bench lint clean

setup:
	$(UV) sync --frozen

build: $(LIB)

$(LIB): $(SRC)
	@mkdir -p build
	$(CC) $(CFLAGS) $(SHARED) csrc/flash_attn.c -o $@ -lpthread -lm

test: build
	$(PY) -m pytest

test-fast: build
	$(PY) -m pytest -m "not slow"

test-py:
	$(PY) -m pytest -m "not native and not slow"

bench: build
	@mkdir -p results
	$(PY) -m bench.bench_runtime
	$(PY) -m bench.bench_memory

lint:
	$(UV) run --frozen ruff check .
	$(UV) run --frozen ruff format --check .
	$(CC) -std=c11 $(WARN) -fsyntax-only csrc/flash_attn.c

clean:
	rm -rf build
