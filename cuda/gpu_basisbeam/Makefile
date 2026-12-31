CC     ?= gcc
PYTHON ?= python3

.PHONY: all test clean

all: fast_factor.so

fast_factor.so: fast_factor.c
	$(CC) -O3 -march=native -Wall -Wextra -shared -fPIC fast_factor.c -o fast_factor.so

test: fast_factor.so
	CUDA_VISIBLE_DEVICES= $(PYTHON) test_cpu_unit.py

clean:
	rm -f fast_factor.so
