NVCC ?= $(shell command -v nvcc || echo /usr/local/cuda/bin/nvcc)
CXX  ?= g++
ARCH ?= sm_75

.PHONY: all cpu clean

all: d3hub_gpu d3hub_cpu

cpu: d3hub_cpu

d3hub_gpu: d3hub.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler "-O3 -Wall -Wno-unknown-pragmas" d3hub.cu -o d3hub_gpu

d3hub_cpu: d3hub.cu
	$(CXX) -O3 -march=native -fopenmp -std=c++17 -Wall -Wextra -x c++ d3hub.cu -o d3hub_cpu

d3hub_cpu_asan: d3hub.cu
	$(CXX) -O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined -x c++ d3hub.cu -o d3hub_cpu_asan

clean:
	rm -f d3hub_gpu d3hub_cpu d3hub_cpu_asan
