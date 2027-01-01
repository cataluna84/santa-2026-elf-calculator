NVCC ?= $(shell command -v nvcc || echo /usr/local/cuda/bin/nvcc)
CXX  ?= g++
ARCH ?= sm_75

.PHONY: all cpu clean

all: slides_gpu slides_cpu

cpu: slides_cpu

slides_gpu: slides.cu
	$(NVCC) -O3 -std=c++17 -arch=$(ARCH) -Xcompiler "-O3 -Wall -Wextra" slides.cu -o slides_gpu

slides_cpu: slides.cu
	$(CXX) -O3 -march=native -std=c++17 -Wall -Wextra -x c++ slides.cu -o slides_cpu

slides_cpu_asan: slides.cu
	$(CXX) -O1 -g -std=c++17 -Wall -Wextra -fsanitize=address,undefined -x c++ slides.cu -o slides_cpu_asan

clean:
	rm -f slides_gpu slides_cpu slides_cpu_asan
