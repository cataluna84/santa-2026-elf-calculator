NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler "-Wall -Wextra" -I.
CXX_FLAGS  = -O3 -std=c++17 -Wall -Wextra -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: stamppool_gpu test_stamppool_gpu

gpu_pool.o: gpu_pool.cu gpu_pool.cuh common.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_pool.cu -o gpu_pool.o

solver.o: solver.cpp solver.hpp gpu_pool.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c solver.cpp -o solver.o

main.o: main.cpp solver.hpp gpu_pool.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_stamppool_gpu.o: test_stamppool_gpu.cpp solver.hpp gpu_pool.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c test_stamppool_gpu.cpp -o test_stamppool_gpu.o

stamppool_gpu: main.o solver.o gpu_pool.o
	$(CXX) $(CXX_FLAGS) main.o solver.o gpu_pool.o -o stamppool_gpu $(LDFLAGS)

test_stamppool_gpu: test_stamppool_gpu.o solver.o gpu_pool.o
	$(CXX) $(CXX_FLAGS) test_stamppool_gpu.o solver.o gpu_pool.o -o test_stamppool_gpu $(LDFLAGS)

test: test_stamppool_gpu
	./test_stamppool_gpu

clean:
	rm -f *.o stamppool_gpu test_stamppool_gpu
