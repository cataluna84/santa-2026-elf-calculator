NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH  ?= sm_75
NVCC_FLAGS  = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler "-O3 -Wall -Wextra"
CXX_FLAGS   = -O3 -std=c++20 -Wall -Wextra -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB    = $(shell dirname $(NVCC))/../lib64
LDFLAGS     = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: cosynth_gpu test_cosynth_gpu

cosynth_oracle.o: cosynth_oracle.cu cosynth_oracle.cuh cosynth_arith.cuh
	$(NVCC) $(NVCC_FLAGS) -c cosynth_oracle.cu -o cosynth_oracle.o

cosynth_solver.o: cosynth_solver.cpp cosynth_solver.hpp cosynth_oracle.cuh cosynth_arith.cuh
	$(CXX) $(CXX_FLAGS) -c cosynth_solver.cpp -o cosynth_solver.o

main.o: main.cpp cosynth_solver.hpp cosynth_oracle.cuh cosynth_arith.cuh
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

cosynth_gpu: main.o cosynth_solver.o cosynth_oracle.o
	$(CXX) $(CXX_FLAGS) main.o cosynth_solver.o cosynth_oracle.o -o cosynth_gpu $(LDFLAGS)

test_cosynth_gpu.o: test_cosynth_gpu.cu cosynth_oracle.cuh cosynth_arith.cuh
	$(NVCC) $(NVCC_FLAGS) -c test_cosynth_gpu.cu -o test_cosynth_gpu.o

test_cosynth_gpu: test_cosynth_gpu.o cosynth_oracle.o
	$(NVCC) $(NVCC_FLAGS) test_cosynth_gpu.o cosynth_oracle.o -o test_cosynth_gpu -lpthread

test: test_cosynth_gpu
	./test_cosynth_gpu

clean:
	rm -f *.o cosynth_gpu test_cosynth_gpu
