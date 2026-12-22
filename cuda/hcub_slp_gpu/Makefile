NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++17 -arch=$(CUDA_ARCH) -Xcompiler "-Wall -Wextra" -I. -I../../cpp/scheduler
CXX_FLAGS  = -O3 -std=c++17 -Wall -Wextra -I. -I../../cpp/scheduler
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: hcub_slp_gpu test_hcub_slp_gpu

gpu_hcub.o: gpu_hcub.cu gpu_hcub.cuh common.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_hcub.cu -o gpu_hcub.o

hcub_solver.o: hcub_solver.cpp hcub_solver.hpp gpu_hcub.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c hcub_solver.cpp -o hcub_solver.o

main.o: main.cpp hcub_solver.hpp gpu_hcub.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_hcub_slp_gpu.o: test_hcub_slp_gpu.cpp hcub_solver.hpp gpu_hcub.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c test_hcub_slp_gpu.cpp -o test_hcub_slp_gpu.o

hcub_slp_gpu: main.o hcub_solver.o gpu_hcub.o
	$(CXX) $(CXX_FLAGS) main.o hcub_solver.o gpu_hcub.o -o hcub_slp_gpu $(LDFLAGS)

test_hcub_slp_gpu: test_hcub_slp_gpu.o hcub_solver.o gpu_hcub.o
	$(CXX) $(CXX_FLAGS) test_hcub_slp_gpu.o hcub_solver.o gpu_hcub.o -o test_hcub_slp_gpu $(LDFLAGS)

test: test_hcub_slp_gpu
	./test_hcub_slp_gpu

clean:
	rm -f *.o hcub_slp_gpu test_hcub_slp_gpu
