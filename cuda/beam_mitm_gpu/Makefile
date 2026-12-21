NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler "-Wall -Wextra -fopenmp" -I../../cpp/include -I../../cpp/scheduler -I.
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -fopenmp -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread -fopenmp

.PHONY: all clean test

all: beam_mitm_gpu test_beam_mitm_gpu

gpu_engine.o: gpu_engine.cu gpu_engine.cuh common.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_engine.cu -o gpu_engine.o

dag_solver.o: dag_solver.cpp dag_solver.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c dag_solver.cpp -o dag_solver.o

main.o: main.cpp dag_solver.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_beam_mitm_gpu.o: test_beam_mitm_gpu.cpp dag_solver.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c test_beam_mitm_gpu.cpp -o test_beam_mitm_gpu.o

beam_mitm_gpu: main.o dag_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) main.o dag_solver.o gpu_engine.o -o beam_mitm_gpu $(LDFLAGS)

test_beam_mitm_gpu: test_beam_mitm_gpu.o dag_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) test_beam_mitm_gpu.o dag_solver.o gpu_engine.o -o test_beam_mitm_gpu $(LDFLAGS)

test: test_beam_mitm_gpu
	./test_beam_mitm_gpu

clean:
	rm -f *.o beam_mitm_gpu test_beam_mitm_gpu
