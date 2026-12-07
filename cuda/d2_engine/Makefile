NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler -Wall,-Wextra
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: d2_engine test_d2_engine

gpu_d2_oracle.o: gpu_d2_oracle.cu gpu_d2_oracle.cuh fast_arith.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_d2_oracle.cu -o gpu_d2_oracle.o

lateral_solver.o: lateral_solver.cpp lateral_solver.hpp gpu_d2_oracle.cuh fast_arith.hpp num_theory.hpp seed_constructor.hpp
	$(CXX) $(CXX_FLAGS) -c lateral_solver.cpp -o lateral_solver.o

main.o: main.cpp lateral_solver.hpp gpu_d2_oracle.cuh io_utils.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_d2_engine.o: test_d2_engine.cpp lateral_solver.hpp gpu_d2_oracle.cuh fast_arith.hpp num_theory.hpp seed_constructor.hpp
	$(CXX) $(CXX_FLAGS) -c test_d2_engine.cpp -o test_d2_engine.o

d2_engine: main.o lateral_solver.o gpu_d2_oracle.o
	$(CXX) $(CXX_FLAGS) main.o lateral_solver.o gpu_d2_oracle.o -o d2_engine $(LDFLAGS)

test_d2_engine: test_d2_engine.o lateral_solver.o gpu_d2_oracle.o
	$(CXX) $(CXX_FLAGS) test_d2_engine.o lateral_solver.o gpu_d2_oracle.o -o test_d2_engine $(LDFLAGS)

test: test_d2_engine
	./test_d2_engine

clean:
	rm -f *.o d2_engine test_d2_engine
