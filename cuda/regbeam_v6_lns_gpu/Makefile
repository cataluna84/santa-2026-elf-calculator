NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler "-Wall -Wextra -fopenmp" -I../../cpp/include -I../../cpp/scheduler -I.
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -fopenmp -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread -fopenmp

.PHONY: all clean test

all: regbeam_v6_lns_gpu test_regbeam_v6_lns_gpu

gpu_engine.o: gpu_engine.cu gpu_engine.cuh common.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_engine.cu -o gpu_engine.o

regbeam_solver.o: regbeam_solver.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c regbeam_solver.cpp -o regbeam_solver.o

main.o: main.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_regbeam_v6_lns_gpu.o: test_regbeam_v6_lns_gpu.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c test_regbeam_v6_lns_gpu.cpp -o test_regbeam_v6_lns_gpu.o

regbeam_v6_lns_gpu: main.o regbeam_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) main.o regbeam_solver.o gpu_engine.o -o regbeam_v6_lns_gpu $(LDFLAGS)

test_regbeam_v6_lns_gpu: test_regbeam_v6_lns_gpu.o regbeam_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) test_regbeam_v6_lns_gpu.o regbeam_solver.o gpu_engine.o -o test_regbeam_v6_lns_gpu $(LDFLAGS)

test: test_regbeam_v6_lns_gpu
	./test_regbeam_v6_lns_gpu

clean:
	rm -f *.o regbeam_v6_lns_gpu test_regbeam_v6_lns_gpu
