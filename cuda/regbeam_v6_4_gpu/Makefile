NVCC ?= $(shell if [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler "-Wall -Wextra -fopenmp" -I../../cpp/include -I../../cpp/scheduler -I.
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -fopenmp -I../../cpp/include -I../../cpp/scheduler -I.
HOST_CXX_FLAGS = -O3 -std=c++20 -Wall -Wextra -Wpedantic -Werror -fopenmp -DREGBEAM_CPU_HOST_TEST -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread -fopenmp
HOST_LDFLAGS = -lpthread -fopenmp

.PHONY: all clean test host_test test_host

all: regbeam_v6_4_gpu test_regbeam_v6_4_gpu

gpu_engine.o: gpu_engine.cu gpu_engine.cuh common.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_engine.cu -o gpu_engine.o

regbeam_solver.o: regbeam_solver.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c regbeam_solver.cpp -o regbeam_solver.o

main.o: main.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_regbeam_v6_4_gpu.o: test_regbeam_v6_4_gpu.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(CXX_FLAGS) -c test_regbeam_v6_4_gpu.cpp -o test_regbeam_v6_4_gpu.o

regbeam_v6_4_gpu: main.o regbeam_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) main.o regbeam_solver.o gpu_engine.o -o regbeam_v6_4_gpu $(LDFLAGS)

test_regbeam_v6_4_gpu: test_regbeam_v6_4_gpu.o regbeam_solver.o gpu_engine.o
	$(CXX) $(CXX_FLAGS) test_regbeam_v6_4_gpu.o regbeam_solver.o gpu_engine.o -o test_regbeam_v6_4_gpu $(LDFLAGS)

test: test_regbeam_v6_4_gpu
	./test_regbeam_v6_4_gpu

# Pure CPU host-logic build (-Wall -Wextra -Wpedantic -Werror, 0.000h GPU)
regbeam_solver_host.o: regbeam_solver.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(HOST_CXX_FLAGS) -c regbeam_solver.cpp -o regbeam_solver_host.o

gpu_engine_cpu_stub.o: gpu_engine_cpu_stub.cpp gpu_engine.cuh common.hpp
	$(CXX) $(HOST_CXX_FLAGS) -c gpu_engine_cpu_stub.cpp -o gpu_engine_cpu_stub.o

test_regbeam_v6_4_host.o: test_regbeam_v6_4_gpu.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(HOST_CXX_FLAGS) -c test_regbeam_v6_4_gpu.cpp -o test_regbeam_v6_4_host.o

main_host.o: main.cpp regbeam_solver.hpp live_reg_machine.hpp gpu_engine.cuh common.hpp
	$(CXX) $(HOST_CXX_FLAGS) -c main.cpp -o main_host.o

test_regbeam_v6_4_host: test_regbeam_v6_4_host.o regbeam_solver_host.o gpu_engine_cpu_stub.o main_host.o
	$(CXX) $(HOST_CXX_FLAGS) test_regbeam_v6_4_host.o regbeam_solver_host.o gpu_engine_cpu_stub.o -o test_regbeam_v6_4_host $(HOST_LDFLAGS)

host_test: test_regbeam_v6_4_host

test_host: test_regbeam_v6_4_host
	./test_regbeam_v6_4_host

clean:
	rm -f *.o regbeam_v6_4_gpu test_regbeam_v6_4_gpu test_regbeam_v6_4_host
