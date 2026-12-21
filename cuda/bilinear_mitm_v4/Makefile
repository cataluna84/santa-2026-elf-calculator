NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler -Wall,-Wextra
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: bilinear_mitm_v4 test_bilinear_mitm_v4

bilinear_oracle.o: bilinear_oracle.cu bilinear_oracle.cuh arith_utils.hpp
	$(NVCC) $(NVCC_FLAGS) -c bilinear_oracle.cu -o bilinear_oracle.o

bilinear_solver.o: bilinear_solver.cpp bilinear_solver.hpp bilinear_oracle.cuh arith_utils.hpp ssa_sched.hpp
	$(CXX) $(CXX_FLAGS) -c bilinear_solver.cpp -o bilinear_solver.o

main.o: main.cpp bilinear_solver.hpp bilinear_oracle.cuh io_csv.hpp arith_utils.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_bilinear_mitm_v4.o: test_bilinear_mitm_v4.cpp bilinear_solver.hpp bilinear_oracle.cuh arith_utils.hpp ssa_sched.hpp
	$(CXX) $(CXX_FLAGS) -c test_bilinear_mitm_v4.cpp -o test_bilinear_mitm_v4.o

bilinear_mitm_v4: main.o bilinear_solver.o bilinear_oracle.o
	$(CXX) $(CXX_FLAGS) main.o bilinear_solver.o bilinear_oracle.o -o bilinear_mitm_v4 $(LDFLAGS)

test_bilinear_mitm_v4: test_bilinear_mitm_v4.o bilinear_solver.o bilinear_oracle.o
	$(CXX) $(CXX_FLAGS) test_bilinear_mitm_v4.o bilinear_solver.o bilinear_oracle.o -o test_bilinear_mitm_v4 $(LDFLAGS)

test: test_bilinear_mitm_v4
	./test_bilinear_mitm_v4

clean:
	rm -f *.o bilinear_mitm_v4 test_bilinear_mitm_v4
