NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler -Wall,-Wextra -isystem ../../cpp/include -isystem ../../cpp/scheduler -I.
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: gpu_synth_v2 test_gpu_synth_v2

gpu_oracle.o: gpu_oracle.cu gpu_oracle.cuh arith.hpp
	$(NVCC) $(NVCC_FLAGS) -c gpu_oracle.cu -o gpu_oracle.o

synth_engine.o: synth_engine.cpp synth_engine.hpp gpu_oracle.cuh bank_gen.hpp compiler.hpp arith.hpp
	$(CXX) $(CXX_FLAGS) -c synth_engine.cpp -o synth_engine.o

main.o: main.cpp synth_engine.hpp io_utils.hpp arith.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_gpu_synth_v2.o: test_gpu_synth_v2.cu synth_engine.hpp gpu_oracle.cuh bank_gen.hpp compiler.hpp io_utils.hpp arith.hpp
	$(NVCC) $(NVCC_FLAGS) -c test_gpu_synth_v2.cu -o test_gpu_synth_v2.o

gpu_synth_v2: main.o synth_engine.o gpu_oracle.o
	$(CXX) $(CXX_FLAGS) main.o synth_engine.o gpu_oracle.o -o gpu_synth_v2 $(LDFLAGS)

test_gpu_synth_v2: test_gpu_synth_v2.o synth_engine.o gpu_oracle.o
	$(CXX) $(CXX_FLAGS) test_gpu_synth_v2.o synth_engine.o gpu_oracle.o -o test_gpu_synth_v2 $(LDFLAGS)

test: test_gpu_synth_v2
	./test_gpu_synth_v2

clean:
	rm -f *.o gpu_synth_v2 test_gpu_synth_v2
