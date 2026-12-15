NVCC ?= $(shell if [ -x /usr/local/cuda-13.5/bin/nvcc ]; then echo /usr/local/cuda-13.5/bin/nvcc; elif [ -x /usr/local/cuda/bin/nvcc ]; then echo /usr/local/cuda/bin/nvcc; else which nvcc; fi)
CXX  ?= g++

CUDA_ARCH ?= sm_75
NVCC_FLAGS = -O3 -std=c++20 -arch=$(CUDA_ARCH) -Xcompiler -Wall,-Wextra -isystem ../../cpp/include -isystem ../../cpp/scheduler -I.
CXX_FLAGS  = -O3 -std=c++20 -Wall -Wextra -I../../cpp/include -I../../cpp/scheduler -I.
CUDA_LIB   = $(shell dirname $(NVCC))/../lib64
LDFLAGS    = -L$(CUDA_LIB) -Wl,-rpath,$(CUDA_LIB) -lcudart -lpthread

.PHONY: all clean test

all: rolling_synth_v4 test_rolling_synth_v4

rolling_oracle.o: rolling_oracle.cu rolling_oracle.cuh arith.hpp
	$(NVCC) $(NVCC_FLAGS) -c rolling_oracle.cu -o rolling_oracle.o

rolling_engine.o: rolling_engine.cpp rolling_engine.hpp rolling_oracle.cuh pool_manager.hpp arith.hpp
	$(CXX) $(CXX_FLAGS) -c rolling_engine.cpp -o rolling_engine.o

main.o: main.cpp rolling_engine.hpp io_utils.hpp arith.hpp
	$(CXX) $(CXX_FLAGS) -c main.cpp -o main.o

test_rolling_synth_v4.o: test_rolling_synth_v4.cu rolling_engine.hpp rolling_oracle.cuh pool_manager.hpp io_utils.hpp arith.hpp
	$(NVCC) $(NVCC_FLAGS) -c test_rolling_synth_v4.cu -o test_rolling_synth_v4.o

rolling_synth_v4: main.o rolling_engine.o rolling_oracle.o
	$(CXX) $(CXX_FLAGS) main.o rolling_engine.o rolling_oracle.o -o rolling_synth_v4 $(LDFLAGS)

test_rolling_synth_v4: test_rolling_synth_v4.o rolling_engine.o rolling_oracle.o
	$(CXX) $(CXX_FLAGS) test_rolling_synth_v4.o rolling_engine.o rolling_oracle.o -o test_rolling_synth_v4 $(LDFLAGS)

test: test_rolling_synth_v4
	./test_rolling_synth_v4

clean:
	rm -f *.o rolling_synth_v4 test_rolling_synth_v4
