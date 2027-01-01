CXX ?= g++
CXXFLAGS ?= -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wno-unused-function
INCLUDES = -I../scheduler -I../include

all: cleanroom_gcg

cleanroom_gcg: cleanroom_gcg.cpp ../scheduler/reg_sched.hpp ../include/verifier.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) cleanroom_gcg.cpp -o cleanroom_gcg

cleanroom_gcg_asan: cleanroom_gcg.cpp ../scheduler/reg_sched.hpp ../include/verifier.hpp
	$(CXX) -O1 -g -std=c++20 -fsanitize=address,undefined -Wall -Wextra -Wno-unused-function -Wno-unknown-pragmas $(INCLUDES) cleanroom_gcg.cpp -o cleanroom_gcg_asan

test: cleanroom_gcg
	./cleanroom_gcg --self-test

clean:
	rm -f cleanroom_gcg cleanroom_gcg_asan

.PHONY: all test clean
