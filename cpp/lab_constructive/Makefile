CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := common.hpp heuristics.hpp beam_whole_slp.hpp sa_trunk_slp.hpp ../include/verifier.hpp ../scheduler/reg_sched.hpp

.PHONY: all clean test_asan

all: lab_constructive test_lab_constructive

lab_constructive: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_lab_constructive: test_lab_constructive.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_lab_constructive.cpp

test_lab_constructive_asan: test_lab_constructive.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_lab_constructive.cpp

test_asan: test_lab_constructive_asan
	./test_lab_constructive_asan

clean:
	rm -f lab_constructive test_lab_constructive test_lab_constructive_asan
