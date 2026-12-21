CXX ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -Wpedantic -Werror
ASAN_FLAGS := -O1 -g -std=c++20 -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HDRS := types.hpp dag.hpp liveness.hpp portfolio.hpp optimizer.hpp

.PHONY: all clean test_asan

all: min_peak_sched

min_peak_sched: main.cpp $(HDRS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_min_peak_sched_asan: test_min_peak_sched.cpp $(HDRS)
	$(CXX) $(ASAN_FLAGS) -o $@ test_min_peak_sched.cpp

test_asan: test_min_peak_sched_asan
	./test_min_peak_sched_asan

clean:
	rm -f min_peak_sched test_min_peak_sched_asan
