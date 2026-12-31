CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra

.PHONY: all clean

all: pebble_sched

pebble_sched: pebble_sched.cpp
	$(CXX) $(CXXFLAGS) pebble_sched.cpp -o pebble_sched

pebble_sched_asan: pebble_sched.cpp
	$(CXX) -O1 -g -std=c++20 -fopenmp -Wall -Wextra -fsanitize=address,undefined -fno-sanitize-recover=all pebble_sched.cpp -o pebble_sched_asan

clean:
	rm -f pebble_sched pebble_sched_asan
