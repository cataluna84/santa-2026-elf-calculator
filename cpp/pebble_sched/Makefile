CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra

.PHONY: all clean

all: pebble_sched

pebble_sched: pebble_sched.cpp
	$(CXX) $(CXXFLAGS) pebble_sched.cpp -o pebble_sched

clean:
	rm -f pebble_sched
