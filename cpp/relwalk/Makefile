CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra \
            -I../include -I../scheduler -I../sm_hub_lns -I.
LDFLAGS  := -fopenmp -pthread

HEADERS  := relwalk.hpp ../include/verifier.hpp ../scheduler/reg_sched.hpp ../sm_hub_lns/main.cpp

.PHONY: all test clean

all: relwalk test_relwalk

relwalk: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o relwalk $(LDFLAGS)

test_relwalk: test_relwalk.cpp relwalk.hpp
	$(CXX) $(CXXFLAGS) test_relwalk.cpp -o test_relwalk $(LDFLAGS)

test: test_relwalk
	./test_relwalk

clean:
	rm -f relwalk test_relwalk
