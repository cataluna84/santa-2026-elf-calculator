CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread \
            -Wall -Wextra -Wpedantic -Werror \
            -I../include -I../scheduler -I.
LDFLAGS  := -fopenmp -pthread

HEADERS  := d3_table.hpp twoptr_matcher.hpp dag_dce_packer.hpp solver.hpp \
            ../include/verifier.hpp ../scheduler/reg_sched.hpp

.PHONY: all test clean

all: d3_twoptr_mitm test_d3_twoptr_mitm

d3_twoptr_mitm: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o d3_twoptr_mitm $(LDFLAGS)

test_d3_twoptr_mitm: test_d3_twoptr_mitm.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) test_d3_twoptr_mitm.cpp -o test_d3_twoptr_mitm $(LDFLAGS)

test: test_d3_twoptr_mitm
	./test_d3_twoptr_mitm

clean:
	rm -f d3_twoptr_mitm test_d3_twoptr_mitm
