CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -Wall -Wextra -fopenmp -I../include

.PHONY: all clean test

all: d3mitm test_d3mitm

d3mitm: d3mitm.cpp io.hpp bank.hpp d3_table.hpp factor.hpp mitm_solver.hpp ../include/verifier.hpp
	$(CXX) $(CXXFLAGS) -o $@ d3mitm.cpp

test_d3mitm: test_d3mitm.cpp io.hpp bank.hpp d3_table.hpp factor.hpp mitm_solver.hpp ../include/verifier.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_d3mitm.cpp

test: test_d3mitm
	./test_d3mitm

clean:
	rm -f d3mitm test_d3mitm
