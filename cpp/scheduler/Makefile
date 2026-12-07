CXX := g++
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread

all: reg_sched_cli test_reg_sched

reg_sched_cli: reg_sched_cli.cpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ reg_sched_cli.cpp

test_reg_sched: test_reg_sched.cpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_reg_sched.cpp

test: test_reg_sched
	./test_reg_sched

clean:
	rm -f reg_sched_cli test_reg_sched

.PHONY: all test clean
