CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic

HEADERS := io.hpp value_set.hpp factor_collapse.hpp cross_merge.hpp rebuilder.hpp hub_insert.hpp memetic_cross.hpp seeder.hpp engine.hpp \
           ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: triwalk test_triwalk

triwalk: triwalk_cli.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ triwalk_cli.cpp

test_triwalk: test_triwalk.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_triwalk.cpp

test: test_triwalk
	./test_triwalk

clean:
	rm -f triwalk test_triwalk

.PHONY: all test clean
