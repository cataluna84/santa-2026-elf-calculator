CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread \
            -Wall -Wextra -Wpedantic -Werror \
            -I../include -I../scheduler -I.
LDFLAGS  := -fopenmp -pthread

HEADERS  := sm_arith.hpp sm_dag.hpp sm_matcher.hpp sm_algebra.hpp sm_beam.hpp sm_engine.hpp \
            ../include/verifier.hpp ../scheduler/reg_sched.hpp

.PHONY: all test clean

all: sm_hub_lns test_sm_hub_lns

sm_hub_lns: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) main.cpp -o sm_hub_lns $(LDFLAGS)

test_sm_hub_lns: test_sm_hub_lns.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) test_sm_hub_lns.cpp -o test_sm_hub_lns $(LDFLAGS)

test: test_sm_hub_lns
	./test_sm_hub_lns

clean:
	rm -f sm_hub_lns test_sm_hub_lns
