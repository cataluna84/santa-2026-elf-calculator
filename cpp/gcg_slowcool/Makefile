CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread

HEADERS := avx2.h clock_inc.h common.h deep_inc.h engine.h gc_inc.h repair.h sched2.h simd.h walk.h

all: gcg

gcg: gcg.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ gcg.cpp

check: gcg
	@echo "run any job with GC_CHECK=1; every result line must end with 'miss 0'"

clean:
	rm -f gcg

.PHONY: all check clean
