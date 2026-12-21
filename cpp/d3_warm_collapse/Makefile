CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := types.hpp exact_verify.hpp io.hpp d3_table.hpp warm_dag.hpp cone_search.hpp collapse_engine.hpp ../scheduler/reg_sched.hpp

all: d3_warm_collapse test_d3_warm_collapse

d3_warm_collapse: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_d3_warm_collapse: test_d3_warm_collapse.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_d3_warm_collapse.cpp

test_d3_warm_collapse_asan: test_d3_warm_collapse.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_d3_warm_collapse.cpp

clean:
	rm -f d3_warm_collapse test_d3_warm_collapse test_d3_warm_collapse_asan

.PHONY: all clean
