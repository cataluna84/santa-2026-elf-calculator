CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := types.hpp exact_verify.hpp d3_table.hpp mitm_search.hpp rolling_engine.hpp io.hpp

all: d3_rolling_synth test_d3_rolling_synth

d3_rolling_synth: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_d3_rolling_synth: test_d3_rolling_synth.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_d3_rolling_synth.cpp

test_d3_rolling_synth_asan: test_d3_rolling_synth.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_d3_rolling_synth.cpp

clean:
	rm -f d3_rolling_synth test_d3_rolling_synth test_d3_rolling_synth_asan

.PHONY: all clean
