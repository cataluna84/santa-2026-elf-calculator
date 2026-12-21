CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := types.hpp io.hpp dag.hpp scheduler.hpp synth.hpp moves.hpp sa_engine.hpp

all: dag_sa_lns

dag_sa_lns: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_asan: test_dag_sa_lns.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_dag_sa_lns.cpp

clean:
	rm -f dag_sa_lns test_asan
