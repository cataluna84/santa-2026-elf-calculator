CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := common.hpp repair_engine.hpp cold_init.hpp trunk_sa_v2.hpp ../include/verifier.hpp ../scheduler/reg_sched.hpp

.PHONY: all clean test_asan

all: trunk_sa_v2 test_trunk_sa_v2

trunk_sa_v2: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_trunk_sa_v2: test_trunk_sa_v2.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_trunk_sa_v2.cpp

test_trunk_sa_v2_asan: test_trunk_sa_v2.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_trunk_sa_v2.cpp

test_asan: test_trunk_sa_v2_asan
	./test_trunk_sa_v2_asan

clean:
	rm -f trunk_sa_v2 test_trunk_sa_v2 test_trunk_sa_v2_asan
