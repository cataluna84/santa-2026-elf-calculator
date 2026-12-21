CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -fopenmp -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := common.hpp io.hpp hub_splicer.hpp jvasc_splicer.hpp window_rewriter.hpp engine.hpp \
           ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: struct_lns_v2 test_struct_lns_v2

struct_lns_v2: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_struct_lns_v2: test_struct_lns_v2.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_struct_lns_v2.cpp

test_struct_lns_v2_asan: test_struct_lns_v2.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_struct_lns_v2.cpp

test: test_struct_lns_v2
	./test_struct_lns_v2

test_asan: test_struct_lns_v2_asan
	./test_struct_lns_v2_asan

clean:
	rm -f struct_lns_v2 test_struct_lns_v2 test_struct_lns_v2_asan

.PHONY: all test test_asan clean
