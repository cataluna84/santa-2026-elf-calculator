CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := common.hpp nt.hpp dag_builder.hpp module_shared.hpp module_mult.hpp module_mixed.hpp \
           ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: struct_inv test_struct_inv

struct_inv: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_struct_inv: test_struct_inv.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_struct_inv.cpp

test_struct_inv_asan: test_struct_inv.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_struct_inv.cpp

test: test_struct_inv
	./test_struct_inv

test_asan: test_struct_inv_asan
	./test_struct_inv_asan

clean:
	rm -f struct_inv test_struct_inv test_struct_inv_asan

.PHONY: all test test_asan clean
