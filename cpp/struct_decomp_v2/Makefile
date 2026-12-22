CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic -Werror
INCLUDES := -I..

.PHONY: all clean test

all: sd2_extract sd2_compile test_sd2

sd2_extract: main_extract.cpp common.hpp hypergraph_extract.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) main_extract.cpp -o sd2_extract

sd2_compile: main_compile.cpp common.hpp tail_compress.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) main_compile.cpp -o sd2_compile

test_sd2: test_struct_decomp_v2.cpp common.hpp hypergraph_extract.hpp tail_compress.hpp
	$(CXX) $(CXXFLAGS) $(INCLUDES) test_struct_decomp_v2.cpp -o test_sd2

clean:
	rm -f sd2_extract sd2_compile test_sd2
