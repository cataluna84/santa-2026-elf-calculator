CXX := g++
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -pthread

HEADERS_V1 := io.hpp bigbank_index.hpp bank_opt.hpp ../include/verifier.hpp
HEADERS_V2 := io.hpp bigbank_v2_index.hpp bigbank_v2_opt.hpp ../include/verifier.hpp

all: bigbank test_bigbank bigbank_v2 test_bigbank_v2

bigbank: main.cpp $(HEADERS_V1)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_bigbank: test_bigbank.cpp $(HEADERS_V1)
	$(CXX) $(CXXFLAGS) -o $@ test_bigbank.cpp

bigbank_v2: bigbank_v2.cpp $(HEADERS_V2)
	$(CXX) $(CXXFLAGS) -o $@ bigbank_v2.cpp

test_bigbank_v2: test_bigbank_v2.cpp $(HEADERS_V2)
	$(CXX) $(CXXFLAGS) -o $@ test_bigbank_v2.cpp

test: test_bigbank test_bigbank_v2
	./test_bigbank
	./test_bigbank_v2

clean:
	rm -f bigbank test_bigbank bigbank_v2 test_bigbank_v2

.PHONY: all test clean
