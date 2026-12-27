CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread \
            -Wall -Wextra -Wpedantic -Werror \
            -I../include -I.
LDFLAGS  := -fopenmp -pthread

HEADERS  := exact_c3_table.hpp target_synth.hpp basis_solver.hpp

.PHONY: all test clean

all: dense_pool_cold test_dense_pool_cold

basis_solver.o: basis_solver.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c basis_solver.cpp -o basis_solver.o

main.o: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c main.cpp -o main.o

test_dense_pool_cold.o: test_dense_pool_cold.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c test_dense_pool_cold.cpp -o test_dense_pool_cold.o

dense_pool_cold: main.o basis_solver.o
	$(CXX) $(CXXFLAGS) main.o basis_solver.o -o dense_pool_cold $(LDFLAGS)

test_dense_pool_cold: test_dense_pool_cold.o basis_solver.o
	$(CXX) $(CXXFLAGS) test_dense_pool_cold.o basis_solver.o -o test_dense_pool_cold $(LDFLAGS)

test: test_dense_pool_cold
	./test_dense_pool_cold

clean:
	rm -f *.o dense_pool_cold test_dense_pool_cold
