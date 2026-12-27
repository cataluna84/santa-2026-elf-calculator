CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread \
            -Wall -Wextra -Wpedantic -Werror \
            -I../include -I../scheduler -I.
LDFLAGS  := -fopenmp -pthread

HEADERS  := exact_d3_table.hpp rev_frontier.hpp reg_packer.hpp joint_basis_solver.hpp

.PHONY: all test clean

all: joint_basis_d3 test_joint_basis_d3

joint_basis_solver.o: joint_basis_solver.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c joint_basis_solver.cpp -o joint_basis_solver.o

main.o: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c main.cpp -o main.o

test_joint_basis_d3.o: test_joint_basis_d3.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -c test_joint_basis_d3.cpp -o test_joint_basis_d3.o

joint_basis_d3: main.o joint_basis_solver.o
	$(CXX) $(CXXFLAGS) main.o joint_basis_solver.o -o joint_basis_d3 $(LDFLAGS)

test_joint_basis_d3: test_joint_basis_d3.o joint_basis_solver.o
	$(CXX) $(CXXFLAGS) test_joint_basis_d3.o joint_basis_solver.o -o test_joint_basis_d3 $(LDFLAGS)

test: test_joint_basis_d3
	./test_joint_basis_d3

clean:
	rm -f *.o joint_basis_d3 test_joint_basis_d3
