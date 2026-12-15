CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic -I../include -I../scheduler

TARGET = struct_solver
HEADERS = $(wildcard *.hpp) ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: $(TARGET)

$(TARGET): main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

test_struct_v3: test_struct_v3.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o test_struct_v3 test_struct_v3.cpp

test_struct_v4: test_struct_v4.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o test_struct_v4 test_struct_v4.cpp

test_struct_v5: test_struct_v5.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o test_struct_v5 test_struct_v5.cpp

test: test_struct_v3 test_struct_v4 test_struct_v5
	./test_struct_v3
	./test_struct_v4
	./test_struct_v5

clean:
	rm -f $(TARGET) test_struct_v3 test_struct_v4 test_struct_v5

.PHONY: all test clean
