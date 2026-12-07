CXX := g++
CXXFLAGS := -O3 -march=native -std=c++20 -fopenmp -Wall -Wextra -Wpedantic
TARGET := constructor
SRCS := main.cpp
HDRS := types.hpp io.hpp verifier.hpp tiny_solver.hpp structure.hpp dag_polish.hpp pool_beam.hpp p2_mitm.hpp

all: $(TARGET)

$(TARGET): $(SRCS) $(HDRS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) $(SRCS)

clean:
	rm -f $(TARGET)

.PHONY: all clean
