CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -fopenmp -Wall -Wextra -Wpedantic -Werror
ASAN_FLAGS := -O1 -g -std=c++20 -pthread -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

.PHONY: all test clean

all: joint_beam_synth

joint_beam_synth: main.cpp beam_solver.hpp potential.hpp types.hpp
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_joint_beam_synth_asan: test_joint_beam_synth.cpp beam_solver.hpp potential.hpp types.hpp
	$(CXX) $(ASAN_FLAGS) -o $@ test_joint_beam_synth.cpp

test: test_joint_beam_synth_asan
	./test_joint_beam_synth_asan

clean:
	rm -f joint_beam_synth test_joint_beam_synth_asan
