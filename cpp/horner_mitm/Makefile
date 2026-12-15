CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -pthread -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -fopenmp -pthread -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := arith.hpp forward_oracle.hpp backward_horner.hpp horner_warm.hpp horner_cold.hpp \
           ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: horner_mitm test_horner_mitm

horner_mitm: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_horner_mitm: test_horner_mitm.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_horner_mitm.cpp

test_horner_mitm_asan: test_horner_mitm.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_horner_mitm.cpp

test: test_horner_mitm
	./test_horner_mitm

test_asan: test_horner_mitm_asan
	./test_horner_mitm_asan

clean:
	rm -f horner_mitm test_horner_mitm test_horner_mitm_asan

.PHONY: all test test_asan clean
