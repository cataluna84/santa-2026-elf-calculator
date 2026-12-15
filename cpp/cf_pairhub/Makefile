CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := arith.hpp cf_convergents.hpp fast_cost_oracle.hpp ssa_sched.hpp \
           cf_warm_opt.hpp cf_cold_synth.hpp \
           ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: cf_pairhub test_cf_pairhub

cf_pairhub: main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ main.cpp

test_cf_pairhub: test_cf_pairhub.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_cf_pairhub.cpp

test_cf_pairhub_asan: test_cf_pairhub.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_cf_pairhub.cpp

test: test_cf_pairhub
	./test_cf_pairhub

test_asan: test_cf_pairhub_asan
	./test_cf_pairhub_asan

clean:
	rm -f cf_pairhub test_cf_pairhub test_cf_pairhub_asan

.PHONY: all test test_asan clean
