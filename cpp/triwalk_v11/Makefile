CXX := g++
CXXFLAGS := -O3 -std=c++20 -march=native -fopenmp -Wall -Wextra -Wpedantic -Werror
ASANFLAGS := -O1 -g -std=c++20 -fopenmp -fsanitize=address,undefined -fno-omit-frame-pointer -Wall -Wextra -Wpedantic -Werror

HEADERS := io.hpp value_set.hpp factor_collapse.hpp cross_merge.hpp rebuilder.hpp hub_insert.hpp memetic_cross.hpp seeder.hpp \
           mitm3_local.hpp internal_lll_hub.hpp midtree_rr.hpp exact_d2_bilin.hpp exact_d2_v9.hpp soft_cap_rescue.hpp engine.hpp \
           rederive.hpp ../d3_twoptr_mitm/d3_table.hpp ../d3_twoptr_mitm/twoptr_matcher.hpp ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: triwalk_v11 test_triwalk_v11

triwalk_v11: triwalk_cli.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ triwalk_cli.cpp

test_triwalk_v11: test_triwalk.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $@ test_triwalk.cpp

test_triwalk_v11_asan: test_triwalk.cpp $(HEADERS)
	$(CXX) $(ASANFLAGS) -o $@ test_triwalk.cpp

test: test_triwalk_v11
	./test_triwalk_v11

test_asan: test_triwalk_v11_asan
	./test_triwalk_v11_asan

clean:
	rm -f triwalk_v11 test_triwalk_v11 test_triwalk_v11_asan

.PHONY: all test test_asan clean
