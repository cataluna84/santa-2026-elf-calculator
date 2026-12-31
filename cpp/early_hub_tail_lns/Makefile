CXX      ?= g++
CXXFLAGS := -O3 -std=c++20 -march=native -pthread -Wall -Wextra -I../min_peak_sched

HEADERS  := $(wildcard ../min_peak_sched/*.hpp)

.PHONY: all asan clean

all: early_hub_tail_lns

early_hub_tail_lns: early_hub_tail_lns.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) early_hub_tail_lns.cpp -o early_hub_tail_lns

asan: early_hub_tail_lns.cpp $(HEADERS)
	$(CXX) -O1 -g -std=c++20 -pthread -I../min_peak_sched -fsanitize=address,undefined early_hub_tail_lns.cpp -o early_hub_tail_lns_asan

clean:
	rm -f early_hub_tail_lns early_hub_tail_lns_asan
