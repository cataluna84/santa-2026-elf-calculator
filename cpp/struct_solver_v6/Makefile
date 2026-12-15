CXX ?= g++
CXXFLAGS ?= -O3 -std=c++20 -march=native -Wall -Wextra -Wpedantic -pthread -I../include -I../scheduler

TARGET = struct_solver_v6
TEST_BIN = test_struct_v6
HEADERS = common.hpp vac_div.hpp lll_lattice.hpp euclidean_hub.hpp warm_graft.hpp portfolio_v6.hpp \
          ../include/verifier.hpp ../scheduler/reg_sched.hpp

all: $(TARGET) $(TEST_BIN)

$(TARGET): main.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TARGET) main.cpp

$(TEST_BIN): test_struct_v6.cpp $(HEADERS)
	$(CXX) $(CXXFLAGS) -o $(TEST_BIN) test_struct_v6.cpp

test: $(TEST_BIN)
	./$(TEST_BIN)

clean:
	rm -f $(TARGET) $(TEST_BIN)

.PHONY: all test clean
