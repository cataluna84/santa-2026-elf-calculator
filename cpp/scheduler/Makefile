CXX := g++
CXXFLAGS := -O3 -std=c++20 -Wall -Wextra -Wpedantic -pthread

all: reg_sched_cli test_reg_sched sos_drag_cli test_sos_drag

reg_sched_cli: reg_sched_cli.cpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ reg_sched_cli.cpp

test_reg_sched: test_reg_sched.cpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_reg_sched.cpp

sos_drag_cli: sos_drag_cli.cpp sos_drag_sched.hpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ sos_drag_cli.cpp

test_sos_drag: test_sos_drag.cpp sos_drag_sched.hpp reg_sched.hpp
	$(CXX) $(CXXFLAGS) -o $@ test_sos_drag.cpp

test: test_reg_sched test_sos_drag
	./test_reg_sched
	./test_sos_drag

clean:
	rm -f reg_sched_cli test_reg_sched sos_drag_cli test_sos_drag

.PHONY: all test clean
