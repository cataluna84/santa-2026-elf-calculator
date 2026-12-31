CXX      ?= g++
CXXFLAGS := -O3 -march=native -std=c++17 -Wall -Wextra -Wno-misleading-indentation -Wno-missing-field-initializers

.PHONY: all clean

all: egx.so

egx.so: egx.cpp
	$(CXX) $(CXXFLAGS) -shared -fPIC egx.cpp -o egx.so

clean:
	rm -f egx.so
