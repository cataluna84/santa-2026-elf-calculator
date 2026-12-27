#pragma once
#include <vector>
using U = unsigned long long;
struct Hit {
    unsigned x,y,op;
};
struct Query {
    std::vector<Hit> hits;
    U attempted=0,collision=0;
};
void device_init(int gpu);
Query search(const std::vector<U>& values,unsigned starts,U target,U limit,int budget);
