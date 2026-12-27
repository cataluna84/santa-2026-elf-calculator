#include <bits/stdc++.h>
#include "cpp/struct_lns_v2/window_rewriter.hpp"

int main() {
    using namespace struct_lns;
    u64 limit;
    int bound,n,m,k;
    if (!(std::cin >> limit >> bound >> n >> m >> k)) return 2;
    std::vector<u64> safe(n), exits(m), base(k), added;
    for (auto& v : safe) std::cin >> v;
    for (auto& v : exits) std::cin >> v;
    for (auto& v : base) std::cin >> v;
    if (!std::cin.good()) return 3;
    std::unordered_set<u64> full(safe.begin(),safe.end());
    if (!resynth_window_outputs(base, safe, full, exits, limit, bound, 20, added)) {
        std::cout << "-1\n";
        return 0;
    }
    std::cout << added.size();
    for (u64 x : added) std::cout << ' ' << x;
    std::cout << '\n';
}
