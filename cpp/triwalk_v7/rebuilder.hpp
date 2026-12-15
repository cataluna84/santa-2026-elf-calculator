#pragma once

// High-Throughput Surgical Target Rebuilder (v2 — Zero-Copy Overlay + Fast Split MITM + Residue-Seeded Beam):
// - Compact StampedU64Set PoolIndex with O(1) zero-copy overlay for multi-target & hub trials
// - Split-range Cost-2 (~2 us) and Split-range Cost-3A (~0.1 ms) with ceiling-safe division
// - Fast prioritized Cost-3B caterpillar + Cost-3C algebraic self-reuse
// - Layer 4 K*S1 + S1*S1 product-residue search with Cost-3A closure on top residues + shifted factoring
// - Layer 5 residue-seeded ceiling-aware backward beam search with 2-subgoal divmod splits
// - Multi-target joint rebuild (zero-copy growing pool + B1 bridge intersection + GCD + CF hubs)

#include "value_set.hpp"

#include <algorithm>
#include <array>
#include <bit>
#include <cmath>
#include <cstdint>
#include <limits>
#include <unordered_map>
#include <unordered_set>
#include <utility>
#include <vector>

namespace triwalk {

// ============================================================================
// PoolIndex with Zero-Copy Overlay: Fast S1(K) hash set + sorted array
// ============================================================================

struct PoolIndex {
    uint64_t value_limit = 0;
    bool has_starts = false;
    std::vector<uint64_t> K_sorted;
    std::vector<uint64_t> K_idx_vals;
    std::vector<uint64_t> K_small;
    StampedU64Set K_set;
    StampedU64Set S1_set;
    std::vector<uint64_t> S1_sorted;

    // Zero-copy temporary overlay (for multi-target growing pool & Move-3 hub trials!)
    bool has_overlay = false;
    std::vector<uint64_t> ov_K;
    StampedU64Set ov_K_set;
    StampedU64Set ov_S1_set;
    std::vector<uint64_t> ov_S1_sorted;

    // Compact scale-filtered Depth-2 cache: val = parent_u op w (parent_u in S1, w in K).
    // Adding {parent_u, val} to K is a complete 2-op derivation of val (no extra witness needed!).
    struct D2Entry {
        uint64_t val = 0;
        uint64_t parent_u = 0;
    };
    bool has_d2 = false;
    std::vector<D2Entry> D2_sorted;
    StampedU64Map D2_map;

    // Move 12 (Triwalk v5): Lightweight open-addressed D2_local witness oracle (<= 16,384 entries)
    // built lazily over top small + high-fanout K nodes; preserved across identical K hashes!
    bool has_d2_local = false;
    uint64_t K_base_hash = 0ULL;
    uint64_t d2_local_hash = 0ULL;
    StampedU64Map D2_local_map;

    static constexpr std::size_t kMaxIndexedK = 128;

    void clear_d2() noexcept {
        if (!has_d2) return;
        has_d2 = false;
        D2_sorted.clear();
        D2_map.clear();
    }

    void clear_d2_local() noexcept {
        if (!has_d2_local) return;
        has_d2_local = false;
        d2_local_hash = 0ULL;
        D2_local_map.clear();
    }

    void clear_overlay() noexcept {
        if (!has_overlay) return;
        has_overlay = false;
        ov_K.clear();
        ov_K_set.clear();
        ov_S1_set.clear();
        ov_S1_sorted.clear();
    }

    void build(
        const PuzzleContext& ctx,
        const std::vector<uint64_t>& pool,
        const std::vector<uint64_t>& focus_targets = {}) {
        clear_overlay();
        clear_d2();
        value_limit = ctx.value_limit;
        has_starts = ctx.has_starts;

        K_sorted = pool;
        std::sort(K_sorted.begin(), K_sorted.end());
        K_sorted.erase(std::unique(K_sorted.begin(), K_sorted.end()), K_sorted.end());
        K_base_hash = compute_zobrist(K_sorted);
        if (has_d2_local && d2_local_hash != K_base_hash) {
            clear_d2_local();
        }

        K_set.init(K_sorted.size() + 32);
        for (uint64_t v : K_sorted) K_set.insert(v);

        K_small.clear();
        for (uint64_t v : K_sorted) {
            if (v <= 4096ULL || K_small.size() < 28) {
                K_small.push_back(v);
                if (K_small.size() >= 48) break;
            }
        }

        if (K_sorted.size() <= kMaxIndexedK) {
            K_idx_vals = K_sorted;
        } else {
            K_idx_vals.clear();
            K_idx_vals.reserve(kMaxIndexedK);
            StampedU64Set picked;
            picked.init(kMaxIndexedK + 32);
            auto add_pick = [&](uint64_t v) {
                if (K_idx_vals.size() < kMaxIndexedK && picked.insert(v)) {
                    K_idx_vals.push_back(v);
                }
            };
            for (uint64_t sv : ctx.unique_starts) {
                if (K_set.contains(sv)) add_pick(sv);
            }
            for (std::size_t i = 0; i < std::min<std::size_t>(96, K_sorted.size()); ++i) {
                add_pick(K_sorted[i]);
            }
            // Stratified geometric coverage across all bit scales (0..60)
            for (int b = 4; b <= 60; b += 2) {
                uint64_t probe = (b < 63) ? (1ULL << b) : value_limit;
                auto it = std::lower_bound(K_sorted.begin(), K_sorted.end(), probe);
                if (it != K_sorted.end()) add_pick(*it);
                if (it != K_sorted.begin()) add_pick(*(it - 1));
            }
            for (uint64_t ft : focus_targets) {
                auto it = std::lower_bound(K_sorted.begin(), K_sorted.end(), ft);
                int pos = static_cast<int>(it - K_sorted.begin());
                int n = static_cast<int>(K_sorted.size());
                for (int d = -5; d <= 5; ++d) {
                    int idx = pos + d;
                    if (idx >= 0 && idx < n) add_pick(K_sorted[static_cast<std::size_t>(idx)]);
                }
                uint64_t sq = isqrt_u64(ft);
                auto it2 = std::lower_bound(K_sorted.begin(), K_sorted.end(), sq);
                int pos2 = static_cast<int>(it2 - K_sorted.begin());
                for (int d = -4; d <= 4; ++d) {
                    int idx = pos2 + d;
                    if (idx >= 0 && idx < n) add_pick(K_sorted[static_cast<std::size_t>(idx)]);
                }
                uint64_t cb = static_cast<uint64_t>(std::cbrt(static_cast<long double>(ft)));
                auto it3 = std::lower_bound(K_sorted.begin(), K_sorted.end(), cb);
                int pos3 = static_cast<int>(it3 - K_sorted.begin());
                for (int d = -3; d <= 3; ++d) {
                    int idx = pos3 + d;
                    if (idx >= 0 && idx < n) add_pick(K_sorted[static_cast<std::size_t>(idx)]);
                }
            }
            std::size_t rem = kMaxIndexedK - K_idx_vals.size();
            if (rem > 0) {
                std::size_t step = std::max<std::size_t>(1, K_sorted.size() / rem);
                for (std::size_t i = 0; i < K_sorted.size() && K_idx_vals.size() < kMaxIndexedK; i += step) {
                    add_pick(K_sorted[i]);
                }
            }
            std::sort(K_idx_vals.begin(), K_idx_vals.end());
        }

        const std::size_t M = K_idx_vals.size();
        const std::size_t est_s1 = std::min<std::size_t>(65536, std::max<std::size_t>(4096, M * M));
        S1_set.init(est_s1);
        S1_sorted.clear();
        S1_sorted.reserve(std::min<std::size_t>(48000, M * M + 64));

        auto emit_s1 = [&](uint64_t z) {
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z)) return;
            if (S1_set.insert(z)) S1_sorted.push_back(z);
        };

        if (has_starts && !K_set.contains(1ULL)) emit_s1(1ULL);

        for (std::size_t i = 0; i < M; ++i) {
            const uint64_t x = K_idx_vals[i];
            if (x <= value_limit - x) emit_s1(x + x);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= value_limit) emit_s1(x * x);

            bool add_ok = true;
            bool mul_ok = true;
            for (std::size_t j = i + 1; j < M; ++j) {
                const uint64_t y = K_idx_vals[j];
                if (add_ok) {
                    if (x <= value_limit - y) emit_s1(x + y);
                    else add_ok = false;
                }
                emit_s1(y - x);
                if (mul_ok) {
                    u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                    if (p <= value_limit) emit_s1(static_cast<uint64_t>(p));
                    else mul_ok = false;
                }
                if (x > 1ULL && x <= (y >> 1) &&
                    std::countr_zero(x) <= std::countr_zero(y) &&
                    (y % x) == 0ULL) {
                    emit_s1(y / x);
                }
            }
        }
        std::sort(S1_sorted.begin(), S1_sorted.end());
    }

    // Zero-copy temporary overlay addition (pairs new values against K_idx_vals and existing ov_K)
    void add_overlay_values(const std::vector<uint64_t>& new_vals) {
        if (!has_overlay) {
            has_overlay = true;
            ov_K.clear();
            ov_K_set.init(64);
            ov_S1_set.init(4096);
            ov_S1_sorted.clear();
        }
        std::vector<uint64_t> fresh;
        fresh.reserve(new_vals.size());
        for (uint64_t v : new_vals) {
            if (v == 0ULL || v > value_limit) continue;
            if (!K_set.contains(v) && ov_K_set.insert(v)) {
                ov_K.push_back(v);
                fresh.push_back(v);
            }
        }
        if (fresh.empty()) return;
        std::sort(ov_K.begin(), ov_K.end());

        const std::size_t old_len = ov_S1_sorted.size();
        auto emit_ov = [&](uint64_t z) {
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z) || ov_K_set.contains(z)) return;
            if (S1_set.contains(z)) return;
            if (ov_S1_set.insert(z)) ov_S1_sorted.push_back(z);
        };

        auto pair_with = [&](uint64_t v, uint64_t y) {
            if (v == y) return;
            uint64_t lo = (v < y) ? v : y;
            uint64_t hi = (v < y) ? y : v;
            if (lo <= value_limit - hi) emit_ov(lo + hi);
            emit_ov(hi - lo);
            u128 p = static_cast<u128>(lo) * static_cast<u128>(hi);
            if (p <= value_limit) emit_ov(static_cast<uint64_t>(p));
            if (lo > 1ULL && lo <= (hi >> 1) &&
                std::countr_zero(lo) <= std::countr_zero(hi) &&
                (hi % lo) == 0ULL) {
                emit_ov(hi / lo);
            }
        };

        for (uint64_t v : fresh) {
            if (v <= value_limit - v) emit_ov(v + v);
            if (static_cast<u128>(v) * static_cast<u128>(v) <= value_limit) emit_ov(v * v);
            for (uint64_t y : K_idx_vals) pair_with(v, y);
            for (uint64_t y : ov_K) pair_with(v, y);
        }

        if (ov_S1_sorted.size() > old_len) {
            std::sort(ov_S1_sorted.begin() + static_cast<std::ptrdiff_t>(old_len), ov_S1_sorted.end());
            std::inplace_merge(ov_S1_sorted.begin(),
                               ov_S1_sorted.begin() + static_cast<std::ptrdiff_t>(old_len),
                               ov_S1_sorted.end());
        }
    }

    // Permanent incremental add (used by seeder while growing initial K)
    void add_values_permanent(const std::vector<uint64_t>& new_vals) {
        clear_overlay();
        clear_d2();
        std::vector<uint64_t> fresh;
        fresh.reserve(new_vals.size());
        for (uint64_t v : new_vals) {
            if (v == 0ULL || v > value_limit) continue;
            if (K_set.insert(v)) {
                K_sorted.push_back(v);
                fresh.push_back(v);
            }
        }
        if (fresh.empty()) return;
        std::sort(K_sorted.begin(), K_sorted.end());
        K_small.clear();
        for (uint64_t v : K_sorted) {
            if (v <= 4096ULL || K_small.size() < 28) {
                K_small.push_back(v);
                if (K_small.size() >= 48) break;
            }
        }

        const std::size_t old_len = S1_sorted.size();
        auto emit_s1 = [&](uint64_t z) {
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z)) return;
            if (S1_set.insert(z)) S1_sorted.push_back(z);
        };
        for (uint64_t v : fresh) {
            if (v <= value_limit - v) emit_s1(v + v);
            if (static_cast<u128>(v) * static_cast<u128>(v) <= value_limit) emit_s1(v * v);
            for (uint64_t y : K_idx_vals) {
                if (v == y) continue;
                uint64_t lo = (v < y) ? v : y;
                uint64_t hi = (v < y) ? y : v;
                if (lo <= value_limit - hi) emit_s1(lo + hi);
                emit_s1(hi - lo);
                u128 p = static_cast<u128>(lo) * static_cast<u128>(hi);
                if (p <= value_limit) emit_s1(static_cast<uint64_t>(p));
                if (lo > 1ULL && lo <= (hi >> 1) &&
                    std::countr_zero(lo) <= std::countr_zero(hi) &&
                    (hi % lo) == 0ULL) {
                    emit_s1(hi / lo);
                }
            }
            if (K_idx_vals.size() < kMaxIndexedK + 32) K_idx_vals.push_back(v);
        }
        if (S1_sorted.size() > old_len) {
            std::sort(S1_sorted.begin() + static_cast<std::ptrdiff_t>(old_len), S1_sorted.end());
            std::inplace_merge(S1_sorted.begin(),
                               S1_sorted.begin() + static_cast<std::ptrdiff_t>(old_len),
                               S1_sorted.end());
        }
    }

    bool in_K(uint64_t v) const noexcept {
        return K_set.contains(v) || (has_overlay && ov_K_set.contains(v));
    }

    bool in_S1(uint64_t v) const noexcept {
        if (in_K(v)) return false;
        return S1_set.contains(v) || (has_overlay && ov_S1_set.contains(v));
    }

    template <typename Fn>
    void for_each_K(Fn&& fn) const {
        for (uint64_t w : K_sorted) fn(w);
        if (has_overlay) {
            for (uint64_t w : ov_K) fn(w);
        }
    }

    int nearest_in_K(uint64_t x, uint64_t out[6], int radius = 2, int max_out = 6) const noexcept {
        int cnt = 0;
        const int cap = std::min(6, std::max(0, max_out));
        auto scan_vec = [&](const std::vector<uint64_t>& vec) {
            if (vec.empty() || cnt >= cap) return;
            auto it = std::lower_bound(vec.begin(), vec.end(), x);
            int pos = static_cast<int>(it - vec.begin());
            int n = static_cast<int>(vec.size());
            for (int d = -radius; d < radius; ++d) {
                int idx = pos + d;
                if (idx >= 0 && idx < n && cnt < cap) {
                    uint64_t v = vec[static_cast<std::size_t>(idx)];
                    if (v != x) out[cnt++] = v;
                }
            }
        };
        scan_vec(K_sorted);
        if (has_overlay && !ov_K.empty()) scan_vec(ov_K);
        return cnt;
    }

    // Build lazy compact scale-filtered D2 table (~0.5-0.8 ms once per PoolIndex build).
    // Strictly guards all arithmetic with __uint128_t <= value_limit.
    void ensure_d2(const std::vector<uint64_t>& focus_targets = {}, std::size_t max_entries = 42000) {
        if (has_d2) return;
        has_d2 = true;
        D2_sorted.clear();
        if (K_sorted.empty() || S1_sorted.empty()) return;

        // 1. Select up to 36 scale-diverse K operands (small + log-spaced)
        std::vector<uint64_t> K_d2;
        K_d2.reserve(36);
        StampedU64Set k_seen;
        k_seen.init(64);
        auto add_kd2 = [&](uint64_t w) {
            if (w >= 1ULL && K_d2.size() < 36 && k_seen.insert(w)) K_d2.push_back(w);
        };
        for (std::size_t i = 0; i < std::min<std::size_t>(16, K_sorted.size()); ++i) add_kd2(K_sorted[i]);
        if (K_sorted.size() > 16) {
            std::size_t rem = 36 - K_d2.size();
            std::size_t step = std::max<std::size_t>(1, (K_sorted.size() - 16) / std::max<std::size_t>(1, rem));
            for (std::size_t i = 16; i < K_sorted.size() && K_d2.size() < 36; i += step) {
                add_kd2(K_sorted[i]);
            }
        }
        std::sort(K_d2.begin(), K_d2.end());

        // 2. Select up to 760 scale-filtered S1 operands (small + around sqrt/cbrt/T/k + log-strided)
        std::vector<uint64_t> S1_d2;
        S1_d2.reserve(760);
        StampedU64Set s_seen;
        s_seen.init(1024);
        auto add_sd2 = [&](uint64_t u) {
            if (u >= 1ULL && u <= value_limit && S1_d2.size() < 760 && s_seen.insert(u)) {
                S1_d2.push_back(u);
            }
        };
        const std::size_t ns1 = S1_sorted.size();
        for (std::size_t i = 0; i < std::min<std::size_t>(120, ns1); ++i) add_sd2(S1_sorted[i]);
        for (uint64_t ft : focus_targets) {
            uint64_t sq = isqrt_u64(ft);
            uint64_t cb = static_cast<uint64_t>(std::cbrt(static_cast<long double>(ft)));
            const uint64_t anchors[] = {sq, cb, ft >> 1};
            for (uint64_t anc : anchors) {
                if (anc < 2ULL) continue;
                auto it = std::lower_bound(S1_sorted.begin(), S1_sorted.end(), anc);
                int pos = static_cast<int>(it - S1_sorted.begin());
                int n = static_cast<int>(ns1);
                for (int d = -24; d <= 24; ++d) {
                    int idx = pos + d;
                    if (idx >= 0 && idx < n) add_sd2(S1_sorted[static_cast<std::size_t>(idx)]);
                }
            }
        }
        if (S1_d2.size() < 760 && ns1 > 0) {
            std::size_t rem = 760 - S1_d2.size();
            std::size_t step = std::max<std::size_t>(1, ns1 / std::max<std::size_t>(1, rem));
            for (std::size_t i = 0; i < ns1 && S1_d2.size() < 760; i += step) {
                add_sd2(S1_sorted[i]);
            }
        }

        // 3. Emit deduplicated D2 entries (strictly <= value_limit via __uint128_t)
        const std::size_t cap = std::min<std::size_t>(max_entries, S1_d2.size() * K_d2.size() * 3 + 64);
        D2_map.init(cap + 64);
        D2_sorted.reserve(cap);

        auto emit_d2 = [&](uint64_t z, uint64_t parent_u) {
            if (D2_sorted.size() >= cap) return;
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z) || S1_set.contains(z)) return;
            if (D2_map.contains(z)) return;
            D2_map.insert_or_assign(z, parent_u);
            D2_sorted.push_back(D2Entry{z, parent_u});
        };

        for (uint64_t u : S1_d2) {
            if (D2_sorted.size() >= cap) break;
            if (u <= value_limit - u) emit_d2(u + u, u);
            if (static_cast<u128>(u) * static_cast<u128>(u) <= value_limit) emit_d2(u * u, u);
            const int tz_u = std::countr_zero(u);
            bool add_ok = true;
            bool mul_ok = true;
            for (uint64_t w : K_d2) {
                if (D2_sorted.size() >= cap) break;
                if (add_ok) {
                    if (u <= value_limit - w) emit_d2(u + w, u);
                    else add_ok = false;
                }
                if (u > w) emit_d2(u - w, u);
                else if (w > u) emit_d2(w - u, u);
                if (mul_ok) {
                    u128 p = static_cast<u128>(u) * static_cast<u128>(w);
                    if (p <= value_limit) emit_d2(static_cast<uint64_t>(p), u);
                    else mul_ok = false;
                }
                if (w >= 2ULL && w <= (u >> 1) && std::countr_zero(w) <= tz_u && (u % w) == 0ULL) {
                    emit_d2(u / w, u);
                }
            }
        }

        std::sort(D2_sorted.begin(), D2_sorted.end(), [](const D2Entry& a, const D2Entry& b) {
            return a.val < b.val;
        });
    }

    // Build compact open-addressed D2_local witness hash table (~0.10-0.15 ms, <= 16,384 entries).
    // Uses top 40..64 small & high-fanout K nodes; skipped automatically if K hash is unchanged!
    void ensure_d2_local(
        const std::vector<uint64_t>* priority_K = nullptr,
        std::size_t max_entries = 16384) {
        if (has_d2_local && d2_local_hash == K_base_hash) return;
        has_d2_local = true;
        d2_local_hash = K_base_hash;
        if (K_sorted.empty() || max_entries == 0) {
            D2_local_map.clear();
            return;
        }

        // 1. Select up to 52 top small + high-fanout K nodes
        constexpr std::size_t kMaxTopK = 52;
        std::vector<uint64_t> K_top;
        K_top.reserve(kMaxTopK);
        StampedU64Set k_seen;
        k_seen.init(128);
        auto add_kt = [&](uint64_t w) {
            if (w >= 1ULL && w <= value_limit && K_top.size() < kMaxTopK && k_seen.insert(w)) {
                K_top.push_back(w);
            }
        };
        const std::size_t n_sm = std::min<std::size_t>(24, K_sorted.size());
        for (std::size_t i = 0; i < n_sm; ++i) add_kt(K_sorted[i]);
        if (priority_K != nullptr) {
            for (uint64_t pv : *priority_K) {
                if (K_top.size() >= 44) break;
                if (K_set.contains(pv)) add_kt(pv);
            }
        }
        if (K_top.size() < kMaxTopK && K_sorted.size() > n_sm) {
            const std::size_t rem = kMaxTopK - K_top.size();
            const std::size_t step = std::max<std::size_t>(1, (K_sorted.size() - n_sm) / rem);
            for (std::size_t i = n_sm; i < K_sorted.size() && K_top.size() < kMaxTopK; i += step) {
                add_kt(K_sorted[i]);
            }
        }
        std::sort(K_top.begin(), K_top.end());

        // 2. Build compact S1_local from K_top x K_top (every u is guaranteed 1-op from K_base!)
        constexpr std::size_t kMaxS1Local = 340;
        std::vector<uint64_t> s1_cand;
        s1_cand.reserve(2048);
        StampedU64Set s1_seen;
        s1_seen.init(2500);
        auto add_s1l = [&](uint64_t z) {
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z)) return;
            if (s1_seen.insert(z)) s1_cand.push_back(z);
        };
        if (has_starts && !K_set.contains(1ULL)) add_s1l(1ULL);
        const std::size_t nt = K_top.size();
        for (std::size_t i = 0; i < nt; ++i) {
            const uint64_t x = K_top[i];
            if (x <= value_limit - x) add_s1l(x + x);
            if (static_cast<u128>(x) * static_cast<u128>(x) <= value_limit) add_s1l(x * x);
            for (std::size_t j = i + 1; j < nt; ++j) {
                const uint64_t y = K_top[j];
                if (x <= value_limit - y) add_s1l(x + y);
                add_s1l(y - x);
                const u128 p = static_cast<u128>(x) * static_cast<u128>(y);
                if (p <= value_limit) add_s1l(static_cast<uint64_t>(p));
                if (x >= 2ULL && x <= (y >> 1) &&
                    std::countr_zero(x) <= std::countr_zero(y) && (y % x) == 0ULL) {
                    add_s1l(y / x);
                }
            }
        }

        // Keep smallest 180 + log-strided 160 values from s1_cand
        std::sort(s1_cand.begin(), s1_cand.end());
        std::vector<uint64_t> S1_local;
        S1_local.reserve(kMaxS1Local);
        const std::size_t take_sm = std::min<std::size_t>(180, s1_cand.size());
        for (std::size_t i = 0; i < take_sm; ++i) S1_local.push_back(s1_cand[i]);
        if (s1_cand.size() > take_sm) {
            const std::size_t rem = kMaxS1Local - S1_local.size();
            const std::size_t step = std::max<std::size_t>(1, (s1_cand.size() - take_sm) / rem);
            for (std::size_t i = take_sm; i < s1_cand.size() && S1_local.size() < kMaxS1Local; i += step) {
                S1_local.push_back(s1_cand[i]);
            }
        }

        // 3. Populate open-addressed D2_local_map (<= max_entries, zero sort overhead!)
        const std::size_t cap = std::min<std::size_t>(max_entries, 16384);
        D2_local_map.init(cap + 64);

        auto emit_d2l = [&](uint64_t z, uint64_t parent_u) {
            if (D2_local_map.count >= cap) return;
            if (z == 0ULL || z > value_limit) return;
            if (K_set.contains(z) || S1_set.contains(z)) return;
            D2_local_map.insert_if_absent(z, parent_u);
        };

        const std::size_t n_kw = std::min<std::size_t>(44, K_top.size());
        for (uint64_t u : S1_local) {
            if (D2_local_map.count >= cap) break;
            if (u <= value_limit - u) emit_d2l(u + u, u);
            if (static_cast<u128>(u) * static_cast<u128>(u) <= value_limit) emit_d2l(u * u, u);
            const int tz_u = std::countr_zero(u);
            bool add_ok = true;
            bool mul_ok = true;
            for (std::size_t j = 0; j < n_kw; ++j) {
                if (D2_local_map.count >= cap) break;
                const uint64_t w = K_top[j];
                if (add_ok) {
                    if (u <= value_limit - w) emit_d2l(u + w, u);
                    else add_ok = false;
                }
                if (u > w) emit_d2l(u - w, u);
                else if (w > u) emit_d2l(w - u, u);
                if (mul_ok) {
                    const u128 p = static_cast<u128>(u) * static_cast<u128>(w);
                    if (p <= value_limit) emit_d2l(static_cast<uint64_t>(p), u);
                    else mul_ok = false;
                }
                if (w >= 2ULL && w <= (u >> 1) && std::countr_zero(w) <= tz_u && (u % w) == 0ULL) {
                    emit_d2l(u / w, u);
                } else if (u >= 2ULL && u <= (w >> 1) && tz_u <= std::countr_zero(w) && (w % u) == 0ULL) {
                    emit_d2l(w / u, u);
                }
            }
        }
    }

    bool in_D2(uint64_t v, uint64_t& out_parent_u) const noexcept {
        if (!has_d2 || in_K(v) || in_S1(v)) return false;
        return D2_map.find(v, out_parent_u);
    }

    bool in_D2_local(uint64_t v, uint64_t& out_parent_u) const noexcept {
        if (in_K(v) || in_S1(v)) return false;
        if (has_d2_local && D2_local_map.find(v, out_parent_u)) return true;
        if (has_d2 && D2_map.find(v, out_parent_u)) return true;
        return false;
    }

    int nearest_in_D2(uint64_t x, D2Entry out[6], int radius = 2) const noexcept {
        if (!has_d2 || D2_sorted.empty()) return 0;
        auto it = std::lower_bound(D2_sorted.begin(), D2_sorted.end(), x,
                                   [](const D2Entry& e, uint64_t v) { return e.val < v; });
        int pos = static_cast<int>(it - D2_sorted.begin());
        int n = static_cast<int>(D2_sorted.size());
        int cnt = 0;
        for (int d = -radius; d < radius; ++d) {
            int idx = pos + d;
            if (idx >= 0 && idx < n && cnt < 6) {
                const auto& e = D2_sorted[static_cast<std::size_t>(idx)];
                if (e.val != x && !in_K(e.val) && !in_S1(e.val)) out[cnt++] = e;
            }
        }
        return cnt;
    }

    int nearest_in_S1(uint64_t x, uint64_t out[6], int radius = 2) const noexcept {
        int cnt = 0;
        auto scan_vec = [&](const std::vector<uint64_t>& vec) {
            if (vec.empty()) return;
            auto it = std::lower_bound(vec.begin(), vec.end(), x);
            int pos = static_cast<int>(it - vec.begin());
            int n = static_cast<int>(vec.size());
            for (int d = -radius; d < radius; ++d) {
                int idx = pos + d;
                if (idx >= 0 && idx < n && cnt < 6) {
                    uint64_t v = vec[static_cast<std::size_t>(idx)];
                    if (v != x && !in_K(v)) out[cnt++] = v;
                }
            }
        };
        scan_vec(S1_sorted);
        if (has_overlay && !ov_S1_sorted.empty()) scan_vec(ov_S1_sorted);
        return cnt;
    }
};

// ============================================================================
// Derivation Candidate & Fast Split-Range Cost-2 / Cost-3A Helpers
// ============================================================================

struct DerivationCandidate {
    std::vector<uint64_t> added;  // distinct values NOT in K that derive target(s)
    int tabu_hits = 0;
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

struct RebuildOptions {
    int max_cost = 8;
    bool strict_tabu = false;
    bool enable_layer3b = true;
    bool full_layer3b = false;  // true only for dedicated cost-3 search
    bool enable_layer4 = true;
    bool enable_d2_mitm = true;
    bool enable_d2_local = true;
    bool enable_mitm3 = true;
    bool enable_beam = true;
    int beam_width = 14;
    int max_returned = 8;
};

// Fast split-range Cost-2 check (~2 us): G = u op w (u in S1, w in K) or self-op.
inline bool check_cost2_fast(
    const PoolIndex& pi,
    uint64_t G,
    const StampedU64Map* tabu,
    bool strict_tabu,
    uint64_t& out_u) noexcept {
    const uint64_t L = pi.value_limit;
    auto ok_u = [&](uint64_t u) -> bool {
        if (u == 0ULL || u > L || u == G) return false;
        if (strict_tabu && tabu != nullptr && tabu->contains(u)) return false;
        return pi.in_S1(u);
    };

    // Self-ops
    if ((G & 1ULL) == 0ULL && ok_u(G >> 1)) { out_u = G >> 1; return true; }
    if (G >= 4ULL) {
        uint64_t sq = isqrt_u64(G);
        if (sq * sq == G && ok_u(sq)) { out_u = sq; return true; }
    }

    const uint64_t max_mul_w = (G > 0ULL) ? (L / G) : 0ULL;
    const uint64_t max_add_w = (L >= G) ? (L - G) : 0ULL;

    auto scan_sorted_K = [&](const std::vector<uint64_t>& vec) -> bool {
        if (vec.empty()) return false;
        auto it_G = std::lower_bound(vec.begin(), vec.end(), G);
        const std::size_t split = static_cast<std::size_t>(it_G - vec.begin());
        const std::size_t n = vec.size();

        // Pass 1: fast add/sub/ceiling-safe-div over w < G
        for (std::size_t i = 0; i < split; ++i) {
            const uint64_t w = vec[i];
            if (ok_u(G - w)) { out_u = G - w; return true; }
            if (w <= max_add_w && ok_u(G + w)) { out_u = G + w; return true; }
            if (w >= 2ULL && w <= max_mul_w && ok_u(G * w)) { out_u = G * w; return true; }
        }
        // Pass 2: fast add/sub/ceiling-safe-div over w > G
        for (std::size_t i = split; i < n; ++i) {
            const uint64_t w = vec[i];
            if (w == G) continue;
            if (ok_u(w - G)) { out_u = w - G; return true; }
            if (w <= max_add_w && ok_u(G + w)) { out_u = G + w; return true; }
            if (w <= max_mul_w && ok_u(G * w)) { out_u = G * w; return true; }
        }
        // Pass 3: exact divisions (G / w for w <= G/2, and w / G for w >= 2*G)
        const uint64_t half_G = G >> 1;
        const int tz_G = std::countr_zero(G);
        for (std::size_t i = 0; i < split; ++i) {
            const uint64_t w = vec[i];
            if (w > half_G) break;
            if (w >= 2ULL && std::countr_zero(w) <= tz_G && (G % w) == 0ULL) {
                uint64_t q = G / w;
                if (ok_u(q)) { out_u = q; return true; }
            }
        }
        if (G <= (L >> 1)) {
            auto it_2G = std::lower_bound(vec.begin() + static_cast<std::ptrdiff_t>(split), vec.end(), G << 1);
            for (auto it = it_2G; it != vec.end(); ++it) {
                const uint64_t w = *it;
                if (tz_G <= std::countr_zero(w) && (w % G) == 0ULL) {
                    uint64_t q = w / G;
                    if (ok_u(q)) { out_u = q; return true; }
                }
            }
        }
        return false;
    };

    if (scan_sorted_K(pi.K_sorted)) return true;
    if (pi.has_overlay && scan_sorted_K(pi.ov_K)) return true;
    return false;
}

// Ultra-fast (~3 us) Cost-3 check for q:
//   - q = k1 * s1 +- k2  (3 ops: s1, k1*s1, q)  [entropy ~30.6 bits!]
//   - q = k1 * d2        (3 ops: u, d2, q)      [exact division by k1]
inline bool check_cost3_fast(
    const PoolIndex& pi,
    uint64_t q,
    const StampedU64Map* tabu,
    bool strict_tabu,
    std::array<uint64_t, 3>& out_vals,
    int& out_n) noexcept {
    const uint64_t L = pi.value_limit;
    if (q < 2ULL || q > L) return false;
    auto is_tabu = [&](uint64_t v) -> bool {
        return strict_tabu && tabu != nullptr && tabu->contains(v);
    };
    const int tz_q = std::countr_zero(q);
    for (uint64_t k : pi.K_sorted) {
        if (k < 2ULL) continue;
        if (k >= q) break;
        const uint64_t s0 = q / k;
        const uint64_t p0 = s0 * k;
        const uint64_t r0 = q - p0;
        if (r0 == 0ULL) {
            if (tz_q >= std::countr_zero(k)) {
                uint64_t u = 0;
                if (check_cost2_fast(pi, s0, tabu, strict_tabu, u)) {
                    out_vals = {u, s0, q};
                    out_n = 3;
                    return true;
                }
            }
            continue;
        }
        if (s0 >= 2ULL && pi.in_K(r0) && pi.in_S1(s0) && !is_tabu(s0) && !is_tabu(p0)) {
            out_vals = {s0, p0, q};
            out_n = 3;
            return true;
        }
        const uint64_t r1 = k - r0;
        const uint64_t s1 = s0 + 1ULL;
        if (pi.in_K(r1) && pi.in_S1(s1) && !is_tabu(s1)) {
            u128 p1_128 = static_cast<u128>(s1) * static_cast<u128>(k);
            if (p1_128 <= L) {
                uint64_t p1 = static_cast<uint64_t>(p1_128);
                if (!is_tabu(p1)) {
                    out_vals = {s1, p1, q};
                    out_n = 3;
                    return true;
                }
            }
        }
    }
    return false;
}

// Ultra-fast (~4 us) Cost-4 check for q:
//   - q = k1 * s1 +- s2  (4 ops: s1, k1*s1, s2, q)  [entropy ~36.5 bits!]
inline bool check_cost4_ks1s1(
    const PoolIndex& pi,
    uint64_t q,
    const StampedU64Map* tabu,
    bool strict_tabu,
    std::array<uint64_t, 4>& out_vals) noexcept {
    const uint64_t L = pi.value_limit;
    if (q < 4ULL || q > L) return false;
    auto is_tabu = [&](uint64_t v) -> bool {
        return strict_tabu && tabu != nullptr && tabu->contains(v);
    };
    for (uint64_t k : pi.K_sorted) {
        if (k < 4ULL) continue;
        if (k >= q) break;
        const uint64_t s0 = q / k;
        const uint64_t p0 = s0 * k;
        const uint64_t r0 = q - p0;
        if (r0 > 0ULL && s0 >= 2ULL && pi.in_S1(r0) && pi.in_S1(s0) &&
            !is_tabu(r0) && !is_tabu(s0) && !is_tabu(p0)) {
            out_vals = {s0, p0, r0, q};
            return true;
        }
        if (r0 > 0ULL) {
            const uint64_t r1 = k - r0;
            const uint64_t s1 = s0 + 1ULL;
            if (pi.in_S1(r1) && pi.in_S1(s1) && !is_tabu(r1) && !is_tabu(s1)) {
                u128 p1_128 = static_cast<u128>(s1) * static_cast<u128>(k);
                if (p1_128 <= L) {
                    uint64_t p1 = static_cast<uint64_t>(p1_128);
                    if (!is_tabu(p1)) {
                        out_vals = {s1, p1, r1, q};
                        return true;
                    }
                }
            }
        }
    }
    return false;
}

// Blazing-fast (~15 us) two-pointer check for 30-46 bit quotients q:
//   - q = s1_a * s1_b         (3 ops: s1_a, s1_b, q)
//   - q = s1_a * s1_b +- k    (4 ops: s1_a, s1_b, p, q)     [entropy ~36 bits!]
//   - q = s1_a * s1_b +- s1_c (5 ops: s1_a, s1_b, p, r, q)  [entropy ~42 bits!]
// Unlocks 6/7/8-op 60-bit forms T = (s1_a * s1_b +- r2) * M +- r0!
inline bool check_s1_prod_pm_ks1(
    const PoolIndex& pi,
    uint64_t q,
    int max_q_cost,
    const StampedU64Map* tabu,
    bool strict_tabu,
    std::array<uint64_t, 5>& out_vals,
    int& out_n) noexcept {
    const uint64_t L = pi.value_limit;
    if (q < 8ULL || q > L || max_q_cost < 3 || pi.S1_sorted.size() < 2) return false;
    auto is_tabu = [&](uint64_t v) -> bool {
        return strict_tabu && tabu != nullptr && tabu->contains(v);
    };
    const auto& S1v = pi.S1_sorted;
    const uint64_t sqQ = isqrt_u64(q);
    auto it_hi = std::upper_bound(S1v.begin(), S1v.end(), q);
    if (it_hi == S1v.begin()) return false;
    std::size_t j = static_cast<std::size_t>((it_hi - S1v.begin()) - 1);
    std::size_t i = 0;

    int best_n = max_q_cost + 1;
    std::array<uint64_t, 5> best_v{};
    int steps = 0;

    auto eval_pair = [&](uint64_t a, uint64_t b) {
        if (a < 2ULL || b < 2ULL || pi.in_K(a) || pi.in_K(b)) return;
        if (is_tabu(a) || is_tabu(b)) return;
        u128 p128 = static_cast<u128>(a) * static_cast<u128>(b);
        if (p128 > L) return;
        uint64_t p = static_cast<uint64_t>(p128);
        if (p == q) {
            if (3 < best_n) { best_n = 3; best_v = {a, b, q, 0, 0}; }
            return;
        }
        uint64_t r = (q > p) ? (q - p) : (p - q);
        if (best_n > 4 && pi.in_K(r) && !is_tabu(p)) {
            best_n = 4;
            best_v = {a, b, p, q, 0};
            return;
        }
        if (best_n > 5 && pi.in_S1(r) && !is_tabu(p) && !is_tabu(r)) {
            best_n = 5;
            best_v = {a, b, p, r, q};
        }
    };

    while (i <= j && S1v[i] <= sqQ + 1ULL && ++steps <= 6000) {
        const uint64_t a = S1v[i];
        const uint64_t b = S1v[j];
        u128 p128 = static_cast<u128>(a) * static_cast<u128>(b);
        if (p128 == static_cast<u128>(q)) {
            eval_pair(a, b);
            if (best_n <= 3) break;
            ++i;
            if (j > 0) --j;
        } else if (p128 < static_cast<u128>(q)) {
            eval_pair(a, b);
            if (j + 1 < S1v.size()) eval_pair(a, S1v[j + 1]);
            if (best_n <= 4) break;
            ++i;
        } else {
            if (p128 <= L) eval_pair(a, b);
            if (j == 0) break;
            --j;
        }
    }
    if (best_n <= max_q_cost) {
        out_vals = best_v;
        out_n = best_n;
        return true;
    }
    return false;
}

// Fast budgeted split-range Cost-3A check (~0.08 ms): G = x op y with x, y in S1.
inline bool check_cost3a_fast(
    const PoolIndex& pi,
    uint64_t G,
    const StampedU64Map* tabu,
    bool strict_tabu,
    uint64_t& out_x,
    uint64_t& out_y,
    int max_probes = 2400) noexcept {
    const uint64_t L = pi.value_limit;
    const uint64_t max_s1 = std::max(
        pi.S1_sorted.empty() ? 0ULL : pi.S1_sorted.back(),
        (pi.has_overlay && !pi.ov_S1_sorted.empty()) ? pi.ov_S1_sorted.back() : 0ULL);
    if (max_s1 == 0ULL) return false;

    auto is_tabu = [&](uint64_t v) -> bool {
        return strict_tabu && tabu != nullptr && tabu->contains(v);
    };

    auto scan_s1_vec = [&](const std::vector<uint64_t>& vec) -> bool {
        if (vec.empty()) return false;

        // 1. Ceiling-safe division: y / x = G => y = G * x <= min(L, max_s1)!
        const uint64_t max_div = (G > 0ULL) ? (std::min(L, max_s1) / G) : 0ULL;
        if (max_div >= 2ULL) {
            int p = 0;
            for (uint64_t x : vec) {
                if (x > max_div || ++p > max_probes) break;
                if (x < 2ULL || pi.in_K(x) || is_tabu(x)) continue;
                uint64_t y = G * x;
                if (y != x && !is_tabu(y) && pi.in_S1(y)) {
                    out_x = x; out_y = y; return true;
                }
            }
        }

        // 2. Addition: x + y = G (only x in [G - max_s1, G/2]!)
        const uint64_t half_G = G >> 1;
        const uint64_t min_x_add = (G > max_s1) ? (G - max_s1) : 1ULL;
        if (min_x_add <= half_G) {
            auto it_lo = std::lower_bound(vec.begin(), vec.end(), min_x_add);
            auto it_hi = std::upper_bound(it_lo, vec.end(), half_G);
            const std::ptrdiff_t span = it_hi - it_lo;
            const std::ptrdiff_t step = (span > max_probes) ? (span / max_probes) : 1;
            // Scan dense small-x and near-half-G ends plus uniform stride
            for (auto it = it_lo; it < it_hi; it += step) {
                uint64_t x = *it;
                if (pi.in_K(x) || is_tabu(x)) continue;
                uint64_t y = G - x;
                if (y > 0ULL && !is_tabu(y) && pi.in_S1(y)) {
                    out_x = x; out_y = y; return true;
                }
            }
            if (step > 1) {
                auto tail = (span > 400) ? (it_hi - 400) : it_lo;
                for (auto it = tail; it < it_hi; ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || is_tabu(x)) continue;
                    uint64_t y = G - x;
                    if (y > 0ULL && !is_tabu(y) && pi.in_S1(y)) {
                        out_x = x; out_y = y; return true;
                    }
                }
            }
        }

        // 3. Subtraction: x - y = G (only x > G!)
        if (vec.back() > G) {
            auto it_lo = std::upper_bound(vec.begin(), vec.end(), G);
            const std::ptrdiff_t span = vec.end() - it_lo;
            if (span <= max_probes) {
                for (auto it = it_lo; it != vec.end(); ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || is_tabu(x)) continue;
                    uint64_t y = x - G;
                    if (!is_tabu(y) && pi.in_S1(y)) {
                        out_x = x; out_y = y; return true;
                    }
                }
            } else {
                // First 1200 smallest x > G (smallest y) + strided rest
                auto it_mid = it_lo + std::min<std::ptrdiff_t>(1200, span);
                for (auto it = it_lo; it < it_mid; ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || is_tabu(x)) continue;
                    uint64_t y = x - G;
                    if (!is_tabu(y) && pi.in_S1(y)) {
                        out_x = x; out_y = y; return true;
                    }
                }
                std::ptrdiff_t step = std::max<std::ptrdiff_t>(2, (vec.end() - it_mid) / std::max(1, max_probes - 1200));
                for (auto it = it_mid; it < vec.end(); it += step) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || is_tabu(x)) continue;
                    uint64_t y = x - G;
                    if (!is_tabu(y) && pi.in_S1(y)) {
                        out_x = x; out_y = y; return true;
                    }
                }
            }
        }

        // 4. Multiplication: x * y = G (only x in [ceil(G/max_s1), isqrt(G)]!)
        const uint64_t sqG = isqrt_u64(G);
        const uint64_t min_x_mul = std::max<uint64_t>(2ULL, (G + max_s1 - 1ULL) / max_s1);
        if (min_x_mul <= sqG) {
            const int tz_G = std::countr_zero(G);
            auto it_lo = std::lower_bound(vec.begin(), vec.end(), min_x_mul);
            auto it_hi = std::upper_bound(it_lo, vec.end(), sqG);
            const std::ptrdiff_t span = it_hi - it_lo;
            const std::ptrdiff_t step = (span > max_probes) ? (span / max_probes) : 1;
            for (auto it = it_lo; it < it_hi; it += step) {
                uint64_t x = *it;
                if (pi.in_K(x) || is_tabu(x)) continue;
                if (std::countr_zero(x) <= tz_G && (G % x) == 0ULL) {
                    uint64_t y = G / x;
                    if (!is_tabu(y) && pi.in_S1(y)) {
                        out_x = x; out_y = y; return true;
                    }
                }
            }
        }
        return false;
    };

    if (scan_s1_vec(pi.S1_sorted)) return true;
    if (pi.has_overlay && scan_s1_vec(pi.ov_S1_sorted)) return true;
    return false;
}

inline double heuristic_goal_cost(const PoolIndex& pi, uint64_t g) noexcept {
    if (g == 0ULL) return 0.0;
    if (pi.in_K(g)) return 0.0;
    if (pi.in_S1(g)) return 1.0;

    uint64_t best_diff = g;
    uint64_t nbrs[6];
    int nk = pi.nearest_in_K(g, nbrs, 1);
    for (int i = 0; i < nk; ++i) {
        uint64_t d = (g > nbrs[i]) ? (g - nbrs[i]) : (nbrs[i] - g);
        if (d < best_diff) best_diff = d;
    }
    double est_k = 1.0 + 0.13 * std::log2(1.0 + static_cast<double>(best_diff));

    uint64_t best_s1_diff = g;
    int ns = pi.nearest_in_S1(g, nbrs, 1);
    for (int i = 0; i < ns; ++i) {
        uint64_t d = (g > nbrs[i]) ? (g - nbrs[i]) : (nbrs[i] - g);
        if (d < best_s1_diff) best_s1_diff = d;
    }
    double est_s1 = 2.0 + 0.13 * std::log2(1.0 + static_cast<double>(best_s1_diff));

    double est = std::min(est_k, est_s1);
    for (std::size_t i = 0; i < std::min<std::size_t>(12, pi.K_small.size()); ++i) {
        uint64_t d = pi.K_small[i];
        if (d >= 3ULL && d < g && (g % d) == 0ULL) {
            est -= 0.35;
            break;
        }
    }
    return std::max(1.5, est);
}

// ============================================================================
// Core Single-Target Rebuilder (Fast Split MITM + Residue-Seeded Beam)
// ============================================================================

inline std::vector<DerivationCandidate> rebuild_single_target(
    const PoolIndex& pi,
    uint64_t T,
    const RebuildOptions& opts,
    const StampedU64Map* tabu,
    FastRng& rng) {
    std::vector<DerivationCandidate> cands;
    if (T == 0ULL || T > pi.value_limit) return cands;

    if (pi.in_K(T)) {
        cands.push_back(DerivationCandidate{{}, 0});
        return cands;
    }
    if (pi.in_S1(T)) {
        cands.push_back(DerivationCandidate{{T}, 0});
        return cands;
    }
    if (opts.max_cost < 2) return cands;

    const uint64_t L = pi.value_limit;
    auto is_tabu_val = [&](uint64_t v) -> bool {
        return tabu != nullptr && tabu->contains(v);
    };

    int best_non_tabu_cost = opts.max_cost + 1;
    std::unordered_set<uint64_t> seen_hashes;
    seen_hashes.reserve(96);

    auto add_cand = [&](std::initializer_list<uint64_t> vals) {
        std::vector<uint64_t> added;
        added.reserve(vals.size());
        int th = 0;
        for (uint64_t v : vals) {
            if (v == 0ULL || v > L) return;
            if (pi.in_K(v)) continue;
            bool dup = false;
            for (uint64_t e : added) if (e == v) { dup = true; break; }
            if (!dup) {
                added.push_back(v);
                if (v != T && is_tabu_val(v)) ++th;
            }
        }
        int c = static_cast<int>(added.size());
        if (c == 0 || c > opts.max_cost) return;
        if (opts.strict_tabu && th > 0) return;
        if (c > best_non_tabu_cost) return;

        uint64_t zh = compute_zobrist(added);
        if (!seen_hashes.insert(zh).second) return;
        if (th == 0 && c < best_non_tabu_cost) best_non_tabu_cost = c;
        cands.push_back(DerivationCandidate{std::move(added), th});
    };

    auto finalize_return = [&]() -> std::vector<DerivationCandidate> {
        if (cands.empty()) return cands;
        std::sort(cands.begin(), cands.end(), [](const DerivationCandidate& a, const DerivationCandidate& b) {
            if (a.cost() != b.cost()) return a.cost() < b.cost();
            return a.tabu_hits < b.tabu_hits;
        });
        int min_c = cands[0].cost();
        int min_th = cands[0].tabu_hits;
        std::size_t best_end = 0;
        for (std::size_t i = 0; i < cands.size(); ++i) {
            if (cands[i].cost() == min_c && cands[i].tabu_hits == min_th) best_end = i + 1;
            else break;
        }
        for (std::size_t i = best_end; i > 1; --i) {
            std::size_t j = static_cast<std::size_t>(rng.next_int(static_cast<int>(i)));
            std::swap(cands[i - 1], cands[j]);
        }
        if (static_cast<int>(cands.size()) > opts.max_returned) {
            cands.resize(static_cast<std::size_t>(opts.max_returned));
        }
        return cands;
    };

    // ------------------------------------------------------------------------
    // Layer 2: 100% Complete Cost-2 Search (u in S1, T = u op w or self-op)
    // ------------------------------------------------------------------------
    {
        auto try_u2 = [&](uint64_t u) {
            if (u == 0ULL || u > L || u == T) return;
            if (opts.strict_tabu && is_tabu_val(u)) return;
            if (pi.in_S1(u)) add_cand({u, T});
        };
        if ((T & 1ULL) == 0ULL) try_u2(T >> 1);
        if (T >= 4ULL) {
            uint64_t sq = isqrt_u64(T);
            if (sq * sq == T) try_u2(sq);
        }
        const uint64_t max_mul_w = L / T;
        const uint64_t max_add_w = L - T;
        const int tz_T = std::countr_zero(T);
        pi.for_each_K([&](uint64_t w) {
            if (cands.size() >= 32) return;
            if (T > w) try_u2(T - w);
            if (w <= max_add_w) try_u2(T + w);
            if (w > T) try_u2(w - T);
            if (w >= 2ULL && w <= (T >> 1) && std::countr_zero(w) <= tz_T && (T % w) == 0ULL) {
                try_u2(T / w);
            }
            if (w >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(w) && (w % T) == 0ULL) {
                try_u2(w / T);
            }
            if (w >= 2ULL && w <= max_mul_w) {
                try_u2(T * w);
            }
        });
    }
    // Move 12: Direct O(1) D2_local 2-op check (catches pairs outside truncated S1_set!)
    if (best_non_tabu_cost > 2 && opts.enable_d2_local && pi.has_d2_local) {
        uint64_t u2 = 0ULL;
        if (pi.in_D2_local(T, u2) && !(opts.strict_tabu && is_tabu_val(u2))) {
            add_cand({u2, T});
        }
    }
    if (best_non_tabu_cost <= 2) return finalize_return();
    if (opts.max_cost < 3) return finalize_return();

    // Move 12: Ultra-fast O(|K|) D2_local 3-op witness check (T = k +- d2, k * d2, d2 / k, k / d2)
    if (opts.enable_d2_local && pi.has_d2_local) {
        auto try_d2_3 = [&](uint64_t d2v) {
            if (d2v == 0ULL || d2v > L || d2v == T) return;
            if (opts.strict_tabu && is_tabu_val(d2v)) return;
            uint64_t u2 = 0ULL;
            if (pi.in_D2_local(d2v, u2) && !(opts.strict_tabu && is_tabu_val(u2))) {
                add_cand({u2, d2v, T});
            }
        };
        if ((T & 1ULL) == 0ULL) try_d2_3(T >> 1);
        if (T >= 4ULL) {
            const uint64_t sq = isqrt_u64(T);
            if (sq * sq == T) try_d2_3(sq);
        }
        const uint64_t max_mul_k = L / T;
        const uint64_t max_add_k = L - T;
        const int tz_T = std::countr_zero(T);
        int k_scanned = 0;
        pi.for_each_K([&](uint64_t w) {
            if (best_non_tabu_cost <= 3 || k_scanned >= 180) return;
            ++k_scanned;
            if (T > w) try_d2_3(T - w);
            if (w <= max_add_k) try_d2_3(T + w);
            if (w > T) try_d2_3(w - T);
            if (w >= 2ULL && w <= (T >> 1) && std::countr_zero(w) <= tz_T && (T % w) == 0ULL) {
                try_d2_3(T / w);
            }
            if (w >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(w) && (w % T) == 0ULL) {
                try_d2_3(w / T);
            }
            if (w >= 2ULL && w <= max_mul_k) {
                try_d2_3(T * w);
            }
        });
    }

    // ------------------------------------------------------------------------
    // Layer 3A: Fast Split-Range Symmetric MITM (T = x op y, x,y in S1)
    // ------------------------------------------------------------------------
    {
        auto scan_3a = [&](const std::vector<uint64_t>& vec) {
            if (vec.empty()) return;
            const uint64_t max_s1 = std::max(
                pi.S1_sorted.empty() ? 0ULL : pi.S1_sorted.back(),
                (pi.has_overlay && !pi.ov_S1_sorted.empty()) ? pi.ov_S1_sorted.back() : 0ULL);
            if (max_s1 == 0ULL) return;
            // Ceiling-safe division y / x = T => y = T * x <= min(L, max_s1)
            const uint64_t max_div = std::min(L, max_s1) / T;
            if (max_div >= 2ULL) {
                for (uint64_t x : vec) {
                    if (x > max_div || cands.size() >= 24) break;
                    if (x < 2ULL || pi.in_K(x) || (opts.strict_tabu && is_tabu_val(x))) continue;
                    uint64_t y = T * x;
                    if (y != x && !(opts.strict_tabu && is_tabu_val(y)) && pi.in_S1(y)) {
                        add_cand({x, y, T});
                    }
                }
            }
            // Add: x + y = T
            const uint64_t half_T = T >> 1;
            const uint64_t min_x = (T > max_s1) ? (T - max_s1) : 1ULL;
            if (min_x <= half_T) {
                auto it = std::lower_bound(vec.begin(), vec.end(), min_x);
                for (; it != vec.end() && *it <= half_T && cands.size() < 28; ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || (opts.strict_tabu && is_tabu_val(x))) continue;
                    uint64_t y = T - x;
                    if (y > 0ULL && !(opts.strict_tabu && is_tabu_val(y)) && pi.in_S1(y)) {
                        add_cand({x, y, T});
                    }
                }
            }
            // Sub: x - y = T
            if (vec.back() > T) {
                auto it = std::upper_bound(vec.begin(), vec.end(), T);
                for (; it != vec.end() && cands.size() < 32; ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || (opts.strict_tabu && is_tabu_val(x))) continue;
                    uint64_t y = x - T;
                    if (!(opts.strict_tabu && is_tabu_val(y)) && pi.in_S1(y)) {
                        add_cand({x, y, T});
                    }
                }
            }
            // Mul: x * y = T (tight lower bound ceil(T / max_s1)!)
            const uint64_t sqT = isqrt_u64(T);
            const uint64_t min_x_mul = std::max<uint64_t>(2ULL, (T + max_s1 - 1ULL) / max_s1);
            if (min_x_mul <= sqT) {
                const int tz_T = std::countr_zero(T);
                auto it = std::lower_bound(vec.begin(), vec.end(), min_x_mul);
                for (; it != vec.end() && *it <= sqT && cands.size() < 36; ++it) {
                    uint64_t x = *it;
                    if (pi.in_K(x) || (opts.strict_tabu && is_tabu_val(x))) continue;
                    if (std::countr_zero(x) <= tz_T && (T % x) == 0ULL) {
                        uint64_t y = T / x;
                        if (!(opts.strict_tabu && is_tabu_val(y)) && pi.in_S1(y)) {
                            add_cand({x, y, T});
                        }
                    }
                }
            }
        };
        scan_3a(pi.S1_sorted);
        if (pi.has_overlay) scan_3a(pi.ov_S1_sorted);
    }

    // ------------------------------------------------------------------------
    // Layer 3D (Triwalk v6 Move 14): O(|K|) Scale-Matched Bilinear T = q*x +- r
    // (q in K U S1, r in K U S1 -> 3-op or 4-op) + Exact-Div Bilinear (q*x +- r)/d (3-op)!
    // ------------------------------------------------------------------------
    if (opts.enable_mitm3 && best_non_tabu_cost > 3 && cands.size() < 28) {
        const int max_c = opts.max_cost;
        pi.for_each_K([&](uint64_t x) {
            if (x < 2ULL || x > T || cands.size() >= 32) return;
            const uint64_t q0 = T / x;
            const uint64_t r0 = T - q0 * x;
            const uint64_t max_q = L / x;

            // Floor: T = q0 * x + r0
            if (q0 >= 2ULL && q0 <= max_q) {
                const bool q_k = pi.in_K(q0);
                const bool q_s1 = !q_k && !(opts.strict_tabu && is_tabu_val(q0)) && pi.in_S1(q0);
                if (q_k || q_s1) {
                    const uint64_t prod = q0 * x;
                    if (r0 == 0ULL) {
                        if (q_s1) add_cand({q0, T});
                    } else {
                        const bool r_k = pi.in_K(r0);
                        const bool r_s1 = !r_k && !(opts.strict_tabu && is_tabu_val(r0)) && pi.in_S1(r0);
                        if (r_k || r_s1) {
                            const int est_c = (q_s1 ? 1 : 0) + (r_s1 ? 1 : 0) + (pi.in_K(prod) ? 0 : 1) + 1;
                            if (est_c <= max_c && est_c <= best_non_tabu_cost) {
                                if (q_s1 && r_s1) add_cand({q0, r0, prod, T});
                                else if (q_s1) add_cand({q0, prod, T});
                                else if (r_s1) add_cand({r0, prod, T});
                                else add_cand({prod, T});
                            }
                        }
                    }
                }
            }
            // Ceiling: T = (q0 + 1) * x - r1 (ceiling-guarded!)
            if (r0 > 0ULL && q0 < max_q) {
                const uint64_t q1 = q0 + 1ULL;
                const bool q_k = pi.in_K(q1);
                const bool q_s1 = !q_k && !(opts.strict_tabu && is_tabu_val(q1)) && pi.in_S1(q1);
                if (q_k || q_s1) {
                    const uint64_t prod = q1 * x;
                    const uint64_t r1 = prod - T;
                    const bool r_k = pi.in_K(r1);
                    const bool r_s1 = !r_k && !(opts.strict_tabu && is_tabu_val(r1)) && pi.in_S1(r1);
                    if (r_k || r_s1) {
                        const int est_c = (q_s1 ? 1 : 0) + (r_s1 ? 1 : 0) + (pi.in_K(prod) ? 0 : 1) + 1;
                        if (est_c <= max_c && est_c <= best_non_tabu_cost) {
                            if (q_s1 && r_s1) add_cand({q1, r1, prod, T});
                            else if (q_s1) add_cand({q1, prod, T});
                            else if (r_s1) add_cand({r1, prod, T});
                            else add_cand({prod, T});
                        }
                    }
                }
            }
        });

        // Reverse Exact-Div Bilinear: T * d = q * x +- r  (q, r in K => 3 ops: prod, T*d, T!)
        if (best_non_tabu_cost > 3 && cands.size() < 32) {
            const uint64_t max_d = L / T;
            int d_cnt = 0;
            for (uint64_t d : pi.K_small) {
                if (d < 2ULL) continue;
                if (d > max_d || d_cnt >= 8 || best_non_tabu_cost <= 3) break;
                ++d_cnt;
                const uint64_t T2 = T * d;
                if (pi.in_K(T2) || (opts.strict_tabu && is_tabu_val(T2))) continue;
                pi.for_each_K([&](uint64_t x) {
                    if (x < 2ULL || x > T2 || best_non_tabu_cost <= 3) return;
                    const uint64_t q0 = T2 / x;
                    const uint64_t r0 = T2 - q0 * x;
                    if (q0 >= 2ULL && pi.in_K(q0)) {
                        const uint64_t prod = q0 * x;
                        if (r0 == 0ULL) add_cand({T2, T});
                        else if (pi.in_K(r0)) add_cand({prod, T2, T});
                    }
                    if (r0 > 0ULL && q0 < L / x) {
                        const uint64_t q1 = q0 + 1ULL;
                        if (pi.in_K(q1)) {
                            const uint64_t prod = q1 * x;
                            const uint64_t r1 = prod - T2;
                            if (pi.in_K(r1)) add_cand({prod, T2, T});
                        }
                    }
                });
            }
        }
    }

    // ------------------------------------------------------------------------
    // Layer 3C: Self-Reuse Identities (2h +- v = T, h*(h +- v) = T)
    // ------------------------------------------------------------------------
    if (cands.size() < 16) {
        pi.for_each_K([&](uint64_t v) {
            if (cands.size() >= 20) return;
            if (T > v && ((T - v) & 1ULL) == 0ULL) {
                uint64_t h = (T - v) >> 1;
                if (h > 0ULL && h <= L - h && !(opts.strict_tabu && is_tabu_val(h)) && pi.in_S1(h)) {
                    add_cand({h, 2ULL * h, T});
                }
            }
            if (T <= L - v && ((T + v) & 1ULL) == 0ULL) {
                uint64_t h = (T + v) >> 1;
                if (h > 0ULL && h <= L - h && !(opts.strict_tabu && is_tabu_val(h)) && pi.in_S1(h)) {
                    add_cand({h, 2ULL * h, T});
                }
            }
            u128 disc = static_cast<u128>(v) * static_cast<u128>(v) + static_cast<u128>(4) * static_cast<u128>(T);
            if (disc <= static_cast<u128>(std::numeric_limits<uint64_t>::max())) {
                uint64_t s = isqrt_u64(static_cast<uint64_t>(disc));
                if (static_cast<u128>(s) * static_cast<u128>(s) == disc) {
                    if (s > v && ((s - v) & 1ULL) == 0ULL) {
                        uint64_t h = (s - v) >> 1;
                        if (h > 0ULL && h <= L - v && !(opts.strict_tabu && is_tabu_val(h)) && pi.in_S1(h)) {
                            add_cand({h, h + v, T});
                        }
                    }
                    if (((s + v) & 1ULL) == 0ULL) {
                        uint64_t h = (s + v) >> 1;
                        if (h > v && h <= L && !(opts.strict_tabu && is_tabu_val(h)) && pi.in_S1(h)) {
                            add_cand({h, h - v, T});
                        }
                    }
                }
            }
        });
    }

    // ------------------------------------------------------------------------
    // Layer 3B: Focused Fast Caterpillar Chain (T = G op2 w, G has Cost 2)
    // ------------------------------------------------------------------------
    if (opts.enable_layer3b && cands.size() < 12) {
        auto try_G3 = [&](uint64_t G) {
            if (G == 0ULL || G > L || G == T || pi.in_K(G) || pi.in_S1(G)) return;
            if (opts.strict_tabu && is_tabu_val(G)) return;
            uint64_t u = 0;
            if (check_cost2_fast(pi, G, tabu, opts.strict_tabu, u)) {
                add_cand({u, G, T});
            }
        };

        if ((T & 1ULL) == 0ULL) try_G3(T >> 1);
        if (T >= 4ULL) {
            uint64_t sq = isqrt_u64(T);
            if (sq * sq == T) try_G3(sq);
        }

        const uint64_t max_mul_w = L / T;
        const int tz_T = std::countr_zero(T);
        // High-yield exact div / ceiling-safe mul across ALL K!
        pi.for_each_K([&](uint64_t w) {
            if (cands.size() >= 18) return;
            if (w >= 2ULL && w <= (T >> 1) && std::countr_zero(w) <= tz_T && (T % w) == 0ULL) {
                try_G3(T / w);
            }
            if (w >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(w) && (w % T) == 0ULL) {
                try_G3(w / T);
            }
            if (w >= 2ULL && w <= max_mul_w) {
                try_G3(T * w);
            }
        });

        // Add/Sub caterpillars: full K if full_layer3b, else top 32 nearest-to-T + 24 smallest K!
        if (cands.size() < 16) {
            if (opts.full_layer3b || pi.K_sorted.size() <= 80) {
                pi.for_each_K([&](uint64_t w) {
                    if (cands.size() >= 20) return;
                    if (T > w) try_G3(T - w);
                    if (T <= L - w) try_G3(T + w);
                    if (w > T) try_G3(w - T);
                });
            } else {
                // Closest 28 elements of K around T
                auto it = std::lower_bound(pi.K_sorted.begin(), pi.K_sorted.end(), T);
                int pos = static_cast<int>(it - pi.K_sorted.begin());
                int nK = static_cast<int>(pi.K_sorted.size());
                for (int off = -14; off < 14 && cands.size() < 20; ++off) {
                    int idx = pos + off;
                    if (idx < 0 || idx >= nK) continue;
                    uint64_t w = pi.K_sorted[static_cast<std::size_t>(idx)];
                    if (T > w) try_G3(T - w);
                    if (T <= L - w) try_G3(T + w);
                    if (w > T) try_G3(w - T);
                }
                // Smallest 24 elements of K_small
                for (std::size_t i = 0; i < std::min<std::size_t>(24, pi.K_small.size()) && cands.size() < 20; ++i) {
                    uint64_t w = pi.K_small[i];
                    if (T > w) try_G3(T - w);
                    if (T <= L - w) try_G3(T + w);
                }
                if (pi.has_overlay) {
                    for (uint64_t w : pi.ov_K) {
                        if (cands.size() >= 20) break;
                        if (T > w) try_G3(T - w);
                        if (T <= L - w) try_G3(T + w);
                        if (w > T) try_G3(w - T);
                    }
                }
            }
        }
    }

    if (best_non_tabu_cost <= 3) return finalize_return();
    if (opts.max_cost < 4) return finalize_return();

    // ------------------------------------------------------------------------
    // Layer 4: Deep CPU 4-op/5-op/6-op MITM & Filtered-D2 Quotient-Nudge!
    // - 4A: K * S1 and K * D2 nearest products + exact quotient splits
    // - 4B-TP: Full sorted-S1 two-pointer T = A * B +- R (Cost 3/4/5/6)
    // - 4C/4D: Shifted factoring & ceiling-safe division
    // - 4E: Filtered-D2 Quotient-Nudge (T = s1 * d2 +- r, q in {q0, q0+1} + S1 x D2 two-pointer
    //       + D2 +- S1 + D2 +- D2)
    // All products/sums strictly guarded with __uint128_t <= L for >0.9 ceiling safety.
    // ------------------------------------------------------------------------
    struct ResidueSeed {
        uint64_t r = 0;
        uint8_t n_vals = 0;
        uint8_t n_solved = 0;  // vals[0..n_solved-1] proven derivable from K; rest depend on r
        std::array<uint64_t, 5> vals{};
    };
    std::vector<ResidueSeed> top_residues;
    top_residues.reserve(256);

    // Keep the globally smallest residues (never silently drop tiny 4B-TP residues after 4A fills the buffer!)
    auto push_residue = [&](uint64_t rem, uint8_t n_solved, std::initializer_list<uint64_t> vs) {
        if (rem == 0ULL || rem > L) return;
        ResidueSeed rs;
        rs.r = rem;
        rs.n_solved = n_solved;
        uint8_t k = 0;
        for (uint64_t v : vs) {
            if (k < 5) rs.vals[k++] = v;
        }
        rs.n_vals = k;
        if (top_residues.size() < 256) {
            top_residues.push_back(rs);
        } else {
            // Compact to top 96 smallest (n_vals + 0.13*log2(r)) so later phases (4B-TP!) always enter!
            std::nth_element(
                top_residues.begin(), top_residues.begin() + 96, top_residues.end(),
                [](const ResidueSeed& a, const ResidueSeed& b) {
                    double sa = a.n_vals + 0.13 * std::log2(1.0 + static_cast<double>(a.r));
                    double sb = b.n_vals + 0.13 * std::log2(1.0 + static_cast<double>(b.r));
                    return sa < sb;
                });
            top_residues.resize(96);
            top_residues.push_back(rs);
        }
    };

    auto d2_allowed = [&](uint64_t u, uint64_t d2v) -> bool {
        if (opts.strict_tabu && (is_tabu_val(u) || is_tabu_val(d2v))) return false;
        return true;
    };

    const bool use_d2 = opts.enable_d2_mitm && pi.has_d2 && !pi.D2_sorted.empty();
    const bool use_d2_hash = use_d2 || (opts.enable_d2_local && pi.has_d2_local);

    if (opts.enable_layer4) {
        // 4A: K * S1 + K * D2 nearest products + exact quotient q0, q0+1 checks
        int d2_rem_checks = 0;
        int q_s1prod_checks = 0;
        int exact_q_rK_checks = 0;
        int exact_q_rS1_checks = 0;
        pi.for_each_K([&](uint64_t d) {
            if (d < 2ULL || d > T) return;
            uint64_t q = T / d;
            uint64_t nbrs[6];
            int nb = pi.nearest_in_S1(q, nbrs, 2);
            for (int i = 0; i < nb; ++i) {
                uint64_t b = nbrs[i];
                if (opts.strict_tabu && is_tabu_val(b)) continue;
                u128 p128 = static_cast<u128>(b) * static_cast<u128>(d);
                if (p128 > L) continue;
                uint64_t p = static_cast<uint64_t>(p128);
                if (p == T) { add_cand({b, T}); continue; }
                uint64_t r = (T > p) ? (T - p) : (p - T);
                if (pi.in_K(r)) {
                    add_cand({b, p, T});
                } else if (pi.in_S1(r)) {
                    add_cand({b, p, r, T});
                } else {
                    uint64_t ru = 0;
                    if (use_d2_hash && opts.max_cost >= 5 && pi.in_D2_local(r, ru) && d2_allowed(ru, r)) {
                        add_cand({b, p, ru, r, T});
                    } else if (r < (T >> 3)) {
                        push_residue(r, 2, {b, p, T});
                    }
                }
            }

            // K * D2 nearest products around q = T / d (Cost 3/4/5/6: 6B_D2K_D2!)
            if (use_d2 && best_non_tabu_cost > 4) {
                PoolIndex::D2Entry d2n[6];
                int nd = pi.nearest_in_D2(q, d2n, 2);
                for (int i = 0; i < nd; ++i) {
                    uint64_t d2v = d2n[i].val;
                    uint64_t d2u = d2n[i].parent_u;
                    if (!d2_allowed(d2u, d2v)) continue;
                    u128 p128 = static_cast<u128>(d2v) * static_cast<u128>(d);
                    if (p128 > L) continue;
                    uint64_t p = static_cast<uint64_t>(p128);
                    if (p == T) { add_cand({d2u, d2v, T}); continue; }
                    uint64_t r = (T > p) ? (T - p) : (p - T);
                    if (pi.in_K(r)) {
                        add_cand({d2u, d2v, p, T});
                    } else if (opts.max_cost >= 5 && pi.in_S1(r)) {
                        add_cand({d2u, d2v, p, r, T});
                    } else if (opts.max_cost >= 6 && best_non_tabu_cost > 5) {
                        uint64_t ru = 0;
                        if (pi.in_D2(r, ru) && d2_allowed(ru, r)) {
                            add_cand({d2u, d2v, p, ru, r, T});
                        } else if (r < (T >> 5)) {
                            push_residue(r, 3, {d2u, d2v, p, T});
                        }
                    }
                }
            }

            // Exact quotient q0, q1 when remainder r is in K, S1, OR full implicit D2!
            // Unlocks 5/6/7-op forms T = d * q +- r with full ~13.6M D2 + 30b/36b check_cost3/4!
            if (opts.enable_d2_mitm) {
                auto check_exact_q = [&](uint64_t qv, uint64_t pv, uint64_t rv) {
                    if (qv < 2ULL || rv == 0ULL || pv > L) return;
                    if (pi.in_K(rv)) {
                        if (exact_q_rK_checks >= 28) {
                            if (qv < (T >> 3)) push_residue(qv, 0, {pv, T});
                            return;
                        }
                        ++exact_q_rK_checks;
                        uint64_t qu = 0;
                        if (use_d2_hash && pi.in_D2_local(qv, qu) && d2_allowed(qu, qv)) {
                            add_cand({qu, qv, pv, T});
                        } else if (check_cost2_fast(pi, qv, tabu, opts.strict_tabu, qu)) {
                            add_cand({qu, qv, pv, T});
                        } else if (opts.max_cost >= 5 && best_non_tabu_cost > 5) {
                            std::array<uint64_t, 3> c3{};
                            int n3 = 0;
                            if (check_cost3_fast(pi, qv, tabu, opts.strict_tabu, c3, n3)) {
                                add_cand({c3[0], c3[1], c3[2], pv, T});
                            } else if (opts.max_cost >= 6 && best_non_tabu_cost > 6) {
                                std::array<uint64_t, 4> c4{};
                                if (check_cost4_ks1s1(pi, qv, tabu, opts.strict_tabu, c4)) {
                                    add_cand({c4[0], c4[1], c4[2], c4[3], pv, T});
                                } else if (q_s1prod_checks < 6 && qv >= (1ULL << 24) && qv <= (1ULL << 48)) {
                                    ++q_s1prod_checks;
                                    std::array<uint64_t, 5> sp{};
                                    int nsp = 0;
                                    int max_q_c = std::min(5, std::min(opts.max_cost, best_non_tabu_cost - 1) - 2);
                                    if (max_q_c >= 3 && check_s1_prod_pm_ks1(pi, qv, max_q_c, tabu, opts.strict_tabu, sp, nsp)) {
                                        if (nsp == 3) add_cand({sp[0], sp[1], sp[2], pv, T});
                                        else if (nsp == 4) add_cand({sp[0], sp[1], sp[2], sp[3], pv, T});
                                        else add_cand({sp[0], sp[1], sp[2], sp[3], sp[4], pv, T});
                                    } else if (qv < (T >> 3)) {
                                        push_residue(qv, 0, {pv, T});
                                    }
                                } else if (qv < (T >> 3)) {
                                    push_residue(qv, 0, {pv, T});
                                }
                            } else if (qv < (T >> 3)) {
                                push_residue(qv, 0, {pv, T});
                            }
                        } else if (qv < (T >> 3)) {
                            push_residue(qv, 0, {pv, T});
                        }
                    } else if (opts.max_cost >= 5 && best_non_tabu_cost > 4 && pi.in_S1(rv) &&
                               !(opts.strict_tabu && is_tabu_val(rv))) {
                        if (exact_q_rS1_checks >= 20) {
                            if (qv < (T >> 4)) push_residue(qv, 1, {rv, pv, T});
                            return;
                        }
                        ++exact_q_rS1_checks;
                        uint64_t qu = 0;
                        if (use_d2_hash && pi.in_D2_local(qv, qu) && d2_allowed(qu, qv)) {
                            add_cand({qu, qv, pv, rv, T});
                        } else if (check_cost2_fast(pi, qv, tabu, opts.strict_tabu, qu)) {
                            add_cand({qu, qv, pv, rv, T});
                        } else if (opts.max_cost >= 6 && best_non_tabu_cost > 6) {
                            std::array<uint64_t, 3> c3{};
                            int n3 = 0;
                            if (check_cost3_fast(pi, qv, tabu, opts.strict_tabu, c3, n3)) {
                                add_cand({c3[0], c3[1], c3[2], pv, rv, T});
                            } else if (opts.max_cost >= 7 && best_non_tabu_cost > 7) {
                                std::array<uint64_t, 4> c4{};
                                if (check_cost4_ks1s1(pi, qv, tabu, opts.strict_tabu, c4)) {
                                    add_cand({c4[0], c4[1], c4[2], c4[3], pv, rv, T});
                                } else if (q_s1prod_checks < 6 && qv >= (1ULL << 24) && qv <= (1ULL << 48)) {
                                    ++q_s1prod_checks;
                                    std::array<uint64_t, 5> sp{};
                                    int nsp = 0;
                                    int max_q_c = std::min(5, std::min(opts.max_cost, best_non_tabu_cost - 1) - 3);
                                    if (max_q_c >= 3 && check_s1_prod_pm_ks1(pi, qv, max_q_c, tabu, opts.strict_tabu, sp, nsp)) {
                                        if (nsp == 3) add_cand({sp[0], sp[1], sp[2], pv, rv, T});
                                        else if (nsp == 4) add_cand({sp[0], sp[1], sp[2], sp[3], pv, rv, T});
                                        else add_cand({sp[0], sp[1], sp[2], sp[3], sp[4], pv, rv, T});
                                    } else if (qv < (T >> 4)) {
                                        push_residue(qv, 1, {rv, pv, T});
                                    }
                                } else if (qv < (T >> 4)) {
                                    push_residue(qv, 1, {rv, pv, T});
                                }
                            } else if (qv < (T >> 4)) {
                                push_residue(qv, 1, {rv, pv, T});
                            }
                        } else if (qv < (T >> 4)) {
                            push_residue(qv, 1, {rv, pv, T});
                        }
                    } else if (opts.max_cost >= 6 && best_non_tabu_cost > 6 &&
                               d2_rem_checks < 14 && rv < (1ULL << 34)) {
                        ++d2_rem_checks;
                        uint64_t ru = 0;
                        if (check_cost2_fast(pi, rv, tabu, opts.strict_tabu, ru)) {
                            uint64_t qu = 0;
                            if (check_cost2_fast(pi, qv, tabu, opts.strict_tabu, qu)) {
                                add_cand({qu, qv, pv, ru, rv, T});
                            } else if (opts.max_cost >= 7 && best_non_tabu_cost > 7) {
                                std::array<uint64_t, 3> c3{};
                                int n3 = 0;
                                if (check_cost3_fast(pi, qv, tabu, opts.strict_tabu, c3, n3)) {
                                    add_cand({c3[0], c3[1], c3[2], pv, ru, rv, T});
                                }
                            }
                        }
                    }
                };
                check_exact_q(q, q * d, T - q * d);
                uint64_t q1 = q + 1ULL;
                if (static_cast<u128>(q1) * static_cast<u128>(d) <= L) {
                    uint64_t p1 = q1 * d;
                    check_exact_q(q1, p1, p1 - T);
                }
            }
        });

        // 4B-TP: Full Sorted-S1 Two-Pointer T = A * B +- R (Cost 3/4/5/6/7/8 + top-24 tightest residues!)
        // Scans ALL tightest pairs (A, B) in O(|S1|) = ~0.15 ms and keeps a dedicated min-buffer of tightest R!
        if (best_non_tabu_cost > 4 && !pi.S1_sorted.empty()) {
            const auto& S1v = pi.S1_sorted;
            const std::size_t ns1 = S1v.size();
            struct TightAB {
                uint64_t r, a, b, p;
            };
            std::array<TightAB, 24> best_ab{};
            int n_best_ab = 0;
            uint64_t worst_ab_r = (T >> 5);

            auto eval_ab = [&](uint64_t a, uint64_t b) {
                if (a < 2ULL || b < 2ULL || a > T || b > T) return;
                if (pi.in_K(a) || pi.in_K(b)) return;
                if (opts.strict_tabu && (is_tabu_val(a) || is_tabu_val(b))) return;
                u128 p128 = static_cast<u128>(a) * static_cast<u128>(b);
                if (p128 > L) return;
                uint64_t p = static_cast<uint64_t>(p128);
                if (p == T) { add_cand({a, b, T}); return; }
                uint64_t r = (T > p) ? (T - p) : (p - T);
                if (pi.in_K(r)) {
                    add_cand({a, b, p, T});
                } else if (opts.max_cost >= 5 && best_non_tabu_cost > 4 && pi.in_S1(r)) {
                    add_cand({a, b, p, r, T});
                } else if (opts.max_cost >= 6 && best_non_tabu_cost > 5) {
                    uint64_t ru = 0;
                    if (use_d2 && pi.in_D2(r, ru) && d2_allowed(ru, r)) {
                        add_cand({a, b, p, ru, r, T});
                    } else if (r < worst_ab_r) {
                        if (n_best_ab < 24) {
                            best_ab[static_cast<std::size_t>(n_best_ab++)] = TightAB{r, a, b, p};
                            if (n_best_ab == 24) {
                                uint64_t mx = 0;
                                for (int k = 0; k < 24; ++k) if (best_ab[k].r > mx) mx = best_ab[k].r;
                                worst_ab_r = mx;
                            }
                        } else {
                            int mx_i = 0;
                            for (int k = 1; k < 24; ++k) if (best_ab[k].r > best_ab[mx_i].r) mx_i = k;
                            best_ab[static_cast<std::size_t>(mx_i)] = TightAB{r, a, b, p};
                            uint64_t mx = 0;
                            for (int k = 0; k < 24; ++k) if (best_ab[k].r > mx) mx = best_ab[k].r;
                            worst_ab_r = mx;
                        }
                    }
                }
            };

            // Fast high-density two-pointer sweep (up to 4000 steps when enable_d2_mitm, 2400 when fast)
            std::size_t i = 0;
            std::size_t j = ns1 - 1;
            const std::size_t i_step = opts.enable_d2_mitm
                                           ? std::max<std::size_t>(1, ns1 / 4000)
                                           : std::max<std::size_t>(1, ns1 / 2400);
            const uint64_t sqT = isqrt_u64(T);
            while (i <= j && S1v[i] <= sqT + 1ULL) {
                const uint64_t a = S1v[i];
                const uint64_t b = S1v[j];
                u128 p128 = static_cast<u128>(a) * static_cast<u128>(b);
                if (p128 == static_cast<u128>(T)) {
                    eval_ab(a, b);
                    if (best_non_tabu_cost <= 3) break;
                    i += i_step;
                    if (j > 0) --j;
                } else if (p128 < static_cast<u128>(T)) {
                    eval_ab(a, b);
                    if (j + 1 < ns1) eval_ab(a, S1v[j + 1]);
                    if (best_non_tabu_cost <= 4) break;
                    i += i_step;
                } else {
                    if (p128 <= L) eval_ab(a, b);
                    if (j > 0 && static_cast<u128>(a) * static_cast<u128>(S1v[j - 1]) < static_cast<u128>(T)) {
                        eval_ab(a, S1v[j - 1]);
                    }
                    if (best_non_tabu_cost <= 4) break;
                    if (j == 0) break;
                    --j;
                }
            }

            // Also scan overlay S1 values against S1_sorted + ov_S1_sorted
            if (pi.has_overlay && !pi.ov_S1_sorted.empty() && best_non_tabu_cost > 4) {
                for (uint64_t a : pi.ov_S1_sorted) {
                    if (a < 2ULL || a > T) continue;
                    uint64_t q = T / a;
                    uint64_t nbrs[6];
                    int nb = pi.nearest_in_S1(q, nbrs, 1);
                    for (int k = 0; k < nb; ++k) eval_ab(a, nbrs[k]);
                    if (best_non_tabu_cost <= 4) break;
                }
            }
            for (int k = 0; k < n_best_ab; ++k) {
                push_residue(best_ab[static_cast<std::size_t>(k)].r, 3,
                             {best_ab[static_cast<std::size_t>(k)].a,
                              best_ab[static_cast<std::size_t>(k)].b,
                              best_ab[static_cast<std::size_t>(k)].p, T});
            }
        }

        // 4E: Filtered-D2 Quotient-Nudge (T = s1 * d2 +- r) & Direct D2 MITM!
        if (opts.enable_d2_mitm && best_non_tabu_cost > 4 && !pi.S1_sorted.empty()) {
            const auto& S1v = pi.S1_sorted;
            const std::size_t ns1 = S1v.size();

            // 4E-1: Direct 4A_D2_S1 (T = d2 +- s1, Cost 4) via O(1) D2_map lookup
            if (use_d2 && best_non_tabu_cost > 4) {
                const std::size_t step = std::max<std::size_t>(1, ns1 / 3200);
                for (std::size_t i = 0; i < ns1 && best_non_tabu_cost > 4; i += step) {
                    uint64_t s1 = S1v[i];
                    if (pi.in_K(s1) || (opts.strict_tabu && is_tabu_val(s1))) continue;
                    uint64_t u = 0;
                    if (T > s1 && pi.in_D2(T - s1, u) && d2_allowed(u, T - s1)) {
                        add_cand({s1, u, T - s1, T});
                    } else if (T <= L - s1 && pi.in_D2(T + s1, u) && d2_allowed(u, T + s1)) {
                        add_cand({s1, u, T + s1, T});
                    } else if (s1 > T && pi.in_D2(s1 - T, u) && d2_allowed(u, s1 - T)) {
                        add_cand({s1, u, s1 - T, T});
                    }
                }
            }

            // 4E-2: Full-S1 Exact Quotient-Nudge (T = s1 * q +- r, q in {q0, q0+1}, r in K u S1)
            // Filters ALL S1_sorted in O(1) on r in K u S1 (~0.3 ms!), then tests FULL implicit
            // D2 (check_cost2_fast), Cost-3 (check_cost3_fast), and Cost-4 (check_cost4_ks1s1) on q!
            if (opts.max_cost >= 5 && best_non_tabu_cost > 4) {
                const std::size_t step = std::max<std::size_t>(1, ns1 / 3200);
                int exact_q_checks = 0;
                int deep_q_checks = 0;
                for (std::size_t i = 0; i < ns1 && best_non_tabu_cost > 4; i += step) {
                    const uint64_t s1 = S1v[i];
                    if (s1 < 16ULL) continue;
                    if (s1 > (T >> 2)) break;
                    if (pi.in_K(s1) || (opts.strict_tabu && is_tabu_val(s1))) continue;

                    const uint64_t q0 = T / s1;
                    const uint64_t p0 = q0 * s1;
                    const uint64_t r0 = T - p0;

                    auto test_qn = [&](uint64_t qv, uint64_t pv, uint64_t rv) {
                        if (qv < 2ULL || rv == 0ULL) return;
                        const bool r_in_K = pi.in_K(rv);
                        const bool r_in_S1 = (!r_in_K) && (opts.max_cost >= 6) && (best_non_tabu_cost > 5) &&
                                             pi.in_S1(rv) && !(opts.strict_tabu && is_tabu_val(rv));
                        if (r_in_K || r_in_S1) {
                            uint64_t qu = 0;
                            if (use_d2_hash && pi.in_D2_local(qv, qu) && d2_allowed(qu, qv)) {
                                if (r_in_K) add_cand({s1, qu, qv, pv, T});
                                else add_cand({s1, qu, qv, pv, rv, T});
                                return;
                            }
                            if (exact_q_checks < 18) {
                                ++exact_q_checks;
                                if (check_cost2_fast(pi, qv, tabu, opts.strict_tabu, qu)) {
                                    if (r_in_K) add_cand({s1, qu, qv, pv, T});
                                    else add_cand({s1, qu, qv, pv, rv, T});
                                    return;
                                }
                                const int need_c3 = r_in_K ? 6 : 7;
                                if (opts.max_cost >= need_c3 && best_non_tabu_cost > need_c3 && deep_q_checks < 8) {
                                    ++deep_q_checks;
                                    std::array<uint64_t, 3> c3{};
                                    int n3 = 0;
                                    if (check_cost3_fast(pi, qv, tabu, opts.strict_tabu, c3, n3)) {
                                        if (r_in_K) add_cand({s1, c3[0], c3[1], c3[2], pv, T});
                                        else add_cand({s1, c3[0], c3[1], c3[2], pv, rv, T});
                                        return;
                                    }
                                    if (r_in_K && opts.max_cost >= 7 && best_non_tabu_cost > 7) {
                                        std::array<uint64_t, 4> c4{};
                                        if (check_cost4_ks1s1(pi, qv, tabu, opts.strict_tabu, c4)) {
                                            add_cand({s1, c4[0], c4[1], c4[2], c4[3], pv, T});
                                            return;
                                        }
                                    }
                                }
                            }
                            if (qv < (T >> 4)) {
                                if (r_in_K) push_residue(qv, 1, {s1, pv, T});
                                else push_residue(qv, 2, {s1, rv, pv, T});
                            }
                        } else if (use_d2_hash && opts.max_cost >= 6 && best_non_tabu_cost > 5 &&
                                   pi.in_S1(qv) && !(opts.strict_tabu && is_tabu_val(qv))) {
                            uint64_t ru = 0;
                            if (pi.in_D2_local(rv, ru) && d2_allowed(ru, rv)) {
                                add_cand({s1, qv, pv, ru, rv, T});
                            }
                        }
                    };

                    test_qn(q0, p0, r0);
                    const uint64_t q1 = q0 + 1ULL;
                    if (static_cast<u128>(q1) * static_cast<u128>(s1) <= L) {
                        const uint64_t p1 = q1 * s1;
                        test_qn(q1, p1, p1 - T);
                    }
                }
            }

            // 4E-3: Sorted Two-Pointer S1_sorted x D2_sorted (T = s1 * d2 +- r, Cost 4/5/6/7)
            if (use_d2 && opts.max_cost >= 5 && best_non_tabu_cost > 4) {
                const auto& D2v = pi.D2_sorted;
                const std::size_t nd2 = D2v.size();
                auto eval_s1_d2 = [&](uint64_t s1, const PoolIndex::D2Entry& d2) {
                    if (s1 < 2ULL || d2.val < 2ULL || pi.in_K(s1)) return;
                    if (opts.strict_tabu && is_tabu_val(s1)) return;
                    if (!d2_allowed(d2.parent_u, d2.val)) return;
                    u128 p128 = static_cast<u128>(s1) * static_cast<u128>(d2.val);
                    if (p128 > L) return;
                    uint64_t p = static_cast<uint64_t>(p128);
                    if (p == T) { add_cand({s1, d2.parent_u, d2.val, T}); return; }
                    uint64_t r = (T > p) ? (T - p) : (p - T);
                    if (pi.in_K(r)) {
                        add_cand({s1, d2.parent_u, d2.val, p, T});
                    } else if (opts.max_cost >= 6 && best_non_tabu_cost > 5 && pi.in_S1(r)) {
                        add_cand({s1, d2.parent_u, d2.val, p, r, T});
                    } else if (opts.max_cost >= 7 && best_non_tabu_cost > 6) {
                        uint64_t ru = 0;
                        if (pi.in_D2(r, ru) && d2_allowed(ru, r)) {
                            add_cand({s1, d2.parent_u, d2.val, p, ru, r, T});
                        }
                    }
                };

                std::size_t i = 0;
                std::size_t j = nd2 - 1;
                int steps = 0;
                while (i < ns1 && steps < 48000) {
                    ++steps;
                    const uint64_t s1 = S1v[i];
                    if (s1 > T) break;
                    const auto& d2 = D2v[j];
                    u128 p128 = static_cast<u128>(s1) * static_cast<u128>(d2.val);
                    if (p128 == static_cast<u128>(T)) {
                        eval_s1_d2(s1, d2);
                        if (best_non_tabu_cost <= 4) break;
                        ++i;
                        if (j > 0) --j;
                    } else if (p128 < static_cast<u128>(T)) {
                        eval_s1_d2(s1, d2);
                        if (j + 1 < nd2) eval_s1_d2(s1, D2v[j + 1]);
                        if (best_non_tabu_cost <= 4) break;
                        ++i;
                    } else {
                        if (p128 <= L) eval_s1_d2(s1, d2);
                        if (j > 0 && static_cast<u128>(s1) * static_cast<u128>(D2v[j - 1].val) < static_cast<u128>(T)) {
                            eval_s1_d2(s1, D2v[j - 1]);
                        }
                        if (best_non_tabu_cost <= 4) break;
                        if (j == 0) break;
                        --j;
                    }
                }
            }

            // 4E-4: Fast Two-Pointer 5B_D2_D2 (T = d2_a +- d2_b, Cost 5!)
            if (use_d2 && opts.max_cost >= 5 && best_non_tabu_cost > 5) {
                const auto& D2v = pi.D2_sorted;
                const std::size_t nd2 = D2v.size();
                // Addition: d2_a + d2_b = T
                if (nd2 >= 2) {
                    std::size_t lo = 0;
                    std::size_t hi = nd2 - 1;
                    int steps = 0;
                    while (lo < hi && steps < 16000) {
                        ++steps;
                        u128 sum = static_cast<u128>(D2v[lo].val) + static_cast<u128>(D2v[hi].val);
                        if (sum == static_cast<u128>(T)) {
                            if (d2_allowed(D2v[lo].parent_u, D2v[lo].val) &&
                                d2_allowed(D2v[hi].parent_u, D2v[hi].val)) {
                                add_cand({D2v[lo].parent_u, D2v[lo].val, D2v[hi].parent_u, D2v[hi].val, T});
                                break;
                            }
                            ++lo; --hi;
                        } else if (sum < static_cast<u128>(T)) {
                            ++lo;
                        } else {
                            --hi;
                        }
                    }
                }
                // Subtraction: d2_hi - d2_lo = T
                if (best_non_tabu_cost > 5 && nd2 >= 2 && D2v.back().val > T) {
                    auto it_hi = std::upper_bound(D2v.begin(), D2v.end(), T,
                                                  [](uint64_t v, const PoolIndex::D2Entry& e) { return v < e.val; });
                    std::size_t hi = static_cast<std::size_t>(it_hi - D2v.begin());
                    std::size_t lo = 0;
                    int steps = 0;
                    while (hi < nd2 && lo < hi && steps < 16000) {
                        ++steps;
                        uint64_t diff = D2v[hi].val - D2v[lo].val;
                        if (diff == T) {
                            if (d2_allowed(D2v[lo].parent_u, D2v[lo].val) &&
                                d2_allowed(D2v[hi].parent_u, D2v[hi].val)) {
                                add_cand({D2v[lo].parent_u, D2v[lo].val, D2v[hi].parent_u, D2v[hi].val, T});
                                break;
                            }
                            ++lo; ++hi;
                        } else if (diff > T) {
                            ++lo;
                        } else {
                            ++hi;
                        }
                    }
                }
            }
        }

        // 4C: Shifted exact factoring (T +- c) / d for top 12 small shifts c in K_small
        if (best_non_tabu_cost > 4) {
            const std::size_t n_shifts = std::min<std::size_t>(12, pi.K_small.size());
            int q_cost2_checks = 0;
            for (std::size_t si = 0; si < n_shifts && best_non_tabu_cost > 4; ++si) {
                uint64_t c = pi.K_small[si];
                uint64_t tps[2];
                int ntp = 0;
                if (T > c) tps[ntp++] = T - c;
                if (T <= L - c) tps[ntp++] = T + c;
                for (int k = 0; k < ntp; ++k) {
                    uint64_t tp = tps[k];
                    if (opts.strict_tabu && is_tabu_val(tp)) continue;
                    int tz_tp = std::countr_zero(tp);
                    for (uint64_t d : pi.K_sorted) {
                        if (d < 2ULL) continue;
                        if (d > (tp >> 1)) break;
                        if (std::countr_zero(d) > tz_tp || (tp % d) != 0ULL) continue;
                        uint64_t q = tp / d;
                        if (pi.in_S1(q)) {
                            add_cand({q, tp, T});
                        } else if (q_cost2_checks < 24) {
                            ++q_cost2_checks;
                            uint64_t u = 0;
                            if (check_cost2_fast(pi, q, tabu, opts.strict_tabu, u)) {
                                add_cand({u, q, tp, T});
                            }
                        }
                    }
                }
            }
        }

        // 4D: Ceiling-safe division T = G / m for top 4 small m in K_small (only if still > 4)
        if (best_non_tabu_cost > 4) {
            int tried_m = 0;
            for (std::size_t i = 0; i < pi.K_small.size() && tried_m < 4; ++i) {
                uint64_t m = pi.K_small[i];
                if (m < 2ULL || static_cast<u128>(T) * static_cast<u128>(m) > L) continue;
                ++tried_m;
                uint64_t Tm = T * m;
                uint64_t x = 0, y = 0;
                if (check_cost3a_fast(pi, Tm, tabu, opts.strict_tabu, x, y, 1800)) {
                    add_cand({x, y, Tm, T});
                    break;
                }
            }
        }

        // Close top 40 smallest residues via exact Cost-2 (~0.08 ms) and top 5 via Cost-3A (~0.25 ms)!
        if (!top_residues.empty() && opts.max_cost >= 5 && best_non_tabu_cost > 4) {
            std::sort(top_residues.begin(), top_residues.end(),
                      [](const ResidueSeed& a, const ResidueSeed& b) {
                          double sa = a.n_vals + 0.13 * std::log2(1.0 + static_cast<double>(a.r));
                          double sb = b.n_vals + 0.13 * std::log2(1.0 + static_cast<double>(b.r));
                          if (std::abs(sa - sb) > 1e-6) return sa < sb;
                          return a.r < b.r;
                      });
            if (top_residues.size() > 40) top_residues.resize(40);

            auto emit_res = [&](const ResidueSeed& rs, std::initializer_list<uint64_t> extra) {
                std::vector<uint64_t> vals;
                vals.reserve(rs.n_vals + extra.size());
                int th = 0;
                auto push_v = [&](uint64_t v) -> bool {
                    if (v == 0ULL || v > L) return false;
                    if (pi.in_K(v)) return true;
                    for (uint64_t e : vals) if (e == v) return true;
                    vals.push_back(v);
                    if (v != T && is_tabu_val(v)) ++th;
                    return true;
                };
                for (uint64_t v : extra) if (!push_v(v)) return;
                for (uint8_t k = 0; k < rs.n_vals; ++k) if (!push_v(rs.vals[k])) return;
                int c = static_cast<int>(vals.size());
                if (c == 0 || c > opts.max_cost) return;
                if (opts.strict_tabu && th > 0) return;
                if (c > best_non_tabu_cost) return;
                uint64_t zh = compute_zobrist(vals);
                if (!seen_hashes.insert(zh).second) return;
                if (th == 0 && c < best_non_tabu_cost) best_non_tabu_cost = c;
                cands.push_back(DerivationCandidate{std::move(vals), th});
            };

            for (std::size_t ri = 0; ri < top_residues.size(); ++ri) {
                const auto& rs = top_residues[ri];
                const int cap_now = std::min(opts.max_cost, best_non_tabu_cost);
                if (static_cast<int>(rs.n_vals) + 2 <= cap_now) {
                    uint64_t u = 0;
                    if (check_cost2_fast(pi, rs.r, tabu, opts.strict_tabu, u)) {
                        emit_res(rs, {u, rs.r});
                        continue;
                    }
                }
                if (static_cast<int>(rs.n_vals) + 3 <= cap_now) {
                    std::array<uint64_t, 3> c3{};
                    int n3 = 0;
                    if (check_cost3_fast(pi, rs.r, tabu, opts.strict_tabu, c3, n3)) {
                        emit_res(rs, {c3[0], c3[1], c3[2]});
                        continue;
                    }
                    if (ri < 8) {
                        uint64_t x = 0, y = 0;
                        if (check_cost3a_fast(pi, rs.r, tabu, opts.strict_tabu, x, y, 1400)) {
                            emit_res(rs, {x, y, rs.r});
                            continue;
                        }
                    }
                }
                if (opts.enable_d2_mitm && ri < 24 &&
                    static_cast<int>(rs.n_vals) + 4 <= cap_now) {
                    std::array<uint64_t, 4> c4{};
                    if (check_cost4_ks1s1(pi, rs.r, tabu, opts.strict_tabu, c4)) {
                        emit_res(rs, {c4[0], c4[1], c4[2], c4[3]});
                        continue;
                    }
                }
                if (opts.enable_d2_mitm && ri < 8 && rs.r >= (1ULL << 18) &&
                    static_cast<int>(rs.n_vals) + 3 <= cap_now) {
                    int max_rc = std::min(5, cap_now - static_cast<int>(rs.n_vals));
                    std::array<uint64_t, 5> sp{};
                    int nsp = 0;
                    if (max_rc >= 3 && check_s1_prod_pm_ks1(pi, rs.r, max_rc, tabu, opts.strict_tabu, sp, nsp)) {
                        if (nsp == 3) emit_res(rs, {sp[0], sp[1], sp[2]});
                        else if (nsp == 4) emit_res(rs, {sp[0], sp[1], sp[2], sp[3]});
                        else emit_res(rs, {sp[0], sp[1], sp[2], sp[3], sp[4]});
                    }
                }
            }
        }
    }

    if (best_non_tabu_cost <= 4) return finalize_return();

    // ------------------------------------------------------------------------
    // Layer 5: Residue-Seeded Ceiling-Aware Backward Beam Search (Fast! ~0.8 ms)
    // Invariant: st.added[0..n_add-1] are committed non-K values, st.ops == st.n_add,
    //            st.g1 (and optional st.g2) are uncommitted open subgoals.
    // ------------------------------------------------------------------------
    // Run Layer-5 beam when Layer 4 hasn't beaten max_cost yet (avoids 25ms tax on already-shortened cones!)
    if (opts.enable_beam && opts.max_cost >= 5 && best_non_tabu_cost >= opts.max_cost) {
        struct BeamState {
            uint64_t g1 = 0;
            uint64_t g2 = 0;
            uint8_t ops = 0;
            uint8_t n_add = 0;
            uint16_t solved_mask = 0;  // bit i = 1 iff added[i] is proven derivable from K alone (acyclic!)
            std::array<uint64_t, 12> added{};
            double f = 0.0;

            int find_val(uint64_t v) const noexcept {
                for (uint8_t i = 0; i < n_add; ++i) if (added[i] == v) return static_cast<int>(i);
                return -1;
            }
            bool is_solved_idx(int idx) const noexcept {
                return idx >= 0 && ((solved_mask & (1u << idx)) != 0u);
            }
            bool push_open(uint64_t v) noexcept {
                int idx = find_val(v);
                if (idx >= 0) return is_solved_idx(idx);  // reject revisiting open ancestor (cycle!)
                if (n_add >= 12) return false;
                added[n_add++] = v;
                ops = n_add;
                return true;
            }
            bool push_solved(uint64_t v) noexcept {
                int idx = find_val(v);
                if (idx >= 0) return is_solved_idx(idx);  // cannot mark an open ancestor as solved!
                if (n_add >= 12) return false;
                solved_mask = static_cast<uint16_t>(solved_mask | (1u << n_add));
                added[n_add++] = v;
                ops = n_add;
                return true;
            }
        };

        auto commit_beam = [&](const BeamState& st, std::initializer_list<uint64_t> extra) {
            std::vector<uint64_t> vals;
            vals.reserve(st.n_add + extra.size());
            int th = 0;
            for (uint8_t i = 0; i < st.n_add; ++i) {
                uint64_t v = st.added[i];
                if (!pi.in_K(v)) {
                    vals.push_back(v);
                    if (v != T && is_tabu_val(v)) ++th;
                }
            }
            for (uint64_t v : extra) {
                if (v == 0ULL || v > L || pi.in_K(v)) continue;
                bool dup = false;
                for (uint64_t e : vals) if (e == v) { dup = true; break; }
                if (!dup) {
                    vals.push_back(v);
                    if (v != T && is_tabu_val(v)) ++th;
                }
            }
            int c = static_cast<int>(vals.size());
            if (c == 0 || c > opts.max_cost) return;
            if (opts.strict_tabu && th > 0) return;
            if (c > best_non_tabu_cost) return;
            uint64_t zh = compute_zobrist(vals);
            if (!seen_hashes.insert(zh).second) return;
            if (th == 0 && c < best_non_tabu_cost) best_non_tabu_cost = c;
            cands.push_back(DerivationCandidate{std::move(vals), th});
        };

        std::vector<BeamState> beam;
        BeamState root;
        root.g1 = T;
        root.f = heuristic_goal_cost(pi, T);
        beam.push_back(root);

        // Inject top 10 Layer-4 product-residue seeds directly into depth 0 of the beam!!
        // Invariant: vals[0..n_solved-1] are proven derivable from K alone; vals[n_solved..n_vals-1] are open.
        for (std::size_t ri = 0; ri < std::min<std::size_t>(10, top_residues.size()); ++ri) {
            const auto& rs = top_residues[ri];
            BeamState bs;
            bool ok = true;
            for (uint8_t k = 0; k < rs.n_vals; ++k) {
                uint64_t v = rs.vals[k];
                if (pi.in_K(v)) continue;
                bool is_solved = (k < rs.n_solved);
                ok = ok && (is_solved ? bs.push_solved(v) : bs.push_open(v));
            }
            if (ok && static_cast<int>(bs.ops) + 1 <= std::min(opts.max_cost, best_non_tabu_cost)) {
                bs.g1 = rs.r;
                bs.f = static_cast<double>(bs.ops) + heuristic_goal_cost(pi, rs.r);
                beam.push_back(bs);
            }
        }

        const int max_depth = std::min(opts.max_cost - 1, 6);
        const int W = std::max(8, opts.beam_width);

        for (int depth = 0; depth < max_depth && !beam.empty(); ++depth) {
            int limit_cost = std::min(opts.max_cost, best_non_tabu_cost);
            std::vector<BeamState> next_beam;
            next_beam.reserve(static_cast<std::size_t>(W) * 12);

            auto push_next = [&](BeamState ns) {
                if (ns.g1 != 0ULL) {
                    if (pi.in_K(ns.g1)) {
                        ns.g1 = 0ULL;
                    } else {
                        int idx = ns.find_val(ns.g1);
                        if (idx >= 0) {
                            if (ns.is_solved_idx(idx)) ns.g1 = 0ULL;
                            else return;  // CYCLE on open ancestor — reject!
                        }
                    }
                }
                if (ns.g2 != 0ULL) {
                    if (pi.in_K(ns.g2)) {
                        ns.g2 = 0ULL;
                    } else {
                        int idx = ns.find_val(ns.g2);
                        if (idx >= 0) {
                            if (ns.is_solved_idx(idx)) ns.g2 = 0ULL;
                            else return;  // CYCLE on open ancestor — reject!
                        }
                    }
                }
                if (ns.g1 == 0ULL && ns.g2 != 0ULL) { ns.g1 = ns.g2; ns.g2 = 0ULL; }
                if (ns.g1 == 0ULL && ns.g2 == 0ULL) {
                    commit_beam(ns, {});
                    return;
                }
                if (ns.g2 != 0ULL && ns.g1 > ns.g2) std::swap(ns.g1, ns.g2);
                int min_rem = (ns.g2 != 0ULL) ? 2 : 1;
                if (static_cast<int>(ns.ops) + min_rem > limit_cost) return;
                ns.f = static_cast<double>(ns.ops) +
                       heuristic_goal_cost(pi, ns.g1) +
                       (ns.g2 ? heuristic_goal_cost(pi, ns.g2) : 0.0);
                if (ns.f > static_cast<double>(limit_cost) + 3.0) return;
                next_beam.push_back(ns);
            };

            for (std::size_t bi = 0; bi < beam.size(); ++bi) {
                const BeamState& st = beam[bi];
                if (static_cast<int>(st.ops) >= limit_cost) continue;

                // 2-subgoal state: close smaller subgoal g1 via Cost 1/2
                if (st.g2 != 0ULL) {
                    uint64_t g = st.g1;
                    if (pi.in_S1(g)) {
                        BeamState ns = st;
                        if (ns.push_solved(g)) { ns.g1 = ns.g2; ns.g2 = 0ULL; push_next(ns); }
                        continue;
                    }
                    uint64_t u = 0;
                    if (static_cast<int>(st.ops) + 3 <= limit_cost &&
                        check_cost2_fast(pi, g, tabu, opts.strict_tabu, u)) {
                        BeamState ns = st;
                        if (ns.push_solved(u) && ns.push_solved(g)) { ns.g1 = ns.g2; ns.g2 = 0ULL; push_next(ns); }
                        continue;
                    }
                    // Otherwise peel g2 by 1 step
                    uint64_t gb = st.g2;
                    uint64_t nbrs[6];
                    int nk = pi.nearest_in_K(gb, nbrs, 1);
                    for (int i = 0; i < nk; ++i) {
                        uint64_t ng = (gb > nbrs[i]) ? (gb - nbrs[i]) : (nbrs[i] - gb);
                        if (ng > 0ULL && ng < gb) {
                            BeamState ns = st;
                            if (ns.push_open(gb)) { ns.g2 = ng; push_next(ns); }
                        }
                    }
                    continue;
                }

                // 1-subgoal state g = st.g1
                const uint64_t g = st.g1;
                if (pi.in_S1(g)) {
                    commit_beam(st, {g});
                    limit_cost = std::min(opts.max_cost, best_non_tabu_cost);
                    continue;
                }
                if (static_cast<int>(st.ops) + 2 <= limit_cost) {
                    uint64_t u = 0;
                    if (check_cost2_fast(pi, g, tabu, opts.strict_tabu, u)) {
                        commit_beam(st, {u, g});
                        limit_cost = std::min(opts.max_cost, best_non_tabu_cost);
                        continue;
                    }
                }
                if (static_cast<int>(st.ops) + 2 > limit_cost) continue;

                // 1. Exact divisors d in K (top 4 largest)
                int div_cnt = 0;
                int tz_g = std::countr_zero(g);
                for (int ki = static_cast<int>(pi.K_sorted.size()) - 1; ki >= 0 && div_cnt < 4; --ki) {
                    uint64_t d = pi.K_sorted[static_cast<std::size_t>(ki)];
                    if (d < 2ULL || d > (g >> 1)) continue;
                    if (std::countr_zero(d) <= tz_g && (g % d) == 0ULL) {
                        uint64_t ng = g / d;
                        if (!(opts.strict_tabu && is_tabu_val(ng))) {
                            BeamState ns = st;
                            if (ns.push_open(g)) { ns.g1 = ng; push_next(ns); ++div_cnt; }
                        }
                    }
                }

                // 2. Ceiling-safe multiples g * m <= L (top 2 small m)
                int mul_cnt = 0;
                for (std::size_t ki = 0; ki < std::min<std::size_t>(12, pi.K_small.size()) && mul_cnt < 2; ++ki) {
                    uint64_t m = pi.K_small[ki];
                    if (m >= 2ULL && m <= 16ULL && static_cast<u128>(g) * static_cast<u128>(m) <= L) {
                        BeamState ns = st;
                        if (ns.push_open(g)) { ns.g1 = g * m; push_next(ns); ++mul_cnt; }
                    }
                }

                // 3. Nearest in K and nearest in S1
                uint64_t nbrs[6];
                int nk = pi.nearest_in_K(g, nbrs, 1);
                for (int i = 0; i < nk; ++i) {
                    uint64_t ng = (g > nbrs[i]) ? (g - nbrs[i]) : (nbrs[i] - g);
                    if (ng > 0ULL && ng < g && !(opts.strict_tabu && is_tabu_val(ng))) {
                        BeamState ns = st;
                        if (ns.push_open(g)) { ns.g1 = ng; push_next(ns); }
                    }
                }
                if (static_cast<int>(st.ops) + 3 <= limit_cost) {
                    int ns1 = pi.nearest_in_S1(g, nbrs, 1);
                    for (int i = 0; i < ns1; ++i) {
                        uint64_t u = nbrs[i];
                        if (opts.strict_tabu && is_tabu_val(u)) continue;
                        uint64_t ng = (g > u) ? (g - u) : (u - g);
                        if (ng > 0ULL && ng < g) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_solved(u)) { ns.g1 = ng; push_next(ns); }
                        }
                    }
                }

                // 4. Compact divmod splits around sqrt(g) & largest d < g (up to 12 divisors!)
                uint64_t divs[14];
                int ndiv = 0;
                if (!pi.K_sorted.empty()) {
                    uint64_t sqg = isqrt_u64(g);
                    auto it = std::lower_bound(pi.K_sorted.begin(), pi.K_sorted.end(), sqg);
                    int pos = static_cast<int>(it - pi.K_sorted.begin());
                    int nK = static_cast<int>(pi.K_sorted.size());
                    for (int off = -4; off <= 4 && ndiv < 10; ++off) {
                        int idx = pos + off;
                        if (idx >= 0 && idx < nK) {
                            uint64_t d = pi.K_sorted[static_cast<std::size_t>(idx)];
                            if (d >= 2ULL && d < g) divs[ndiv++] = d;
                        }
                    }
                    auto itg = std::lower_bound(pi.K_sorted.begin(), pi.K_sorted.end(), g);
                    int pg = static_cast<int>(itg - pi.K_sorted.begin());
                    for (int off = -4; off < 0 && ndiv < 14; ++off) {
                        int idx = pg + off;
                        if (idx >= 0 && idx < nK) {
                            uint64_t d = pi.K_sorted[static_cast<std::size_t>(idx)];
                            if (d >= 2ULL && d < g) divs[ndiv++] = d;
                        }
                    }
                }

                for (int di = 0; di < ndiv; ++di) {
                    uint64_t d = divs[di];
                    uint64_t q0 = g / d;
                    uint64_t p0 = q0 * d;
                    uint64_t r0 = g - p0;

                    if (static_cast<int>(st.ops) + 4 <= limit_cost) {
                        int nb = pi.nearest_in_S1(q0, nbrs, 1);
                        for (int i = 0; i < nb; ++i) {
                            uint64_t b = nbrs[i];
                            if (opts.strict_tabu && is_tabu_val(b)) continue;
                            u128 p128 = static_cast<u128>(b) * static_cast<u128>(d);
                            if (p128 > L) continue;
                            uint64_t p = static_cast<uint64_t>(p128);
                            if (p == g) continue;
                            uint64_t r = (g > p) ? (g - p) : (p - g);
                            if (r < (g >> 2)) {
                                BeamState ns = st;
                                if (ns.push_open(g) && ns.push_solved(b) && ns.push_solved(p)) {
                                    ns.g1 = r; push_next(ns);
                                }
                            }
                        }
                    }

                    auto try_qr = [&](uint64_t q, uint64_t p, uint64_t r) {
                        if (q < 2ULL || r == 0ULL || p > L) return;
                        if (pi.in_K(r)) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_open(p)) { ns.g1 = q; push_next(ns); }
                        } else if (pi.in_S1(r) && static_cast<int>(st.ops) + 4 <= limit_cost) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_open(p) && ns.push_solved(r)) { ns.g1 = q; push_next(ns); }
                        } else if (pi.in_K(q)) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_solved(p)) { ns.g1 = r; push_next(ns); }
                        } else if (pi.in_S1(q) && static_cast<int>(st.ops) + 4 <= limit_cost) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_solved(p) && ns.push_solved(q)) { ns.g1 = r; push_next(ns); }
                        } else if (d >= 16ULL && q < g && r < d &&
                                   static_cast<int>(st.ops) + 4 <= limit_cost) {
                            BeamState ns = st;
                            if (ns.push_open(g) && ns.push_open(p)) { ns.g1 = q; ns.g2 = r; push_next(ns); }
                        }
                    };
                    try_qr(q0, p0, r0);
                    uint64_t q1 = q0 + 1ULL;
                    if (static_cast<u128>(q1) * static_cast<u128>(d) <= L) {
                        uint64_t p1 = q1 * d;
                        try_qr(q1, p1, p1 - g);
                    }
                }
            }

            if (next_beam.empty()) break;
            std::sort(next_beam.begin(), next_beam.end(), [](const BeamState& a, const BeamState& b) {
                if (a.g1 != b.g1) return a.g1 < b.g1;
                if (a.g2 != b.g2) return a.g2 < b.g2;
                if (a.ops != b.ops) return a.ops < b.ops;
                return a.f < b.f;
            });
            std::vector<BeamState> dedup;
            dedup.reserve(next_beam.size());
            for (const auto& s : next_beam) {
                if (!dedup.empty() && dedup.back().g1 == s.g1 && dedup.back().g2 == s.g2) continue;
                dedup.push_back(s);
            }
            std::sort(dedup.begin(), dedup.end(), [](const BeamState& a, const BeamState& b) {
                return a.f < b.f;
            });
            if (static_cast<int>(dedup.size()) > W) dedup.resize(static_cast<std::size_t>(W));
            beam = std::move(dedup);
        }
    }

    return finalize_return();
}

// ============================================================================
// Joint Hub Discovery & Zero-Copy Multi-Target Cone Rebuilder
// ============================================================================

inline std::vector<uint64_t> collect_b1_backward(const PoolIndex& pi, uint64_t T) {
    const uint64_t L = pi.value_limit;
    std::vector<uint64_t> out;
    out.reserve(pi.K_sorted.size() * 3 + 8);
    if ((T & 1ULL) == 0ULL) out.push_back(T >> 1);
    if (T >= 4ULL) {
        uint64_t sq = isqrt_u64(T);
        if (sq * sq == T) out.push_back(sq);
    }
    const uint64_t max_mul_w = L / T;
    const int tz_T = std::countr_zero(T);
    pi.for_each_K([&](uint64_t w) {
        if (T > w) out.push_back(T - w);
        if (T <= L - w) out.push_back(T + w);
        if (w > T) out.push_back(w - T);
        if (w >= 2ULL && w <= (T >> 1) && std::countr_zero(w) <= tz_T && (T % w) == 0ULL) {
            out.push_back(T / w);
        }
        if (w >= (T << 1) && T <= (L >> 1) && tz_T <= std::countr_zero(w) && (w % T) == 0ULL) {
            out.push_back(w / T);
        }
        if (w >= 2ULL && w <= max_mul_w) out.push_back(T * w);
    });
    std::sort(out.begin(), out.end());
    out.erase(std::unique(out.begin(), out.end()), out.end());
    return out;
}

inline std::vector<uint64_t> discover_joint_hubs(
    const PoolIndex& pi,
    const std::vector<uint64_t>& D,
    int max_hubs = 8) {
    const uint64_t L = pi.value_limit;
    std::unordered_map<uint64_t, double> scores;
    scores.reserve(192);

    auto bump = [&](uint64_t h, double sc) {
        if (h < 2ULL || h > L || pi.in_K(h)) return;
        double bonus = pi.in_S1(h) ? 5.0 : 0.0;
        scores[h] += sc + bonus;
    };

    // 1. Exact B1 bridge intersections across targets in D!
    if (D.size() >= 2 && D.size() <= 6) {
        std::unordered_map<uint64_t, int> b1_cnt;
        b1_cnt.reserve(D.size() * pi.K_sorted.size() * 2);
        for (uint64_t t : D) {
            auto b1 = collect_b1_backward(pi, t);
            for (uint64_t g : b1) {
                if (!pi.in_K(g)) b1_cnt[g]++;
            }
        }
        for (const auto& [g, cnt] : b1_cnt) {
            if (cnt >= 2) bump(g, 12.0 * static_cast<double>(cnt));
        }
    }

    // 2. Pairwise GCDs, small-shift GCDs, differences, midpoints, CF convergents
    const std::size_t m = D.size();
    for (std::size_t i = 0; i < m; ++i) {
        for (std::size_t j = i + 1; j < m; ++j) {
            uint64_t a = D[i], b = D[j];
            if (a < b) std::swap(a, b);
            if (a - b >= 2ULL) bump(a - b, 3.0);
            if (((a ^ b) & 1ULL) == 0ULL && a <= L - b) bump((a + b) >> 1, 2.0);
            uint64_t g = gcd_u64(a, b);
            if (g >= 4ULL) bump(g, 6.0 + 0.2 * std::log2(static_cast<double>(g)));

            for (int s1 = -1; s1 <= 1; ++s1) {
                for (int s2 = -1; s2 <= 1; ++s2) {
                    if (s1 == 0 && s2 == 0) continue;
                    if ((s1 < 0 && a <= 1ULL) || (s2 < 0 && b <= 1ULL)) continue;
                    uint64_t a2 = a + static_cast<uint64_t>(s1);
                    uint64_t b2 = b + static_cast<uint64_t>(s2);
                    if (a2 > L || b2 > L) continue;
                    uint64_t gs = gcd_u64(a2, b2);
                    if (gs >= 32ULL) bump(gs, 5.0 + 0.15 * std::log2(static_cast<double>(gs)));
                }
            }

            // Continued-fraction convergents of a / b
            uint64_t num = a, den = b;
            uint64_t p0 = 0, p1 = 1, q0 = 1, q1 = 0;
            for (int step = 0; step < 10 && den > 0ULL; ++step) {
                uint64_t quo = num / den;
                uint64_t rem = num % den;
                u128 p2 = static_cast<u128>(quo) * p1 + p0;
                u128 q2 = static_cast<u128>(quo) * q1 + q0;
                if (q2 > 2048 || p2 > 32768) break;
                p0 = p1; p1 = static_cast<uint64_t>(p2);
                q0 = q1; q1 = static_cast<uint64_t>(q2);
                num = den; den = rem;
                if (q1 >= 1ULL && p1 >= 1ULL) {
                    uint64_t d_est = (b + (q1 >> 1)) / q1;
                    if (d_est >= 16ULL && d_est <= L) {
                        uint64_t ra = (a > p1 * d_est) ? (a - p1 * d_est) : (p1 * d_est - a);
                        uint64_t rb = (b > q1 * d_est) ? (b - q1 * d_est) : (q1 * d_est - b);
                        if (ra < (d_est >> 3) && rb < (d_est >> 3)) bump(d_est, 7.0);
                    }
                }
            }
        }
    }

    // 3. Shared quotients across D over u in K
    for (uint64_t u : pi.K_sorted) {
        if (u < 4ULL) continue;
        for (std::size_t i = 0; i < m; ++i) {
            uint64_t qi = D[i] / u;
            if (qi < 2ULL) continue;
            for (std::size_t j = i + 1; j < m; ++j) {
                uint64_t qj = D[j] / u;
                if (qi == qj || (qi + 1ULL == qj) || (qj + 1ULL == qi)) {
                    bump(qi, 5.0);
                    if (static_cast<u128>(qi) * static_cast<u128>(u) <= L) bump(qi * u, 5.5);
                }
            }
        }
    }

    std::vector<std::pair<double, uint64_t>> ranked;
    ranked.reserve(scores.size());
    for (const auto& [h, sc] : scores) ranked.push_back({sc, h});
    std::sort(ranked.begin(), ranked.end(), [](const auto& x, const auto& y) {
        return x.first > y.first;
    });

    std::vector<uint64_t> out;
    out.reserve(static_cast<std::size_t>(max_hubs));
    for (std::size_t i = 0; i < ranked.size() && static_cast<int>(out.size()) < max_hubs; ++i) {
        out.push_back(ranked[i].second);
    }
    return out;
}

struct MultiRebuildResult {
    bool ok = false;
    std::vector<uint64_t> added;
    int tabu_hits = 0;
    int cost() const noexcept { return static_cast<int>(added.size()); }
};

// Zero-copy joint multi-target rebuilder over pi_base!
inline MultiRebuildResult rebuild_multi_targets(
    const PuzzleContext& ctx,
    const std::vector<uint64_t>& K,
    const std::vector<uint64_t>& D,
    int max_total_ops,
    const StampedU64Map* tabu,
    bool strict_tabu,
    FastRng& rng,
    PoolIndex& pi_base,
    bool rebuild_pi_base = true,
    bool allow_joint_hubs = true,
    int beam_width = 14,
    bool enable_beam = true,
    bool enable_d2_mitm = true,
    bool enable_d2_local = true) {
    MultiRebuildResult best;
    if (D.empty()) {
        best.ok = true;
        return best;
    }

    if (rebuild_pi_base) {
        pi_base.build(ctx, K, D);
    } else {
        pi_base.clear_overlay();
    }
    if (enable_d2_local && max_total_ops >= 2) {
        pi_base.ensure_d2_local(nullptr, 16384);
    } else if (!enable_d2_local) {
        pi_base.clear_d2_local();
    }

    // Single-target fast path
    if (D.size() == 1) {
        RebuildOptions ro;
        ro.max_cost = max_total_ops;
        ro.strict_tabu = strict_tabu;
        ro.full_layer3b = (max_total_ops <= 3);
        ro.enable_layer4 = (max_total_ops >= 4);
        ro.enable_d2_mitm = enable_d2_mitm && (max_total_ops >= 4);
        ro.enable_d2_local = enable_d2_local;
        ro.enable_beam = enable_beam && (max_total_ops >= 5);
        ro.beam_width = beam_width;
        ro.max_returned = 8;
        auto cands = rebuild_single_target(pi_base, D[0], ro, tabu, rng);
        if (!cands.empty()) {
            best.ok = true;
            best.added = std::move(cands[0].added);
            best.tabu_hits = cands[0].tabu_hits;
        }
        return best;
    }

    // Zero-copy sequential rebuild using pi_base's O(1)-clear overlay!
    auto eval_sequence = [&](const std::vector<uint64_t>& order,
                             const std::vector<uint64_t>& seed_vals,
                             int cur_budget) -> MultiRebuildResult {
        MultiRebuildResult res;
        if (static_cast<int>(seed_vals.size()) > cur_budget) return res;

        pi_base.clear_overlay();
        std::vector<uint64_t> total_added;
        total_added.reserve(static_cast<std::size_t>(cur_budget) + 4);
        int th = 0;

        auto push_batch = [&](const std::vector<uint64_t>& vals) {
            std::vector<uint64_t> fresh;
            for (uint64_t v : vals) {
                if (!pi_base.in_K(v)) {
                    fresh.push_back(v);
                    total_added.push_back(v);
                    if (tabu != nullptr && !ctx.is_target(v) && tabu->contains(v)) ++th;
                }
            }
            if (!fresh.empty()) pi_base.add_overlay_values(fresh);
        };

        if (!seed_vals.empty()) push_batch(seed_vals);

        const int m = static_cast<int>(order.size());
        for (int idx = 0; idx < m; ++idx) {
            uint64_t t = order[static_cast<std::size_t>(idx)];
            if (pi_base.in_K(t)) continue;
            int rem_targets = m - idx - 1;
            int rem_budget = cur_budget - static_cast<int>(total_added.size()) - rem_targets;
            if (rem_budget < 1) { pi_base.clear_overlay(); return res; }

            RebuildOptions ro;
            ro.max_cost = std::min(rem_budget, 8);
            ro.strict_tabu = strict_tabu;
            ro.full_layer3b = false;
            ro.enable_layer4 = (ro.max_cost >= 4);
            // Keep multi-target moves blazing fast (~5-10x throughput): run deep D2 MITM on m==1 or compact pools!
            ro.enable_d2_mitm = enable_d2_mitm && (ro.max_cost >= 4) && (m == 1 || pi_base.K_sorted.size() <= 160);
            ro.enable_d2_local = enable_d2_local;
            ro.enable_beam = enable_beam && (ro.max_cost >= 5) && (m <= 3);
            ro.beam_width = std::max(10, beam_width - 2);
            ro.max_returned = 4;

            auto cands = rebuild_single_target(pi_base, t, ro, tabu, rng);
            if (cands.empty()) { pi_base.clear_overlay(); return res; }

            std::size_t pick = 0;
            if (cands.size() > 1 && idx + 1 < m) {
                int best_help = -1;
                int c0 = cands[0].cost();
                for (std::size_t ci = 0; ci < cands.size() && cands[ci].cost() == c0; ++ci) {
                    int help = 0;
                    for (uint64_t hv : cands[ci].added) {
                        for (int j = idx + 1; j < m; ++j) {
                            uint64_t tj = order[static_cast<std::size_t>(j)];
                            if (hv >= 2ULL && (tj % hv) == 0ULL) help += 3;
                            uint64_t diff = (tj > hv) ? (tj - hv) : (hv - tj);
                            if (pi_base.in_K(diff) || pi_base.in_S1(diff)) help += 4;
                        }
                    }
                    if (help > best_help) { best_help = help; pick = ci; }
                }
            }
            push_batch(cands[pick].added);
            if (static_cast<int>(total_added.size()) > cur_budget) { pi_base.clear_overlay(); return res; }
        }

        pi_base.clear_overlay();
        res.ok = true;
        res.added = std::move(total_added);
        res.tabu_hits = th;
        return res;
    };

    int budget = max_total_ops;
    auto consider = [&](MultiRebuildResult&& cand) {
        if (!cand.ok) return;
        if (!best.ok || cand.cost() < best.cost() ||
            (cand.cost() == best.cost() && cand.tabu_hits < best.tabu_hits) ||
            (cand.cost() == best.cost() && cand.tabu_hits == best.tabu_hits && rng.next_int(3) == 0)) {
            best = std::move(cand);
            budget = std::min(budget, best.cost());
        }
    };

    std::vector<uint64_t> ord_asc = D;
    std::sort(ord_asc.begin(), ord_asc.end());
    consider(eval_sequence(ord_asc, {}, budget));

    if (D.size() >= 2) {
        std::vector<uint64_t> ord_desc = ord_asc;
        std::reverse(ord_desc.begin(), ord_desc.end());
        consider(eval_sequence(ord_desc, {}, budget));
    }

    // Strategy B: Joint Hub Injection (zero-copy via overlay!)
    if (allow_joint_hubs && D.size() >= 2 && D.size() <= 4) {
        auto hubs = discover_joint_hubs(pi_base, D, 6);
        int tested_hubs = 0;
        for (uint64_t h : hubs) {
            if (tested_hubs >= 3) break;
            if (strict_tabu && tabu != nullptr && tabu->contains(h)) continue;

            RebuildOptions hro;
            hro.max_cost = 2;
            hro.strict_tabu = strict_tabu;
            hro.enable_layer3b = false;
            hro.enable_layer4 = false;
            hro.enable_beam = false;
            hro.max_returned = 1;
            auto hc = rebuild_single_target(pi_base, h, hro, tabu, rng);
            if (hc.empty()) continue;

            ++tested_hubs;
            consider(eval_sequence(ord_asc, hc[0].added, budget));
        }
    }

    pi_base.clear_overlay();
    return best;
}

// ============================================================================
// Shared-Core Depth-2 Two-Pointer & Quotient-Nudge Index (Built ONCE per sweep/seed!)
// Covers K_core (cost 0), S1(K_core) (cost 1), and D2(K_core) (cost 2) in one
// L3-resident sorted array + Bloom filter (~40-90 ms build, ~10-25 ms/target query).
// Unlocks 5-to-10 op formulas:
//   - T = D2_a +- D2_b (cost <= 5)
//   - T = D2_a * D2_b +- {0, K, S1, D2} (cost <= 8)
//   - T = (D2_a +- K | D2_a * K) * D2_b +- {K, S1} (cost <= 8)
//   - T = D2_a * D2_b +- (D2_c +- K | D2_c * K | S1*S1 +- K | D2_c +- S1) (cost <= 10)
// All intermediates strictly verified with __uint128_t <= value_limit!
// ============================================================================

struct SharedCoreD2Index {
    struct Entry {
        uint64_t val = 0;
        uint32_t u_idx = UINT32_MAX;  // index into S1 if cost == 2, else UINT32_MAX
        uint8_t cost = 0;             // 0=K_core, 1=S1, 2=D2
    };

    struct Bloom {
        std::vector<uint64_t> bits;
        uint64_t mask = 0;
        void init(std::size_t n_bits_pow2) {
            bits.assign(n_bits_pow2 >> 6, 0ULL);
            mask = n_bits_pow2 - 1ULL;
        }
        static inline uint64_t h1(uint64_t x) noexcept {
            x ^= x >> 30;
            x *= 0xbf58476d1ce4e5b9ULL;
            x ^= x >> 27;
            x *= 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
        static inline uint64_t h2(uint64_t x) noexcept {
            x += 0x9e3779b97f4a7c15ULL;
            x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
            x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
            return x ^ (x >> 31);
        }
        inline void add(uint64_t x) noexcept {
            uint64_t a = h1(x) & mask;
            uint64_t b = h2(x) & mask;
            bits[a >> 6] |= (1ULL << (a & 63ULL));
            bits[b >> 6] |= (1ULL << (b & 63ULL));
        }
        inline bool maybe(uint64_t x) const noexcept {
            uint64_t a = h1(x) & mask;
            if ((bits[a >> 6] & (1ULL << (a & 63ULL))) == 0ULL) return false;
            uint64_t b = h2(x) & mask;
            return (bits[b >> 6] & (1ULL << (b & 63ULL))) != 0ULL;
        }
    };

    uint64_t value_limit = 0;
    std::vector<uint64_t> K;
    std::vector<uint64_t> S1;
    StampedU64Set Kset;
    StampedU64Set S1set;
    std::vector<Entry> D2;
    Bloom bloom;

    void build(const PuzzleContext& ctx,
               const std::vector<uint64_t>& core_vals,
               std::size_t max_s1_expand = 2400) {
        value_limit = ctx.value_limit;
        const uint64_t L = value_limit;

        K = core_vals;
        std::sort(K.begin(), K.end());
        K.erase(std::unique(K.begin(), K.end()), K.end());

        Kset.init(K.size() * 2 + 16);
        for (uint64_t v : K) Kset.insert(v);

        S1set.init(std::max<std::size_t>(4096, K.size() * K.size()));
        S1.clear();
        S1.reserve(std::min<std::size_t>(16384, K.size() * K.size() + 32));
        auto add_s1 = [&](uint64_t v) {
            if (v >= 1ULL && v <= L && !Kset.contains(v) && S1set.insert(v)) {
                S1.push_back(v);
            }
        };
        if (ctx.has_starts && !Kset.contains(1ULL)) add_s1(1ULL);
        for (std::size_t i = 0; i < K.size(); ++i) {
            uint64_t a = K[i];
            if (a <= L - a) add_s1(a + a);
            if (static_cast<u128>(a) * static_cast<u128>(a) <= L) add_s1(a * a);
            for (std::size_t j = i + 1; j < K.size(); ++j) {
                uint64_t b = K[j];
                if (a <= L - b) add_s1(a + b);
                add_s1(b - a);
                if (static_cast<u128>(a) * static_cast<u128>(b) <= L) add_s1(a * b);
                if (a > 1ULL && a <= (b >> 1) &&
                    std::countr_zero(a) <= std::countr_zero(b) && (b % a) == 0ULL) {
                    add_s1(b / a);
                }
            }
        }
        std::sort(S1.begin(), S1.end());

        D2.clear();
        const std::size_t n_s1_use = std::min(S1.size(), max_s1_expand);
        D2.reserve(n_s1_use * K.size() * 3 + S1.size() + K.size() + 64);
        for (uint64_t v : K) D2.push_back(Entry{v, UINT32_MAX, 0});
        for (uint32_t i = 0; i < static_cast<uint32_t>(S1.size()); ++i) {
            D2.push_back(Entry{S1[i], UINT32_MAX, 1});
        }
        const std::size_t s1_step = std::max<std::size_t>(1, S1.size() / std::max<std::size_t>(1, max_s1_expand));
        for (std::size_t ui = 0; ui < S1.size(); ui += s1_step) {
            const uint64_t u = S1[ui];
            const uint32_t u32 = static_cast<uint32_t>(ui);
            if (u <= L - u) D2.push_back(Entry{u + u, u32, 2});
            if (static_cast<u128>(u) * static_cast<u128>(u) <= L) D2.push_back(Entry{u * u, u32, 2});
            for (uint64_t w : K) {
                if (u <= L - w) D2.push_back(Entry{u + w, u32, 2});
                if (u > w) D2.push_back(Entry{u - w, u32, 2});
                else if (w > u) D2.push_back(Entry{w - u, u32, 2});
                if (static_cast<u128>(u) * static_cast<u128>(w) <= L) D2.push_back(Entry{u * w, u32, 2});
                if (w > 1ULL && w <= (u >> 1) &&
                    std::countr_zero(w) <= std::countr_zero(u) && (u % w) == 0ULL) {
                    D2.push_back(Entry{u / w, u32, 2});
                }
            }
        }
        std::sort(D2.begin(), D2.end(), [](const Entry& a, const Entry& b) {
            if (a.val != b.val) return a.val < b.val;
            return a.cost < b.cost;
        });
        std::size_t wr = 0;
        for (std::size_t i = 0; i < D2.size(); ++i) {
            if (wr == 0 || D2[i].val != D2[wr - 1].val) D2[wr++] = D2[i];
        }
        D2.resize(wr);

        bloom.init((D2.size() > 260000) ? (1ULL << 25) : (1ULL << 24));
        for (const auto& e : D2) bloom.add(e.val);
    }

    inline const Entry* find_entry(uint64_t v) const noexcept {
        if (v == 0ULL || v > value_limit) return nullptr;
        if (!bloom.maybe(v)) return nullptr;
        auto it = std::lower_bound(D2.begin(), D2.end(), v,
                                   [](const Entry& e, uint64_t x) { return e.val < x; });
        if (it != D2.end() && it->val == v) return &(*it);
        return nullptr;
    }

    // Solve target T within <= max_cost added ops over K_core, emitting exact witness values in out_added!
    bool solve_target(uint64_t T,
                      int max_cost,
                      std::vector<uint64_t>& out_added,
                      bool enable_quotient_nudge = true,
                      bool enable_mixed_radix = true) const {
        out_added.clear();
        if (T == 0ULL || T > value_limit || max_cost < 1 || D2.empty()) return false;
        const uint64_t L = value_limit;

        int best_c = max_cost + 1;
        std::vector<uint64_t> best_vals;

        auto push_entry_vals = [&](const Entry* e, std::vector<uint64_t>& dst) {
            if (!e || e->cost == 0) return;
            if (e->cost == 2 && e->u_idx != UINT32_MAX) dst.push_back(S1[e->u_idx]);
            dst.push_back(e->val);
        };

        auto commit_vals = [&](const std::vector<uint64_t>& raw) {
            std::vector<uint64_t> clean;
            clean.reserve(raw.size());
            for (uint64_t v : raw) {
                if (v == 0ULL || v > L) return;
                if (Kset.contains(v)) continue;
                bool dup = false;
                for (uint64_t e : clean) if (e == v) { dup = true; break; }
                if (!dup) clean.push_back(v);
            }
            int c = static_cast<int>(clean.size());
            if (c > 0 && c < best_c) {
                best_c = c;
                best_vals = std::move(clean);
            }
        };

        // 0. Direct lookup in K / S1 / D2
        if (const Entry* et = find_entry(T)) {
            if (et->cost == 0) return true;
            std::vector<uint64_t> v;
            push_entry_vals(et, v);
            commit_vals(v);
            if (best_c <= 2) {
                out_added = std::move(best_vals);
                return true;
            }
        }

        // 1. Two-pointer D2 +- D2 (cost <= 5!)
        if (best_c > 3 && D2.size() >= 2) {
            // Addition: D2[lo] + D2[hi] = T
            std::size_t lo = 0, hi = D2.size() - 1;
            while (lo <= hi) {
                u128 s = static_cast<u128>(D2[lo].val) + static_cast<u128>(D2[hi].val);
                if (s == static_cast<u128>(T)) {
                    std::vector<uint64_t> v;
                    push_entry_vals(&D2[lo], v);
                    push_entry_vals(&D2[hi], v);
                    v.push_back(T);
                    commit_vals(v);
                    ++lo;
                    if (hi > 0) --hi;
                } else if (s < static_cast<u128>(T)) {
                    ++lo;
                } else {
                    if (hi == 0) break;
                    --hi;
                }
            }
            // Subtraction: D2[hi] - D2[lo] = T
            if (best_c > 3 && D2.back().val > T) {
                auto it_hi = std::upper_bound(D2.begin(), D2.end(), T,
                                              [](uint64_t x, const Entry& e) { return x < e.val; });
                std::size_t h = static_cast<std::size_t>(it_hi - D2.begin());
                std::size_t l = 0;
                while (h < D2.size() && l < h) {
                    uint64_t diff = D2[h].val - D2[l].val;
                    if (diff == T) {
                        std::vector<uint64_t> v;
                        push_entry_vals(&D2[l], v);
                        push_entry_vals(&D2[h], v);
                        v.push_back(T);
                        commit_vals(v);
                        ++l; ++h;
                    } else if (diff > T) {
                        ++l;
                    } else {
                        ++h;
                    }
                }
            }
        }
        if (best_c <= 4) {
            out_added = std::move(best_vals);
            return true;
        }

        // 2. Two-pointer D2 * D2 +- r (exact K/S1/D2 closure + top-24 tightest residues!)
        struct RemCand {
            uint64_t r = 0;
            uint64_t p = 0;
            uint32_t ia = 0;
            uint32_t ib = 0;
            int bc = 0;
        };
        std::array<RemCand, 24> top_r{};
        int n_top = 0;
        uint64_t worst_r = T >> 3;

        {
            const uint64_t sqT = isqrt_u64(T);
            auto eval_pair = [&](std::size_t ia, std::size_t ib) {
                const Entry& ea = D2[ia];
                const Entry& eb = D2[ib];
                if (ea.val < 2ULL || eb.val < 2ULL) return;
                u128 p128 = static_cast<u128>(ea.val) * static_cast<u128>(eb.val);
                if (p128 > L) return;
                uint64_t p = static_cast<uint64_t>(p128);
                int shared = (ea.cost == 2 && eb.cost == 2 && ea.u_idx == eb.u_idx) ? 1 : 0;
                int bc = static_cast<int>(ea.cost) + static_cast<int>(eb.cost) - shared;
                if (p == T) {
                    if (bc + 1 < best_c) {
                        std::vector<uint64_t> v;
                        push_entry_vals(&ea, v);
                        push_entry_vals(&eb, v);
                        v.push_back(T);
                        commit_vals(v);
                    }
                    return;
                }
                uint64_t r = (T > p) ? (T - p) : (p - T);
                if (bc + 2 < best_c) {
                    if (const Entry* er = find_entry(r)) {
                        if (bc + 2 + static_cast<int>(er->cost) < best_c) {
                            std::vector<uint64_t> v;
                            push_entry_vals(&ea, v);
                            push_entry_vals(&eb, v);
                            v.push_back(p);
                            push_entry_vals(er, v);
                            v.push_back(T);
                            commit_vals(v);
                            return;
                        }
                    }
                }
                if (r < worst_r && bc + 5 < best_c) {
                    if (n_top < 24) {
                        top_r[static_cast<std::size_t>(n_top++)] = RemCand{r, p, static_cast<uint32_t>(ia), static_cast<uint32_t>(ib), bc};
                        if (n_top == 24) {
                            worst_r = 0;
                            for (int k = 0; k < 24; ++k) if (top_r[k].r > worst_r) worst_r = top_r[k].r;
                        }
                    } else {
                        int mxi = 0;
                        for (int k = 1; k < 24; ++k) if (top_r[k].r > top_r[mxi].r) mxi = k;
                        top_r[static_cast<std::size_t>(mxi)] = RemCand{r, p, static_cast<uint32_t>(ia), static_cast<uint32_t>(ib), bc};
                        worst_r = 0;
                        for (int k = 0; k < 24; ++k) if (top_r[k].r > worst_r) worst_r = top_r[k].r;
                    }
                }
            };

            std::size_t i = 0;
            std::size_t j = D2.size() - 1;
            while (i <= j && D2[i].val <= sqT + 1ULL) {
                u128 p128 = static_cast<u128>(D2[i].val) * static_cast<u128>(D2[j].val);
                if (p128 == static_cast<u128>(T)) {
                    eval_pair(i, j);
                    ++i;
                    if (j > 0) --j;
                } else if (p128 < static_cast<u128>(T)) {
                    eval_pair(i, j);
                    if (j + 1 < D2.size()) eval_pair(i, j + 1);
                    ++i;
                } else {
                    if (p128 <= L) eval_pair(i, j);
                    if (j > 0 && static_cast<u128>(D2[i].val) * static_cast<u128>(D2[j - 1].val) < static_cast<u128>(T)) {
                        eval_pair(i, j - 1);
                    }
                    if (j == 0) break;
                    --j;
                }
            }
        }

        // 3. Productive-Band Quotient-Nudge: T = q * d +- r (d in D2 near sqrt(T), r in K u S1, q in D2 / D2+-K / D2*K)
        if (enable_quotient_nudge && best_c > 5 && T >= 65536ULL) {
            const uint64_t sqT = isqrt_u64(T);
            const uint64_t d_lo = std::max<uint64_t>(4ULL, sqT >> 6);
            const uint64_t d_hi = std::min<uint64_t>(T >> 2, (sqT <= (L >> 6)) ? (sqT << 6) : L);
            auto it_lo = std::lower_bound(D2.begin(), D2.end(), d_lo,
                                          [](const Entry& e, uint64_t x) { return e.val < x; });
            auto it_hi = std::upper_bound(D2.begin(), D2.end(), d_hi,
                                          [](uint64_t x, const Entry& e) { return x < e.val; });
            const std::size_t idx_lo = static_cast<std::size_t>(it_lo - D2.begin());
            const std::size_t idx_hi = static_cast<std::size_t>(it_hi - D2.begin());
            const std::size_t band_len = (idx_hi > idx_lo) ? (idx_hi - idx_lo) : 0;
            const std::size_t step = std::max<std::size_t>(1, band_len / 20000);

            for (std::size_t di = idx_lo; di < idx_hi; di += step) {
                const Entry& ed = D2[di];
                const uint64_t d = ed.val;
                if (static_cast<int>(ed.cost) + 4 >= best_c) continue;
                const uint64_t q0 = T / d;
                const uint64_t p0 = q0 * d;
                const uint64_t r0 = T - p0;

                auto test_qr = [&](uint64_t qv, uint64_t pv, uint64_t rv) {
                    if (qv < 2ULL || rv == 0ULL || pv > L) return;
                    const bool r_in_K = Kset.contains(rv);
                    const bool r_in_S1 = (!r_in_K) && S1set.contains(rv);
                    if (!r_in_K && !r_in_S1) return;
                    const int rc = r_in_K ? 0 : 1;
                    const int base_cost = static_cast<int>(ed.cost) + rc + 2;
                    if (base_cost + 1 >= best_c) return;

                    if (const Entry* eq = find_entry(qv)) {
                        if (base_cost + static_cast<int>(eq->cost) < best_c) {
                            std::vector<uint64_t> v;
                            push_entry_vals(&ed, v);
                            push_entry_vals(eq, v);
                            v.push_back(pv);
                            if (r_in_S1) v.push_back(rv);
                            v.push_back(T);
                            commit_vals(v);
                            return;
                        }
                    }
                    if (base_cost + 3 >= best_c) return;
                    for (uint64_t w : K) {
                        const Entry* eq2 = nullptr;
                        if (qv > w) eq2 = find_entry(qv - w);
                        if (!eq2 && qv <= L - w) eq2 = find_entry(qv + w);
                        if (!eq2 && w > qv) eq2 = find_entry(w - qv);
                        if (!eq2 && w > 1ULL && (qv % w) == 0ULL) eq2 = find_entry(qv / w);
                        if (eq2 && base_cost + 1 + static_cast<int>(eq2->cost) < best_c) {
                            std::vector<uint64_t> v;
                            push_entry_vals(&ed, v);
                            push_entry_vals(eq2, v);
                            v.push_back(qv);
                            v.push_back(pv);
                            if (r_in_S1) v.push_back(rv);
                            v.push_back(T);
                            commit_vals(v);
                            return;
                        }
                    }
                };
                test_qr(q0, p0, r0);
                const uint64_t q1 = q0 + 1ULL;
                if (static_cast<u128>(q1) * static_cast<u128>(d) <= L) {
                    const uint64_t p1 = q1 * d;
                    test_qr(q1, p1, p1 - T);
                }
            }
        }

        // 4. Close top-24 tightest D2*D2 residues via D2 +- K, D2 * K, S1 * S1 +- {0, K}, and D2 +- S1!
        for (int k = 0; k < n_top; ++k) {
            const auto& rc = top_r[static_cast<std::size_t>(k)];
            if (rc.bc + 5 >= best_c) continue;
            const Entry& ea = D2[rc.ia];
            const Entry& eb = D2[rc.ib];
            const uint64_t r = rc.r;

            auto emit_with_rem = [&](std::initializer_list<uint64_t> r_extra, const Entry* er_base) {
                std::vector<uint64_t> v;
                push_entry_vals(&ea, v);
                push_entry_vals(&eb, v);
                v.push_back(rc.p);
                push_entry_vals(er_base, v);
                for (uint64_t x : r_extra) v.push_back(x);
                v.push_back(T);
                commit_vals(v);
            };

            // Cost-3 residue: r = D2 +- K or D2 * K (total = bc + 5)
            for (uint64_t w : K) {
                if (rc.bc + 5 >= best_c) break;
                const Entry* er = nullptr;
                if (r > w) er = find_entry(r - w);
                if (!er && r <= L - w) er = find_entry(r + w);
                if (!er && w > r) er = find_entry(w - r);
                if (!er && w > 1ULL && (r % w) == 0ULL) er = find_entry(r / w);
                if (er) {
                    emit_with_rem({r}, er);
                }
            }

            // Cost-3/4 residue: r = S1_a * S1_b +- {0, K}
            if (rc.bc + 5 < best_c && !S1.empty()) {
                std::size_t a = 0, b = S1.size() - 1;
                const uint64_t sqr = isqrt_u64(r);
                while (a <= b && S1[a] <= sqr + 1ULL) {
                    u128 q = static_cast<u128>(S1[a]) * static_cast<u128>(S1[b]);
                    if (q == static_cast<u128>(r)) {
                        emit_with_rem({S1[a], S1[b], r}, nullptr);
                        break;
                    }
                    if (q <= L && rc.bc + 6 < best_c) {
                        uint64_t q64 = static_cast<uint64_t>(q);
                        uint64_t rr = (r > q64) ? (r - q64) : (q64 - r);
                        if (Kset.contains(rr)) {
                            emit_with_rem({S1[a], S1[b], q64, r}, nullptr);
                            break;
                        }
                    }
                    if (q < static_cast<u128>(r)) ++a;
                    else { if (b == 0) break; --b; }
                }
            }

            // Cost-4 residue: r = D2 +- S1 (total = bc + 6)
            if (rc.bc + 6 < best_c) {
                for (uint64_t s : S1) {
                    if (s > r * 2ULL) break;
                    if (r > s) {
                        if (const Entry* er = find_entry(r - s)) {
                            emit_with_rem({s, r}, er);
                            break;
                        }
                    }
                    if (r <= L - s) {
                        if (const Entry* er = find_entry(r + s)) {
                            emit_with_rem({s, r}, er);
                            break;
                        }
                    }
                }
            }
        }

        // 5. Mixed-Radix 3-Limb Horner over K_core u S1 (T = (d2 * M1 +- d1) * M2 +- d0)
        // Strictly ceiling-safe (__uint128_t <= L) and uses only 2-3 scratch registers!
        if (enable_mixed_radix && best_c > 5 && T >= 65536ULL) {
            auto check_q2 = [&](uint64_t q2, uint64_t M2, uint64_t p2, uint64_t d0,
                                const Entry* e0, int m2_cost, bool allow_s1_m1) {
                const int d0_cost = (d0 == 0ULL) ? 0 : static_cast<int>(e0->cost);
                const int c_m2_d0 = m2_cost + d0_cost;

                // Option A: 2-limb T = q2 * M2 +- d0
                if (const Entry* eq = find_entry(q2)) {
                    int est = c_m2_d0 + static_cast<int>(eq->cost) + (d0 == 0ULL ? 1 : 2);
                    if (est < best_c) {
                        std::vector<uint64_t> v;
                        if (m2_cost > 0) v.push_back(M2);
                        push_entry_vals(eq, v);
                        if (d0 != 0ULL) {
                            v.push_back(p2);
                            push_entry_vals(e0, v);
                        }
                        v.push_back(T);
                        commit_vals(v);
                    }
                }
                if (c_m2_d0 + 4 >= best_c) return;

                auto try_m1 = [&](uint64_t M1, int m1_cost) {
                    if (M1 < 8ULL || M1 >= q2) return;
                    uint64_t d2_0 = q2 / M1;
                    uint64_t p1_0 = d2_0 * M1;
                    uint64_t d1_0 = q2 - p1_0;
                    auto ev = [&](uint64_t d2, uint64_t p1, uint64_t d1) {
                        if (d2 == 0ULL || p1 > L) return;
                        const Entry* e2 = find_entry(d2);
                        if (!e2) return;
                        int base_c = c_m2_d0 + m1_cost + static_cast<int>(e2->cost) +
                                     (d1 == 0ULL ? 2 : 3) + (d0 == 0ULL ? 0 : 1);
                        if (base_c >= best_c) return;
                        const Entry* e1 = nullptr;
                        if (d1 != 0ULL) {
                            e1 = find_entry(d1);
                            if (!e1 || base_c + static_cast<int>(e1->cost) >= best_c) return;
                        }
                        std::vector<uint64_t> v;
                        if (m1_cost > 0) v.push_back(M1);
                        push_entry_vals(e2, v);
                        if (d1 != 0ULL) {
                            v.push_back(p1);
                            push_entry_vals(e1, v);
                        }
                        v.push_back(q2);
                        if (m2_cost > 0) v.push_back(M2);
                        if (d0 != 0ULL) {
                            v.push_back(p2);
                            push_entry_vals(e0, v);
                        }
                        v.push_back(T);
                        commit_vals(v);
                    };
                    ev(d2_0, p1_0, d1_0);
                    uint64_t d2_1 = d2_0 + 1ULL;
                    if (static_cast<u128>(d2_1) * static_cast<u128>(M1) <= L) {
                        uint64_t p1_1 = d2_1 * M1;
                        ev(d2_1, p1_1, p1_1 - q2);
                    }
                };

                // Option B: M1 in K (0 ops!)
                for (uint64_t M1 : K) try_m1(M1, 0);

                // Option C: M1 in S1 (1 op!) only when c_m2_d0 is small (<= 2) so runtime stays < 5 ms!
                if (allow_s1_m1 && c_m2_d0 + 5 < best_c) {
                    const uint64_t sq = isqrt_u64(q2);
                    const uint64_t m1_lo = std::max<uint64_t>(16ULL, sq >> 4);
                    const uint64_t m1_hi = std::min<uint64_t>(q2 >> 2, (sq <= (L >> 4)) ? (sq << 4) : L);
                    auto it1 = std::lower_bound(S1.begin(), S1.end(), m1_lo);
                    for (; it1 != S1.end() && *it1 <= m1_hi; ++it1) {
                        try_m1(*it1, 1);
                    }
                }
            };

            auto test_M2 = [&](uint64_t M2, int m2_cost) {
                if (M2 < 16ULL || M2 >= T) return;
                uint64_t q0 = T / M2;
                uint64_t p0 = q0 * M2;
                uint64_t d0_0 = T - p0;
                if (d0_0 == 0ULL) {
                    check_q2(q0, M2, p0, 0ULL, nullptr, m2_cost, true);
                } else if (const Entry* e0 = find_entry(d0_0)) {
                    int cb = m2_cost + static_cast<int>(e0->cost);
                    if (cb + 3 < best_c) check_q2(q0, M2, p0, d0_0, e0, m2_cost, cb <= 2);
                }
                uint64_t q1 = q0 + 1ULL;
                if (static_cast<u128>(q1) * static_cast<u128>(M2) <= L) {
                    uint64_t p1 = q1 * M2;
                    uint64_t d0_1 = p1 - T;
                    if (d0_1 > 0ULL) {
                        if (const Entry* e0 = find_entry(d0_1)) {
                            int cb = m2_cost + static_cast<int>(e0->cost);
                            if (cb + 3 < best_c) check_q2(q1, M2, p1, d0_1, e0, m2_cost, cb <= 2);
                        }
                    }
                }
            };

            for (uint64_t M2 : K) test_M2(M2, 0);
            for (uint64_t M2 : S1) {
                if (M2 >= (T >> 3)) break;
                test_M2(M2, 1);
            }
        }

        if (best_c <= max_cost && !best_vals.empty()) {
            out_added = std::move(best_vals);
            return true;
        }
        return false;
    }
};

}  // namespace triwalk
