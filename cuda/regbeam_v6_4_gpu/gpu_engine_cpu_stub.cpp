// Clean-room CPU host stub for cuda/regbeam_v6_4_gpu Gate-1 (zero-GPU) host builds.
// Provides exact D1(K)/D2(K) value tables + Bloom-equivalent membership so all
// host-side LNS/DCE/scheduling logic compiles and runs with g++ only (no nvcc).
// GPU kernels (backward beam, D2/D3 streams, QR MITM, anchor-shift batch) are
// intentional no-ops here; they are fully verified on the real 2xT4 GPU build.

#include "gpu_engine.cuh"

#include <algorithm>
#include <cstdint>
#include <vector>

namespace regbeam_v5 {

struct GpuRegBeamEngine::Impl {
    FlatU64Map bloom;
};

GpuRegBeamEngine::GpuRegBeamEngine(int gpu_id, int bloom_mb)
    : impl_(new Impl()) {
    gpu_id_ = gpu_id;
    bloom_mb_ = bloom_mb;
    bloom_blocks_ = 0;
    value_limit_ = 0;
    d3_active_ = false;
}

GpuRegBeamEngine::~GpuRegBeamEngine() = default;

void GpuRegBeamEngine::build_index(
    const std::vector<uint64_t>& K_in,
    uint64_t value_limit,
    bool allow_d3_auto) {
    (void)allow_d3_auto;  // The CPU stub never activates the D3 bloom path.
    value_limit_ = value_limit;
    d3_active_ = false;

    h_K_ = K_in;
    std::sort(h_K_.begin(), h_K_.end());
    h_K_.erase(std::unique(h_K_.begin(), h_K_.end()), h_K_.end());
    const int n_k = static_cast<int>(h_K_.size());

    h_D1_.clear();
    h_D1_meta_.clear();
    h_D1_map_.clear();
    h_D2_mat_.clear();
    h_D2_map_.clear();
    impl_->bloom.clear();
    if (n_k == 0 || value_limit_ < 2ULL) return;

    // Exact D1(K): one op from two K registers (ordered pairs, self-ops included).
    struct D1Rec { uint64_t val; uint32_t ia; uint32_t ib; uint8_t op; };
    std::vector<D1Rec> d1s;
    d1s.reserve(static_cast<size_t>(n_k) * static_cast<size_t>(n_k) * 2U + 8U);
    for (int i = 0; i < n_k; ++i) {
        uint64_t a = h_K_[i];
        if (a == 0ULL || a > value_limit_) continue;
        for (int j = 0; j < n_k; ++j) {
            uint64_t b = h_K_[j];
            if (b == 0ULL || b > value_limit_) continue;
            static constexpr Op kOps[4] = {OP_ADD, OP_SUB, OP_MUL, OP_DIV};
            for (Op op : kOps) {
                uint64_t out = 0ULL;
                if (!eval_op(op, a, b, value_limit_, out) || out < 2ULL) continue;
                d1s.push_back(D1Rec{out, static_cast<uint32_t>(i), static_cast<uint32_t>(j),
                                    static_cast<uint8_t>(op)});
            }
        }
    }
    std::stable_sort(d1s.begin(), d1s.end(),
                     [](const D1Rec& x, const D1Rec& y) { return x.val < y.val; });
    h_D1_map_.reset_for_count(d1s.size() + 8U);
    for (const auto& rc : d1s) {
        if (!h_D1_.empty() && h_D1_.back() == rc.val) continue;
        D1Meta m{};
        m.ia = static_cast<uint16_t>(rc.ia);
        m.ib = static_cast<uint16_t>(rc.ib);
        m.op = rc.op;
        h_D1_map_.insert_unique(rc.val, static_cast<uint32_t>(h_D1_.size()));
        h_D1_.push_back(rc.val);
        h_D1_meta_.push_back(m);
    }

    // Exact materialized D2(K) for small |K| (bounded work; matches the GPU
    // engine's |K| <= 56 D3-mode materialization policy closely enough for tests).
    if (n_k <= 56) {
        const size_t est = h_D1_.size() * static_cast<size_t>(n_k);
        if (est <= 150000U) {
            struct D2Rec { uint64_t val; uint32_t d1_idx; uint32_t k_idx; uint8_t mode; };
            std::vector<D2Rec> d2s;
            d2s.reserve(est * 8U + 16U);
            auto try_d2 = [&](uint64_t val, uint32_t di, uint32_t ki, uint8_t mode) {
                if (val < 2ULL || val > value_limit_) return;
                if (d2s.size() >= 1200000U) return;
                d2s.push_back(D2Rec{val, di, ki, mode});
            };
            for (size_t di = 0; di < h_D1_.size(); ++di) {
                uint64_t u = h_D1_[di];
                for (int ki = 0; ki < n_k; ++ki) {
                    uint64_t k = h_K_[ki];
                    if (k <= value_limit_ - u) try_d2(u + k, static_cast<uint32_t>(di),
                                                      static_cast<uint32_t>(ki), 0U);
                    if (u > k) try_d2(u - k, static_cast<uint32_t>(di),
                                      static_cast<uint32_t>(ki), 1U);
                    if (k > u) try_d2(k - u, static_cast<uint32_t>(di),
                                      static_cast<uint32_t>(ki), 2U);
                    uint64_t pr = 0ULL;
                    if (mul_le_limit(u, k, value_limit_, pr)) {
                        try_d2(pr, static_cast<uint32_t>(di), static_cast<uint32_t>(ki), 3U);
                    }
                    if (k >= 2ULL && (u % k) == 0ULL) {
                        try_d2(u / k, static_cast<uint32_t>(di), static_cast<uint32_t>(ki), 4U);
                    }
                    if (u >= 2ULL && (k % u) == 0ULL) {
                        try_d2(k / u, static_cast<uint32_t>(di), static_cast<uint32_t>(ki), 5U);
                    }
                }
                if (u <= value_limit_ - u) try_d2(u + u, static_cast<uint32_t>(di), 0xFFFFFFFFU, 6U);
                uint64_t pr2 = 0ULL;
                if (mul_le_limit(u, u, value_limit_, pr2)) {
                    try_d2(pr2, static_cast<uint32_t>(di), 0xFFFFFFFFU, 7U);
                }
            }
            std::stable_sort(d2s.begin(), d2s.end(),
                             [](const D2Rec& x, const D2Rec& y) { return x.val < y.val; });
            h_D2_map_.reset_for_count(d2s.size() + 8U);
            for (const auto& rc : d2s) {
                if (!h_D2_mat_.empty() && h_D2_mat_.back().val == rc.val) continue;
                D2ParentRec r{};
                r.val = rc.val;
                r.d1_idx = rc.d1_idx;
                r.k_idx = (rc.k_idx == 0xFFFFFFFFU) ? 0xFFFFU : static_cast<uint16_t>(rc.k_idx);
                r.mode = rc.mode;
                h_D2_map_.insert_unique(rc.val, static_cast<uint32_t>(h_D2_mat_.size()));
                h_D2_mat_.push_back(r);
            }
        }
    }

    // Bloom-equivalent exact membership over K U D1 U D2.
    impl_->bloom.reset_for_count(h_K_.size() + h_D1_.size() + h_D2_mat_.size() + 8U);
    for (uint64_t v : h_K_) impl_->bloom.insert_unique(v, 0U);
    for (uint64_t v : h_D1_) impl_->bloom.insert_unique(v, 0U);
    for (const auto& r : h_D2_mat_) impl_->bloom.insert_unique(r.val, 0U);
    bloom_blocks_ = impl_->bloom.size() > 0 ? impl_->bloom.size() : 1;
}

void GpuRegBeamEngine::probe_bloom_batch(
    const std::vector<uint64_t>& queries,
    std::vector<uint8_t>& out_hits) {
    out_hits.assign(queries.size(), 0U);
    for (size_t i = 0; i < queries.size(); ++i) {
        out_hits[i] = impl_->bloom.contains(queries[i]) ? 1U : 0U;
    }
}

void GpuRegBeamEngine::append_d1_steps(uint32_t d1_idx, std::vector<StepOp>& steps) const {
    if (d1_idx >= h_D1_.size() || d1_idx >= h_D1_meta_.size()) return;
    const D1Meta& m = h_D1_meta_[d1_idx];
    if (m.ia >= h_K_.size() || m.ib >= h_K_.size()) return;
    steps.push_back(StepOp{static_cast<Op>(m.op), h_K_[m.ia], h_K_[m.ib], h_D1_[d1_idx]});
}

void GpuRegBeamEngine::append_d2_mat_steps(uint32_t d2_idx, std::vector<StepOp>& steps) const {
    if (d2_idx >= h_D2_mat_.size()) return;
    const D2ParentRec& r = h_D2_mat_[d2_idx];
    if (r.d1_idx >= h_D1_.size()) return;
    append_d1_steps(r.d1_idx, steps);
    const uint64_t u = h_D1_[r.d1_idx];
    const uint64_t k = (r.k_idx == 0xFFFFU) ? u
                     : ((r.k_idx < h_K_.size()) ? h_K_[r.k_idx] : u);
    switch (r.mode) {
        case 0: steps.push_back(StepOp{OP_ADD, u, k, r.val}); break;
        case 1: steps.push_back(StepOp{OP_SUB, u, k, r.val}); break;
        case 2: steps.push_back(StepOp{OP_SUB, k, u, r.val}); break;
        case 3: steps.push_back(StepOp{OP_MUL, u, k, r.val}); break;
        case 4: steps.push_back(StepOp{OP_DIV, u, k, r.val}); break;
        case 5: steps.push_back(StepOp{OP_DIV, k, u, r.val}); break;
        case 6: steps.push_back(StepOp{OP_ADD, u, u, r.val}); break;
        default: steps.push_back(StepOp{OP_MUL, u, u, r.val}); break;
    }
}

bool GpuRegBeamEngine::resolve_d1(uint64_t val, std::vector<StepOp>& steps) const {
    uint32_t idx = 0U;
    if (!h_D1_map_.find(val, idx) || idx >= h_D1_.size()) return false;
    append_d1_steps(idx, steps);
    return true;
}

bool GpuRegBeamEngine::resolve_d2(uint64_t val, std::vector<StepOp>& steps) const {
    uint32_t idx = 0U;
    if (!h_D2_map_.find(val, idx) || idx >= h_D2_mat_.size()) return false;
    append_d2_mat_steps(idx, steps);
    return true;
}

bool GpuRegBeamEngine::resolve_d3(uint64_t, std::vector<StepOp>&) const {
    return false;
}

void GpuRegBeamEngine::run_backward_beam(
    uint64_t, int, const BeamConfig&, std::vector<CandidateChain>& out_chains) {
    out_chains.clear();
}

void GpuRegBeamEngine::run_batch_d2_d3_stream(
    const std::vector<uint64_t>& targets,
    int, int, int,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
}

void GpuRegBeamEngine::run_full_d2_stream(
    uint64_t, int, const StreamConfig&, std::vector<CandidateChain>& out_chains) {
    out_chains.clear();
}

void GpuRegBeamEngine::run_qr_stream_single(
    uint64_t, int, const QRConfig&, std::vector<CandidateChain>& out_chains) {
    out_chains.clear();
}

void GpuRegBeamEngine::run_batch_qr_stream(
    const std::vector<uint64_t>& targets,
    int, const QRConfig&,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
}

void GpuRegBeamEngine::run_anchor_shift_qr_batch(
    const std::vector<uint64_t>& targets,
    int, const QRConfig&,
    std::vector<std::vector<CandidateChain>>& out_per_target) {
    out_per_target.assign(targets.size(), {});
}

}  // namespace regbeam_v5
