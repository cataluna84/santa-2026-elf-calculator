// Single-instruction slide register-pressure evaluator (CUDA sm_75 + CPU reference).
//
// Given one or more SSA graphs (n starting values, m binary operations), a peak spike
// step `spike`, and a register capacity `cap`, evaluates every directed single-instruction
// slide (src -> dst) whose inclusive span touches `spike`, verifying dependency legality
// and exact per-step register pressure.

#ifdef __CUDACC__
#include <cuda_runtime.h>
#define HD __host__ __device__
#else
#define HD
struct int2 { int x; int y; };
#endif

#include <algorithm>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <iostream>
#include <numeric>
#include <string>
#include <vector>

namespace {

constexpr int MAX_NODES = 512;

struct Graph {
    int n;
    int m;
    int2 edge[MAX_NODES];
};

struct Move {
    int src;
    int dst;
};

using Pressure = unsigned char;

#ifdef __CUDACC__
#define CUDA_CHECK(call)                                                               \
    do {                                                                               \
        cudaError_t err__ = (call);                                                    \
        if (err__ != cudaSuccess) {                                                    \
            std::fprintf(stderr, "%s failed: %s\n", #call, cudaGetErrorString(err__)); \
            std::exit(2);                                                              \
        }                                                                              \
    } while (0)
#endif

HD inline int inverse_index(int j, Move move) {
    if (j == move.dst) return move.src;
    if (move.src < move.dst) return (j >= move.src && j < move.dst) ? (j + 1) : j;
    return (j > move.dst && j <= move.src) ? (j - 1) : j;
}

HD inline void evaluate_move_forward(const Graph& graph, Move mv, Pressure* out) {
    const int m = graph.m;
    const int n = graph.n;
    // Preserve original SSA identity as an instruction moves across execution slots.
    short last[MAX_NODES];
    for (int j = 0; j < n + m; ++j) last[j] = (j < n) ? 0 : -1;
    for (int j = 0; j < m; ++j) {
        int t = inverse_index(j, mv);
        int2 z = graph.edge[t];
        if (last[z.x] < 0 || last[z.y] < 0) {
            out[0] = 255;
            return;
        }
        last[z.x] = static_cast<short>(j + 1);
        last[z.y] = static_cast<short>(j + 1);
        last[t + n] = 0;
    }
    int live = 0;
    for (int i = 0; i < n; ++i) live += (last[i] > 0) ? 1 : 0;
    for (int j = 0; j < m; ++j) {
        int t = inverse_index(j, mv);
        int2 z = graph.edge[t];
        int pre = live;
        live -= (last[z.x] == j + 1) ? 1 : 0;
        live -= (z.x != z.y && last[z.y] == j + 1) ? 1 : 0;
        int step_peak = pre > (live + 1) ? pre : (live + 1);
        out[j] = static_cast<Pressure>(step_peak > 254 ? 254 : step_peak);
        live += (last[n + t] > 0) ? 1 : 0;
    }
}

#ifdef __CUDACC__
__global__ void simulate_kernel(const Graph* graph, const Move* moves, int count, Pressure* out) {
    int idx = blockDim.x * blockIdx.x + threadIdx.x;
    if (idx >= count) return;
    evaluate_move_forward(*graph, moves[idx], out + static_cast<size_t>(graph->m) * idx);
}
#endif

// Independent backward-liveness reference using explicit std::rotate permutation.
bool reference_backward(const Graph& g, Move mv, Pressure* p) {
    int order[MAX_NODES];
    std::iota(order, order + g.m, 0);
    if (mv.src < mv.dst) {
        std::rotate(order + mv.src, order + mv.src + 1, order + mv.dst + 1);
    } else if (mv.dst < mv.src) {
        std::rotate(order + mv.dst, order + mv.src, order + mv.src + 1);
    }
    int position[MAX_NODES];
    std::fill(position, position + g.n, -1);
    for (int j = 0; j < g.m; ++j) position[order[j] + g.n] = j;
    for (int j = 0; j < g.m; ++j) {
        int2 z = g.edge[order[j]];
        if (std::max(position[z.x], position[z.y]) >= j) return false;
    }
    bool live[MAX_NODES] = {};
    int sz = 0;
    for (int j = g.m - 1; j >= 0; --j) {
        int d = g.n + order[j];
        if (live[d]) {
            --sz;
            live[d] = false;
        }
        int post = sz + 1;
        int2 z = g.edge[order[j]];
        if (!live[z.x]) {
            ++sz;
            live[z.x] = true;
        }
        if (!live[z.y]) {
            ++sz;
            live[z.y] = true;
        }
        int step_peak = std::max(sz, post);
        p[j] = static_cast<Pressure>(step_peak > 254 ? 254 : step_peak);
    }
    return true;
}

}  // namespace

int main(int argc, char** argv) {
    bool use_cpu = false;
    bool verify_parity = true;
    int gpu_index = 0;
    std::vector<std::string> pos;

    for (int i = 1; i < argc; ++i) {
        std::string a = argv[i];
        if (a == "--cpu") {
            use_cpu = true;
        } else if (a == "--no-verify") {
            verify_parity = false;
        } else if (a == "--gpu" && i + 1 < argc) {
            gpu_index = std::atoi(argv[++i]);
        } else {
            pos.push_back(a);
        }
    }
    if (pos.size() != 2) {
        std::fprintf(stderr, "Usage: %s [--cpu] [--gpu IDX] [--no-verify] <in.txt> <out.txt>\n", argv[0]);
        return 1;
    }

#ifdef __CUDACC__
    if (!use_cpu) {
        int devices = 0;
        CUDA_CHECK(cudaGetDeviceCount(&devices));
        if (gpu_index < 0 || gpu_index >= devices) {
            std::fprintf(stderr, "Invalid GPU index %d (found %d CUDA device(s))\n", gpu_index, devices);
            return 3;
        }
        CUDA_CHECK(cudaSetDevice(gpu_index));
        cudaDeviceProp prop{};
        CUDA_CHECK(cudaGetDeviceProperties(&prop, gpu_index));
        std::cout << "GPU " << gpu_index << " " << prop.name << std::endl;
    } else {
        std::cout << "CPU reference" << std::endl;
    }
#else
    use_cpu = true;
    (void)use_cpu;
    (void)gpu_index;
    std::cout << "CPU reference" << std::endl;
#endif

    std::ifstream data(pos[0]);
    std::ofstream results(pos[1]);
    int arms = 0;
    if (!(data >> arms) || arms < 1) return 5;

    for (int k = 0; k < arms; ++k) {
        auto begin = std::chrono::steady_clock::now();
        Graph graph{};
        int spike = 0, cap = 0;
        if (!(data >> graph.n >> graph.m >> spike >> cap) ||
            graph.n < 1 || graph.m < 1 || graph.n + graph.m > MAX_NODES ||
            graph.n > 48 || spike < 0 || spike >= graph.m || cap < 1) {
            return 6;
        }
        for (int j = 0; j < graph.m; ++j) {
            int2& z = graph.edge[j];
            if (!(data >> z.x >> z.y) || std::min(z.x, z.y) < 0 || std::max(z.x, z.y) >= graph.n + j) {
                return 7;
            }
        }

        std::vector<Move> moves = {{spike, spike}};
        for (int a = 0; a < graph.m; ++a) {
            for (int b = 0; b < graph.m; ++b) {
                if (a != b && std::min(a, b) <= spike && spike <= std::max(a, b)) {
                    moves.push_back({a, b});
                }
            }
        }

        const size_t num = moves.size();
        std::vector<Pressure> host(num * static_cast<size_t>(graph.m), 0);
        auto kernel_start = std::chrono::steady_clock::now();

#ifdef __CUDACC__
        if (!use_cpu) {
            Graph* dg = nullptr;
            Move* dm = nullptr;
            Pressure* dp = nullptr;
            CUDA_CHECK(cudaMalloc(&dg, sizeof(graph)));
            CUDA_CHECK(cudaMalloc(&dm, num * sizeof(Move)));
            CUDA_CHECK(cudaMalloc(&dp, host.size()));
            CUDA_CHECK(cudaMemcpy(dg, &graph, sizeof(graph), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemcpy(dm, moves.data(), num * sizeof(Move), cudaMemcpyHostToDevice));
            CUDA_CHECK(cudaMemset(dp, 0, host.size()));
            CUDA_CHECK(cudaDeviceSynchronize());
            kernel_start = std::chrono::steady_clock::now();
            simulate_kernel<<<static_cast<unsigned>((num + 127) / 128), 128>>>(dg, dm, static_cast<int>(num), dp);
            CUDA_CHECK(cudaGetLastError());
            CUDA_CHECK(cudaDeviceSynchronize());
            auto kernel_done = std::chrono::steady_clock::now();
            CUDA_CHECK(cudaMemcpy(host.data(), dp, host.size(), cudaMemcpyDeviceToHost));
            CUDA_CHECK(cudaFree(dp));
            CUDA_CHECK(cudaFree(dm));
            CUDA_CHECK(cudaFree(dg));
            double kernel_s = std::chrono::duration<double>(kernel_done - kernel_start).count();
            int accepted = 0, legal = 0, best_over = graph.m + 1, best_at = 0, best_peak = MAX_NODES;
            for (size_t idx = 0; idx < num; ++idx) {
                const Pressure* p = host.data() + idx * static_cast<size_t>(graph.m);
                bool valid = (p[0] != 255);
                if (verify_parity) {
                    Pressure ref[MAX_NODES];
                    bool ref_valid = reference_backward(graph, moves[idx], ref);
                    if (valid != ref_valid || (valid && std::memcmp(ref, p, static_cast<size_t>(graph.m)) != 0)) {
                        std::cerr << "parity mismatch at move " << idx << std::endl;
                        return 8;
                    }
                }
                if (!valid) continue;
                int peak = 0, over = 0;
                for (int j = 0; j < graph.m; ++j) {
                    peak = std::max(peak, static_cast<int>(p[j]));
                    over += (p[j] > cap) ? 1 : 0;
                }
                if (idx == 0) {
                    results << k << " orig " << peak << " " << over << "\n";
                    continue;
                }
                ++legal;
                if (over < best_over || (over == best_over && peak < best_peak)) {
                    best_over = over;
                    best_peak = peak;
                    best_at = static_cast<int>(idx);
                }
                if (over == 0) {
                    ++accepted;
                    results << k << " win " << moves[idx].src << " " << moves[idx].dst << " " << peak << "\n";
                }
            }
            results << k << " stat " << (num - 1) << " " << legal << " " << accepted << " "
                    << best_peak << " " << best_over << " " << moves[best_at].src << " " << moves[best_at].dst << "\n";
            std::cout << "arm " << k << " parity " << (verify_parity ? num : 0)
                      << " moves " << (num - 1) << " legal " << legal << " pass " << accepted
                      << " best_over " << best_over << " kernel_s " << kernel_s
                      << " wall_s " << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
                      << std::endl;
            continue;
        }
#endif
        for (size_t idx = 0; idx < num; ++idx) {
            evaluate_move_forward(graph, moves[idx], host.data() + idx * static_cast<size_t>(graph.m));
        }
        auto kernel_done = std::chrono::steady_clock::now();
        double kernel_s = std::chrono::duration<double>(kernel_done - kernel_start).count();

        int accepted = 0, legal = 0, best_over = graph.m + 1, best_at = 0, best_peak = MAX_NODES;
        for (size_t idx = 0; idx < num; ++idx) {
            const Pressure* p = host.data() + idx * static_cast<size_t>(graph.m);
            bool valid = (p[0] != 255);
            if (verify_parity) {
                Pressure ref[MAX_NODES];
                bool ref_valid = reference_backward(graph, moves[idx], ref);
                if (valid != ref_valid || (valid && std::memcmp(ref, p, static_cast<size_t>(graph.m)) != 0)) {
                    std::cerr << "parity mismatch at move " << idx << std::endl;
                    return 8;
                }
            }
            if (!valid) continue;
            int peak = 0, over = 0;
            for (int j = 0; j < graph.m; ++j) {
                peak = std::max(peak, static_cast<int>(p[j]));
                over += (p[j] > cap) ? 1 : 0;
            }
            if (idx == 0) {
                results << k << " orig " << peak << " " << over << "\n";
                continue;
            }
            ++legal;
            if (over < best_over || (over == best_over && peak < best_peak)) {
                best_over = over;
                best_peak = peak;
                best_at = static_cast<int>(idx);
            }
            if (over == 0) {
                ++accepted;
                results << k << " win " << moves[idx].src << " " << moves[idx].dst << " " << peak << "\n";
            }
        }
        results << k << " stat " << (num - 1) << " " << legal << " " << accepted << " "
                << best_peak << " " << best_over << " " << moves[best_at].src << " " << moves[best_at].dst << "\n";
        std::cout << "arm " << k << " parity " << (verify_parity ? num : 0)
                  << " moves " << (num - 1) << " legal " << legal << " pass " << accepted
                  << " best_over " << best_over << " kernel_s " << kernel_s
                  << " wall_s " << std::chrono::duration<double>(std::chrono::steady_clock::now() - begin).count()
                  << std::endl;
    }
    return results ? 0 : 9;
}
