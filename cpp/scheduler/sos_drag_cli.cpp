#include "sos_drag_sched.hpp"

#include <atomic>
#include <cctype>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <mutex>
#include <sstream>
#include <string>
#include <thread>
#include <unordered_map>
#include <unordered_set>
#include <vector>

using namespace reg_sched;
using namespace sos_drag;

namespace {

void skip_ws(const std::string& s, size_t& i) {
    while (i < s.size() && std::isspace(static_cast<unsigned char>(s[i]))) ++i;
}

bool parse_u64(const std::string& s, size_t& i, uint64_t& out) {
    skip_ws(s, i);
    if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    uint64_t v = 0;
    while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
        v = v * 10ULL + static_cast<uint64_t>(s[i] - '0');
        ++i;
    }
    out = v;
    return true;
}

bool parse_u64_array(const std::string& s, std::vector<uint64_t>& out) {
    out.clear();
    size_t i = 0;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') return true;
    while (i < s.size()) {
        uint64_t v = 0;
        if (!parse_u64(s, i, v)) return false;
        out.push_back(v);
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

bool parse_program_json(const std::string& s, std::vector<Instruction>& out) {
    out.clear();
    size_t i = 0;
    skip_ws(s, i);
    if (i >= s.size() || s[i] != '[') return false;
    ++i;
    skip_ws(s, i);
    if (i < s.size() && s[i] == ']') return true;
    while (i < s.size()) {
        skip_ws(s, i);
        if (i >= s.size() || s[i] != '[') return false;
        ++i;
        skip_ws(s, i);
        if (i >= s.size() || (s[i] != '"' && s[i] != '\'')) return false;
        char q = s[i++];
        if (i >= s.size()) return false;
        Op op;
        if (!char_to_op(s[i++], op)) return false;
        if (i >= s.size() || s[i] != q) return false;
        ++i;
        uint64_t ri = 0, rj = 0, rd = 0;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, ri)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, rj)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ',') return false; ++i;
        if (!parse_u64(s, i, rd)) return false;
        skip_ws(s, i); if (i >= s.size() || s[i] != ']') return false; ++i;
        out.push_back({op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj), static_cast<uint8_t>(rd)});
        skip_ws(s, i);
        if (i < s.size() && s[i] == ',') { ++i; continue; }
        if (i < s.size() && s[i] == ']') { ++i; return true; }
        return false;
    }
    return false;
}

std::vector<std::string> parse_csv_line(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (size_t i = 0; i < line.size(); ++i) {
        char c = line[i];
        if (in_quotes) {
            if (c == '"') {
                if (i + 1 < line.size() && line[i + 1] == '"') {
                    cur.push_back('"');
                    ++i;
                } else {
                    in_quotes = false;
                }
            } else {
                cur.push_back(c);
            }
        } else {
            if (c == '"') {
                in_quotes = true;
            } else if (c == ',') {
                fields.push_back(std::move(cur));
                cur.clear();
            } else if (c != '\r') {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

std::string csv_quote(const std::string& s) {
    std::string out;
    out.reserve(s.size() + 4);
    out.push_back('"');
    for (char c : s) {
        if (c == '"') out.push_back('"');
        out.push_back(c);
    }
    out.push_back('"');
    return out;
}

bool load_puzzles_csv(const std::string& path,
                      std::unordered_map<std::string, PuzzleSpec>& map_out,
                      std::vector<std::string>& order_out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string header_line;
    if (!std::getline(f, header_line)) return false;
    auto hdr = parse_csv_line(header_line);
    int idx_id = -1, idx_st = -1, idx_tg = -1, idx_vl = -1, idx_rg = -1;
    for (int i = 0; i < static_cast<int>(hdr.size()); ++i) {
        if (hdr[i] == "id") idx_id = i;
        else if (hdr[i] == "starting_values") idx_st = i;
        else if (hdr[i] == "targets") idx_tg = i;
        else if (hdr[i] == "value_limit") idx_vl = i;
        else if (hdr[i] == "registers") idx_rg = i;
    }
    if (idx_id < 0 || idx_st < 0 || idx_tg < 0 || idx_vl < 0 || idx_rg < 0) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty()) continue;
        auto cols = parse_csv_line(line);
        if (static_cast<int>(cols.size()) <= std::max({idx_id, idx_st, idx_tg, idx_vl, idx_rg})) continue;
        PuzzleSpec sp;
        if (!parse_u64_array(cols[idx_st], sp.starting_values)) continue;
        if (!parse_u64_array(cols[idx_tg], sp.targets)) continue;
        sp.value_limit = std::stoull(cols[idx_vl]);
        sp.num_registers = std::stoi(cols[idx_rg]);
        std::string pid = cols[idx_id];
        map_out[pid] = std::move(sp);
        order_out.push_back(std::move(pid));
    }
    return !map_out.empty();
}

// Parse a simple tab-separated rescue job file:
//   id \t incumbent_len \t kind(prog|vals) \t payload
// where kind=="prog" has payload "op i j d;op i j d;..." or JSON program
// and kind=="vals" has space-separated uint64 values
struct RescueJob {
    std::string id;
    std::string tag;
    int incumbent_len = 0;
    std::string kind; // "prog" or "vals"
    std::vector<Instruction> prog;
    std::vector<uint64_t> vals;
};

bool load_rescue_tsv(const std::string& path, std::vector<RescueJob>& out) {
    std::ifstream f(path);
    if (!f) return false;
    std::string line;
    while (std::getline(f, line)) {
        if (line.empty() || line[0] == '#') continue;
        std::vector<std::string> parts;
        size_t start = 0;
        while (true) {
            size_t pos = line.find('\t', start);
            if (pos == std::string::npos) {
                parts.push_back(line.substr(start));
                break;
            }
            parts.push_back(line.substr(start, pos - start));
            start = pos + 1;
        }
        if (parts.size() < 5) continue;
        RescueJob jb;
        jb.id = parts[0];
        jb.tag = parts[1];
        jb.incumbent_len = std::stoi(parts[2]);
        jb.kind = parts[3];
        const std::string& payload = parts[4];
        if (jb.kind == "prog") {
            if (!payload.empty() && payload[0] == '[') {
                if (!parse_program_json(payload, jb.prog)) continue;
            } else {
                std::istringstream iss(payload);
                std::string tok;
                while (std::getline(iss, tok, ';')) {
                    if (tok.empty()) continue;
                    std::istringstream z(tok);
                    char c = 0; int ri = 0, rj = 0, rd = 0;
                    Op op;
                    if ((z >> c >> ri >> rj >> rd) && char_to_op(c, op)) {
                        jb.prog.push_back({op, static_cast<uint8_t>(ri), static_cast<uint8_t>(rj), static_cast<uint8_t>(rd)});
                    }
                }
            }
            if (jb.prog.empty()) continue;
        } else if (jb.kind == "vals") {
            std::istringstream iss(payload);
            uint64_t v = 0;
            while (iss >> v) jb.vals.push_back(v);
            if (jb.vals.empty()) continue;
        } else {
            continue;
        }
        out.push_back(std::move(jb));
    }
    return true;
}

void print_usage() {
    std::cerr << "Usage:\n"
              << "  sos_drag_cli compact-csv --puzzles P.csv --in IN.csv [options]\n"
              << "    --warmstart-out W.csv   Write equal-or-shorter lower-peak CSV\n"
              << "    --strict-out S.csv      Write strictly-shorter-only CSV (ties byte-identical)\n"
              << "    --stats-jsonl J.jsonl   Write per-puzzle compaction stats\n"
              << "    --min-peak N            Only compact rows with peak_live >= N (default 44)\n"
              << "    --ids id1,id2,...       Only compact these puzzle IDs\n"
              << "    --dedup                 Try deduplicating recomputed values first\n"
              << "    --w N                   Exact SOS-DP window width (default 15)\n"
              << "    --dp-passes N           Peak-first DP passes (default 30)\n"
              << "    --alt-rounds N          Alternating Stage A/B rounds (default 4)\n"
              << "    --sa-iters N            Stage A SA iters/round (default 12000)\n"
              << "    --stage-c-rounds N      Stage C regroup/recipe rounds (default 200)\n"
              << "    --no-stage-c            Disable Stage C regroup/recipes\n"
              << "    --recomp K              Max recomputations if still > 48 (default 0)\n"
              << "    --budget-ms MS          Time budget per puzzle in ms (default 2500)\n"
              << "    --threads T             Worker threads (default 2)\n"
              << "    --seed S                Base RNG seed (default 1)\n"
              << "  sos_drag_cli rescue-jobs --puzzles P.csv --jobs J.tsv --out-jsonl R.jsonl [options]\n";
}

} // namespace

int main(int argc, char** argv) {
    if (argc < 2) {
        print_usage();
        return 2;
    }
    const std::string mode = argv[1];
    std::string puzzles_path, in_csv, warmstart_out, strict_out, stats_jsonl, jobs_tsv, out_jsonl;
    std::unordered_set<std::string> filter_ids;
    int min_peak = 44;
    bool dedup = false;
    int threads = 2;
    Options opts;

    for (int i = 2; i < argc; ++i) {
        std::string a = argv[i];
        auto need = [&](const char* name) -> std::string {
            if (i + 1 >= argc) { std::cerr << "Missing value for " << name << "\n"; std::exit(2); }
            return argv[++i];
        };
        if (a == "--puzzles") puzzles_path = need("--puzzles");
        else if (a == "--in") in_csv = need("--in");
        else if (a == "--warmstart-out") warmstart_out = need("--warmstart-out");
        else if (a == "--strict-out") strict_out = need("--strict-out");
        else if (a == "--stats-jsonl") stats_jsonl = need("--stats-jsonl");
        else if (a == "--jobs") jobs_tsv = need("--jobs");
        else if (a == "--out-jsonl") out_jsonl = need("--out-jsonl");
        else if (a == "--min-peak") min_peak = std::stoi(need("--min-peak"));
        else if (a == "--ids") {
            std::istringstream iss(need("--ids"));
            std::string tok;
            while (std::getline(iss, tok, ',')) if (!tok.empty()) filter_ids.insert(tok);
        }
        else if (a == "--dedup") dedup = true;
        else if (a == "--w") opts.window_width = std::stoi(need("--w"));
        else if (a == "--dp-passes") opts.dp_max_passes = std::stoi(need("--dp-passes"));
        else if (a == "--dp-windows") opts.dp_windows_per_pass = std::stoi(need("--dp-windows"));
        else if (a == "--alt-rounds") opts.alt_rounds = std::stoi(need("--alt-rounds"));
        else if (a == "--sa-iters") opts.sa_iters_per_round = std::stoi(need("--sa-iters"));
        else if (a == "--init-restarts") opts.num_init_restarts = std::stoi(need("--init-restarts"));
        else if (a == "--stage-c-rounds") opts.stage_c_rounds = std::stoi(need("--stage-c-rounds"));
        else if (a == "--no-stage-c") { opts.enable_stage_c_recipes = false; opts.enable_stage_c_regroup = false; }
        else if (a == "--recomp") opts.max_recomputations = std::stoi(need("--recomp"));
        else if (a == "--stop-at-target") opts.stop_at_target = true;
        else if (a == "--budget-ms") opts.time_budget_ms = std::stod(need("--budget-ms"));
        else if (a == "--threads") threads = std::max(1, std::stoi(need("--threads")));
        else if (a == "--seed") opts.seed = std::stoull(need("--seed"));
        else { std::cerr << "Unknown arg: " << a << "\n"; return 2; }
    }

    std::unordered_map<std::string, PuzzleSpec> puzzles;
    std::vector<std::string> puzzle_order;
    if (!load_puzzles_csv(puzzles_path, puzzles, puzzle_order)) {
        std::cerr << "Failed to load puzzles from " << puzzles_path << "\n";
        return 1;
    }

    if (mode == "compact-csv") {
        std::ifstream fin(in_csv);
        if (!fin) { std::cerr << "Cannot open " << in_csv << "\n"; return 1; }
        std::string header;
        std::getline(fin, header);
        struct Row {
            std::string id;
            std::string raw_prog;
            std::vector<Instruction> prog;
            int orig_peak = 0;
        };
        std::vector<Row> rows;
        std::string line;
        while (std::getline(fin, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_line(line);
            if (cols.size() != 2) continue;
            Row r;
            r.id = cols[0];
            r.raw_prog = cols[1];
            parse_program_json(r.raw_prog, r.prog);
            r.orig_peak = sos_drag::detail::compute_exact_backward_peak_live(r.prog);
            rows.push_back(std::move(r));
        }

        std::vector<int> work_indices;
        for (int i = 0; i < static_cast<int>(rows.size()); ++i) {
            if (!filter_ids.empty()) {
                if (filter_ids.count(rows[i].id)) work_indices.push_back(i);
            } else if (rows[i].orig_peak >= min_peak) {
                work_indices.push_back(i);
            }
        }

        std::vector<std::string> warm_prog(rows.size());
        std::vector<std::string> strict_prog(rows.size());
        for (size_t i = 0; i < rows.size(); ++i) {
            warm_prog[i] = rows[i].raw_prog;
            strict_prog[i] = rows[i].raw_prog;
        }

        std::vector<std::string> stat_lines(work_indices.size());
        std::atomic<size_t> next_job{0};
        std::mutex log_mu;
        std::atomic<int> done_cnt{0};

        auto worker = [&]() {
            while (true) {
                size_t wi = next_job.fetch_add(1);
                if (wi >= work_indices.size()) break;
                int ri = work_indices[wi];
                const Row& r = rows[ri];
                auto it = puzzles.find(r.id);
                if (it == puzzles.end()) continue;

                Options ropts = opts;
                ropts.seed = opts.seed ^ (static_cast<uint64_t>(ri + 1) * 0x9e3779b97f4a7c15ULL);
                ropts.incumbent_len = static_cast<int>(r.prog.size());

                CompactionResult cr = compact_program(it->second, r.prog, ropts, dedup);
                bool beat_len = (cr.feasible && cr.verified && cr.final_len < cr.orig_len);
                bool beat_peak = (cr.feasible && cr.verified &&
                                  (cr.final_len < cr.orig_len ||
                                   (cr.final_len == cr.orig_len && cr.final_peak < cr.orig_peak)));
                if (beat_peak) {
                    warm_prog[ri] = program_to_json(cr.program);
                }
                if (beat_len) {
                    strict_prog[ri] = program_to_json(cr.program);
                }

                std::ostringstream oss;
                oss << "{\"id\":\"" << r.id << "\""
                    << ",\"orig_len\":" << cr.orig_len
                    << ",\"orig_peak\":" << cr.orig_peak
                    << ",\"final_len\":" << cr.final_len
                    << ",\"final_peak\":" << cr.final_peak
                    << ",\"stage_a_peak\":" << cr.stage_a_peak
                    << ",\"stage_b_peak\":" << cr.stage_b_peak
                    << ",\"stage_c_peak\":" << cr.stage_c_peak
                    << ",\"feasible\":" << (cr.feasible ? "true" : "false")
                    << ",\"verified\":" << (cr.verified ? "true" : "false")
                    << ",\"beat_len\":" << (beat_len ? "true" : "false")
                    << ",\"beat_peak\":" << (beat_peak ? "true" : "false")
                    << ",\"recomps\":" << cr.recomps_used
                    << ",\"dp_win\":" << cr.dp_windows_solved
                    << ",\"dp_impr\":" << cr.dp_improvements
                    << ",\"regroup\":" << cr.regroup_accepted
                    << ",\"recipes\":" << cr.recipe_swaps_accepted
                    << ",\"ms\":" << std::fixed << std::setprecision(1) << cr.elapsed_ms
                    << "}";
                stat_lines[wi] = oss.str();

                int d = ++done_cnt;
                if (d % 10 == 0 || d == static_cast<int>(work_indices.size()) || beat_len) {
                    std::lock_guard<std::mutex> lk(log_mu);
                    std::cerr << "[" << d << "/" << work_indices.size() << "] " << r.id
                              << " len " << cr.orig_len << "->" << cr.final_len
                              << " pk " << cr.orig_peak << "->" << cr.final_peak
                              << (beat_len ? " **SHORTER**" : "")
                              << " (" << std::fixed << std::setprecision(0) << cr.elapsed_ms << "ms)\n";
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        if (!stats_jsonl.empty()) {
            std::ofstream sf(stats_jsonl);
            for (const auto& s : stat_lines) if (!s.empty()) sf << s << "\n";
        }
        auto write_csv = [&](const std::string& path, const std::vector<std::string>& progs) {
            if (path.empty()) return;
            std::ofstream out(path);
            out << "id,program\n";
            for (size_t i = 0; i < rows.size(); ++i) {
                out << rows[i].id << "," << csv_quote(progs[i]) << "\n";
            }
        };
        write_csv(warmstart_out, warm_prog);
        write_csv(strict_out, strict_prog);
        return 0;
    } else if (mode == "rescue-jobs") {
        std::vector<RescueJob> jobs;
        if (!load_rescue_tsv(jobs_tsv, jobs)) {
            std::cerr << "Failed to load rescue jobs from " << jobs_tsv << "\n";
            return 1;
        }
        std::vector<std::string> out_lines(jobs.size());
        std::atomic<size_t> next_job{0};
        std::mutex log_mu;
        std::atomic<int> done_cnt{0};

        auto worker = [&]() {
            while (true) {
                size_t ji = next_job.fetch_add(1);
                if (ji >= jobs.size()) break;
                const RescueJob& jb = jobs[ji];
                auto it = puzzles.find(jb.id);
                if (it == puzzles.end()) continue;

                Options jopts = opts;
                jopts.incumbent_len = jb.incumbent_len;
                jopts.seed = opts.seed ^ (static_cast<uint64_t>(ji + 1) * 0x517cc1b727220a95ULL);

                CompactionResult cr = (jb.kind == "prog")
                                          ? compact_program(it->second, jb.prog, jopts, dedup)
                                          : schedule_value_set(it->second, jb.vals, jopts);

                bool rescued = (cr.feasible && cr.verified && cr.final_len < jb.incumbent_len);

                std::ostringstream oss;
                oss << "{\"id\":\"" << jb.id << "\""
                    << ",\"tag\":\"" << jb.tag << "\""
                    << ",\"incumbent_len\":" << jb.incumbent_len
                    << ",\"orig_len\":" << cr.orig_len
                    << ",\"orig_peak\":" << cr.orig_peak
                    << ",\"final_len\":" << cr.final_len
                    << ",\"final_peak\":" << cr.final_peak
                    << ",\"stage_a_peak\":" << cr.stage_a_peak
                    << ",\"stage_b_peak\":" << cr.stage_b_peak
                    << ",\"stage_c_peak\":" << cr.stage_c_peak
                    << ",\"feasible\":" << (cr.feasible ? "true" : "false")
                    << ",\"verified\":" << (cr.verified ? "true" : "false")
                    << ",\"rescued\":" << (rescued ? "true" : "false")
                    << ",\"recomps\":" << cr.recomps_used
                    << ",\"dp_win\":" << cr.dp_windows_solved
                    << ",\"dp_impr\":" << cr.dp_improvements
                    << ",\"regroup\":" << cr.regroup_accepted
                    << ",\"recipes\":" << cr.recipe_swaps_accepted
                    << ",\"ms\":" << std::fixed << std::setprecision(1) << cr.elapsed_ms;
                if (rescued) {
                    oss << ",\"program\":" << program_to_json(cr.program);
                }
                if (!cr.error.empty()) {
                    oss << ",\"error\":\"" << cr.error << "\"";
                }
                oss << "}";
                out_lines[ji] = oss.str();

                int d = ++done_cnt;
                if (rescued || d % 10 == 0 || d == static_cast<int>(jobs.size())) {
                    std::lock_guard<std::mutex> lk(log_mu);
                    std::cerr << "[" << d << "/" << jobs.size() << "] " << jb.id << " (" << jb.tag << ")"
                              << " inc=" << jb.incumbent_len << " len=" << cr.orig_len << "->" << cr.final_len
                              << " pk=" << cr.orig_peak << "->" << cr.final_peak
                              << (rescued ? " **RESCUED**" : "")
                              << " (" << std::fixed << std::setprecision(0) << cr.elapsed_ms << "ms)\n";
                }
            }
        };

        std::vector<std::thread> pool;
        for (int t = 0; t < threads; ++t) pool.emplace_back(worker);
        for (auto& th : pool) th.join();

        std::ofstream of(out_jsonl);
        for (const auto& s : out_lines) if (!s.empty()) of << s << "\n";
        return 0;
    }

    print_usage();
    return 2;
}
