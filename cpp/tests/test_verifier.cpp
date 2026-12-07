#include "verifier.hpp"

#include <cassert>
#include <cstdlib>
#include <fstream>
#include <iostream>
#include <sstream>
#include <string>
#include <unordered_map>
#include <vector>

using namespace santa2026;

static void expect(bool cond, const std::string& msg) {
    if (!cond) {
        std::cerr << "FAIL: " << msg << "\n";
        std::exit(1);
    }
}

static std::vector<int64_t> parse_int_list(const std::string& s) {
    std::vector<int64_t> out;
    std::size_t pos = 0;
    while (pos < s.size()) {
        while (pos < s.size() && !std::isdigit(static_cast<unsigned char>(s[pos]))) ++pos;
        if (pos >= s.size()) break;
        int64_t val = 0;
        while (pos < s.size() && std::isdigit(static_cast<unsigned char>(s[pos]))) {
            val = val * 10 + (s[pos] - '0');
            ++pos;
        }
        out.push_back(val);
    }
    return out;
}

static std::vector<std::string> parse_csv_row(const std::string& line) {
    std::vector<std::string> fields;
    std::string cur;
    bool in_quotes = false;
    for (std::size_t i = 0; i < line.size(); ++i) {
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
            } else if (c == '\r') {
                // ignore CR
            } else {
                cur.push_back(c);
            }
        }
    }
    fields.push_back(std::move(cur));
    return fields;
}

int main() {
    // 1. Targets already in starting_values (empty program valid)
    {
        Puzzle p{"t1", {3, 7}, {3, 7}, 100, 48};
        auto r = verify_program(p, {});
        expect(r.valid, "t1 empty program should be valid: " + r.error);
        expect(r.length == 0, "t1 length == 0");
        expect(r.targets_covered == 2, "t1 targets_covered == 2");
        expect(r.missing_targets_lb == 0, "t1 missing_targets_lb == 0");
        expect(r.peak_live_regs == 0, "t1 peak_live_regs == 0");
    }

    // 2. Self-overwrite and overwritten target stays covered
    {
        Puzzle p{"t2", {5}, {10, 100}, 100, 48};
        std::vector<Instruction> prog = {{'+', 0, 0, 0}, {'*', 0, 0, 0}};
        auto r = verify_program(p, prog);
        expect(r.valid, "t2 valid: " + r.error);
        expect(r.peak_live_regs == 1, "t2 peak_live_regs == 1");
        expect(r.distinct_regs_used == 1, "t2 distinct_regs_used == 1");
        expect(r.dead_non_target_ops == 0, "t2 dead_non_target_ops == 0");
    }

    // 3. Overflow > value_limit and > 2^64 (checked via __int128)
    {
        const int64_t limit = 1000000000000000000LL;  // 10^18
        // 4294967297 * 4294967297 overflows uint64_t (wraps to small int if 64-bit!)
        const int64_t big = 4294967297LL;  // 2^32 + 1; big^2 = 2^64 + 2^33 + 1 -> wraps to 2^33 + 1 in 64-bit!
        Puzzle p{"t3_wrap", {big}, {big}, limit, 48};
        auto r = verify_program(p, {{'*', 0, 0, 1}});
        expect(!r.valid, "t3_wrap MUST detect 64-bit multiplication wrap-around via __int128");
        expect(r.error_step == 0, "t3_wrap error_step == 0");

        // Exact limit boundary
        Puzzle p_eq{"t3_eq", {1000000000LL, 1000000000LL}, {limit}, limit, 48};
        auto r_eq = verify_program(p_eq, {{'*', 0, 1, 2}});
        expect(r_eq.valid, "t3_eq exact 10^18 valid: " + r_eq.error);

        // limit + 1 via addition
        Puzzle p_add{"t3_add", {limit, 1}, {limit}, limit, 48};
        auto r_add = verify_program(p_add, {{'+', 0, 1, 2}});
        expect(!r_add.valid, "t3_add addition > limit rejected");

        // Large 64-bit addition overflow check (INT64_MAX-ish)
        Puzzle p_add64{"t3_add64", {limit, limit}, {limit}, limit, 48};
        auto r_add64 = verify_program(p_add64, {{'+', 0, 1, 2}});
        expect(!r_add64.valid, "t3_add64 addition > limit rejected");
    }

    // 4. Division remainder & subtraction rules
    {
        Puzzle p{"t4", {10, 3, 2}, {5}, 100, 48};
        expect(!verify_program(p, {{'/', 0, 1, 3}}).valid, "t4 non-exact division rejected");
        expect(verify_program(p, {{'/', 0, 2, 3}}).valid, "t4 exact division accepted");

        Puzzle p_sub{"t4b", {5, 5, 8}, {3}, 100, 48};
        expect(!verify_program(p_sub, {{'-', 0, 1, 3}}).valid, "t4b a==b subtraction rejected");
        expect(!verify_program(p_sub, {{'-', 0, 2, 3}}).valid, "t4b a<b subtraction rejected");
        expect(verify_program(p_sub, {{'-', 2, 0, 3}}).valid, "t4b a>b subtraction accepted");
    }

    // 5. Register bounds 0..47 and undefined sources
    {
        Puzzle p{"t5", {2}, {4}, 100, 48};
        expect(!verify_program(p, {{'+', 0, 0, 48}}).valid, "t5 d=48 rejected");
        expect(!verify_program(p, {{'+', -1, 0, 1}}).valid, "t5 i=-1 rejected");
        expect(!verify_program(p, {{'+', 0, 1, 2}}).valid, "t5 undefined reg[1] rejected");
        auto r47 = verify_program(p, {{'+', 0, 0, 47}});
        expect(r47.valid && r47.max_reg_index == 47, "t5 d=47 accepted");
    }

    // 6. Length limit > 4096 and byte limit > 131072
    {
        Puzzle p{"t6", {1}, {1}, 100, 48};
        std::vector<Instruction> too_long(kMaxInstructions + 1, Instruction{'/', 0, 0, 0});
        expect(!verify_program(p, too_long).valid, "t6 >4096 ops rejected");

        std::string padded(kMaxProgramBytes + 1, ' ');
        padded += "[]";
        expect(!verify_program_json(p, padded).valid, "t6 >131072 bytes rejected");
    }

    // 7. Liveness & dead op diagnostics parity with Python verifier
    {
        Puzzle p{"t7", {2, 3}, {5, 4}, 100, 48};
        std::vector<Instruction> prog = {
            {'+', 0, 1, 2},
            {'*', 0, 1, 3},
            {'*', 0, 0, 4},
        };
        auto r = verify_program(p, prog);
        expect(r.valid, "t7 valid");
        expect(r.peak_live_regs == 3, "t7 peak_live_regs == 3");
        expect(r.dead_non_target_ops == 1, "t7 dead_non_target_ops == 1");
        auto json = serialize_program(prog);
        expect(json.size() == serialized_byte_length(prog), "t7 serialized_byte_length exact");
        auto r_json = verify_program_json(p, json);
        expect(r_json.valid && r_json.peak_live_regs == 3, "t7 json round-trip valid");
    }

    // 8. Cross-verify all 1,000 rows of data/sample_submission.csv against data/puzzles.csv
    {
        std::ifstream pf("data/puzzles.csv");
        std::ifstream sf("data/sample_submission.csv");
        expect(pf.good() && sf.good(), "open data/puzzles.csv and data/sample_submission.csv");

        std::unordered_map<std::string, Puzzle> puzzles;
        std::string line;
        std::getline(pf, line);  // header
        while (std::getline(pf, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_row(line);
            expect(cols.size() == 5, "puzzles.csv row has 5 cols");
            Puzzle p;
            p.id = cols[0];
            p.starting_values = parse_int_list(cols[1]);
            p.targets = parse_int_list(cols[2]);
            p.value_limit = std::stoll(cols[3]);
            p.registers = std::stoi(cols[4]);
            puzzles.emplace(p.id, std::move(p));
        }
        expect(puzzles.size() == 1000, "loaded 1000 scored puzzles");

        std::getline(sf, line);  // header
        int count = 0;
        int64_t total_ops = 0;
        int max_len = 0;
        std::size_t max_bytes = 0;
        int total_missing_lb = 0;
        while (std::getline(sf, line)) {
            if (line.empty()) continue;
            auto cols = parse_csv_row(line);
            expect(cols.size() == 2, "sample_submission.csv row has 2 cols");
            auto it = puzzles.find(cols[0]);
            expect(it != puzzles.end(), "known puzzle id " + cols[0]);
            auto r = verify_program_json(it->second, cols[1], true);
            expect(r.valid, "sample_submission valid on " + cols[0] + ": " + r.error);
            ++count;
            total_ops += r.length;
            total_missing_lb += r.missing_targets_lb;
            if (r.length > max_len) max_len = r.length;
            if (r.byte_length > max_bytes) max_bytes = r.byte_length;
        }
        expect(count == 1000, "verified 1000 sample rows");
        expect(total_ops == 1490379, "C++ total ops matches Python exact 1490379");
        expect(total_missing_lb == 26898, "C++ total missing LB matches 26898");
        std::cout << "C++ verifier.hpp: ALL unit tests + 1000/1000 sample_submission cross-check PASSED"
                  << " (total_ops=" << total_ops << ", max_len=" << max_len
                  << ", max_bytes=" << max_bytes << ")\n";
    }

    return 0;
}
