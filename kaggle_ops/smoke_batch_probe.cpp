// Minimal clean-room C++20 probe used to verify sharded Kaggle batch execution.
// Reads ONLY puzzle IDs from shard_spec.json and verifies their presence in puzzles.csv
// without printing or emitting any puzzle targets/contents.

#include <bit>
#include <cstdint>
#include <fstream>
#include <iostream>
#include <omp.h>
#include <sstream>
#include <string>
#include <unordered_set>
#include <vector>

static std::vector<std::string> extract_json_string_array(const std::string& text, const std::string& key) {
    std::vector<std::string> out;
    auto kpos = text.find("\"" + key + "\"");
    if (kpos == std::string::npos) return out;
    auto bpos = text.find('[', kpos);
    auto epos = text.find(']', bpos);
    if (bpos == std::string::npos || epos == std::string::npos) return out;
    size_t i = bpos + 1;
    while (i < epos) {
        auto q1 = text.find('"', i);
        if (q1 == std::string::npos || q1 >= epos) break;
        auto q2 = text.find('"', q1 + 1);
        if (q2 == std::string::npos || q2 >= epos) break;
        out.push_back(text.substr(q1 + 1, q2 - q1 - 1));
        i = q2 + 1;
    }
    return out;
}

static std::string extract_json_string(const std::string& text, const std::string& key) {
    auto kpos = text.find("\"" + key + "\"");
    if (kpos == std::string::npos) return "";
    auto cpos = text.find(':', kpos);
    if (cpos == std::string::npos) return "";
    auto q1 = text.find('"', cpos + 1);
    if (q1 == std::string::npos) return "";
    auto q2 = text.find('"', q1 + 1);
    if (q2 == std::string::npos) return "";
    return text.substr(q1 + 1, q2 - q1 - 1);
}

int main(int argc, char** argv) {
    if (argc < 3) {
        std::cerr << "Usage: smoke_batch_probe <shard_spec.json> <output_json>\n";
        return 2;
    }
    std::ifstream sf(argv[1]);
    if (!sf) {
        std::cerr << "Failed to open shard spec\n";
        return 3;
    }
    std::ostringstream ss;
    ss << sf.rdbuf();
    std::string spec = ss.str();

    std::string puzzles_csv = extract_json_string(spec, "puzzles_csv");
    std::string batch_id = extract_json_string(spec, "batch_id");
    std::vector<std::string> shard_ids = extract_json_string_array(spec, "puzzle_ids");
    std::unordered_set<std::string> wanted(shard_ids.begin(), shard_ids.end());

    std::ifstream pf(puzzles_csv);
    if (!pf) {
        std::cerr << "Failed to open puzzles_csv: " << puzzles_csv << "\n";
        return 4;
    }
    std::string line;
    std::getline(pf, line); // header
    int matched = 0;
    uint64_t hash_acc = 0;
    while (std::getline(pf, line)) {
        auto comma = line.find(',');
        if (comma == std::string::npos) continue;
        std::string pid = line.substr(0, comma);
        if (wanted.count(pid)) {
            ++matched;
            hash_acc ^= static_cast<uint64_t>(std::popcount(static_cast<uint64_t>(line.size()))) + static_cast<uint64_t>(matched) * 131ULL;
        }
    }

    int max_threads = omp_get_max_threads();
    std::ofstream of(argv[2]);
    if (!of) {
        std::cerr << "Failed to open output file\n";
        return 5;
    }
    of << "{\n"
       << "  \"batch_id\": \"" << batch_id << "\",\n"
       << "  \"requested_puzzles\": " << shard_ids.size() << ",\n"
       << "  \"matched_puzzles\": " << matched << ",\n"
       << "  \"omp_max_threads\": " << max_threads << ",\n"
       << "  \"probe_checksum\": " << hash_acc << ",\n"
       << "  \"puzzle_ids\": [";
    for (size_t i = 0; i < shard_ids.size(); ++i) {
        if (i) of << ", ";
        of << "\"" << shard_ids[i] << "\"";
    }
    of << "]\n}\n";
    std::cout << "probe_ok matched=" << matched << "/" << shard_ids.size() << " threads=" << max_threads << "\n";
    return (matched == static_cast<int>(shard_ids.size())) ? 0 : 6;
}
