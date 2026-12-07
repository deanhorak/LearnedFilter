#include "learnedfilter/paths.hpp"
#include <cmath>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
using namespace learnedfilter::paths;
void require(bool condition, const std::string& message) {
    if (!condition) throw std::runtime_error(message);
}
template<class Function> void rejects(Function function) {
    bool rejected = false;
    try { function(); } catch (const std::invalid_argument&) { rejected = true; }
    require(rejected, "Invalid input was accepted");
}
int main() try {
    Settings settings;
    std::array<unsigned, 4> sequence{2, 4, 7, 13};
    std::array<std::uint32_t, 5> keys{};
    require(context_keys(sequence, settings, keys) == 4, "Wrong context length");
    for (std::size_t d = 0; d < 4; ++d) {
        const auto decoded = decode_path(keys[d], settings);
        require(decoded == std::vector<unsigned>(sequence.end() - d - 1, sequence.end()), "Key round trip");
    }
    Fixed one(1); Adaptive adaptive;
    require(one.predict(sequence) == 0.5 && adaptive.predict(sequence) == 0.5, "Initial prediction");
    one.learn(sequence, 1); adaptive.learn(sequence, 1);
    // Root posterior is 2/3. Candidate is inactive: it must not affect prediction.
    require(std::abs(adaptive.predict(sequence) - 2.0 / 3) < 1e-14, "Candidate leaked into prediction");
    require(adaptive.records()[0].second.utility == 0, "Current label leaked into candidate score");
    const auto records_before = adaptive.records();
    const auto bytes_before = adaptive.bytes();
    for (int i = 0; i < 20; ++i) adaptive.predict(sequence);
    require(adaptive.records()[0].second.counts.one == records_before[0].second.counts.one &&
            adaptive.bytes() == bytes_before && adaptive.counters().trials == 1, "Prediction changed learned state");
    rejects([&] { adaptive.learn(sequence, 2); });
    auto invalid = sequence; invalid[0] = 16;
    rejects([&] { adaptive.learn(invalid, 0); });
    require(adaptive.counters().trials == 1, "Invalid example changed state");
    Settings bad; bad.decay = 0;
    rejects([&] { Adaptive model(bad); });
    rejects([&] { Fixed model(5); });
    // Analytic fixed-context posterior after one positive example.
    require(std::abs(one.predict(sequence) - 7.0 / 9) < 1e-14, "Fixed backoff posterior");

    // A small two-event task tests recruitment, budget bounds, and maintenance.
    Settings small; small.alphabet = 2; small.depth = 2;
    small.active_budget = 4; small.candidate_budget = 4;
    small.stale_trials = 256; small.maintenance_period = 16;
    Adaptive learner(small);
    auto growth_settings = small; growth_settings.remove = false;
    Adaptive growth(growth_settings);
    std::mt19937 rng(126);
    unsigned correct = 0;
    for (unsigned i = 0; i < 6000; ++i) {
        std::array<unsigned, 2> x{unsigned(rng() % 2u), unsigned(rng() % 2u)};
        const unsigned y = x[0] ^ x[1];
        if (i >= 5000) correct += unsigned(learner.predict(x) >= 0.5) == y;
        learner.learn(x, y); growth.learn(x, y);
        require(learner.active_paths() <= 4 && learner.candidates() <= 4, "Budget overflow");
        require(learner.bytes() <= learner.peak_bytes(), "Bad allocation peak");
    }
    require(correct > 950 && learner.counters().promotions > 0, "Failed to learn XOR context paths");
    // Never revisit event 0. Old paths should expire in adaptive but not grow-only.
    std::array<unsigned, 2> repeated{1, 1};
    for (unsigned i = 0; i < 2000; ++i) { learner.learn(repeated, 0); growth.learn(repeated, 0); }
    require(learner.counters().stale_removals > 0, "Unused active paths did not expire");
    require(learner.counters().utility_removals > 0, "Redundant active paths did not retire");
    require(growth.counters().stale_removals == 0 && growth.counters().utility_removals == 0 &&
            growth.counters().replacements == 0, "Grow-only ablation removed structure");
    require(learner.active_paths() + learner.candidates() < growth.active_paths() + growth.candidates(),
            "Removal did not reduce retained structure");
    std::cout << "Path learning correctness checks passed\n";
    return 0;
} catch (const std::exception& error) { std::cerr << error.what() << '\n'; return 1; }
