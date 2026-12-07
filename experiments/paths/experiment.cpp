#include "learnedfilter/paths.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

using namespace learnedfilter::paths;
namespace fs = std::filesystem;
struct Example { std::array<unsigned, 4> events; unsigned label, phase; };
struct Row {
    std::size_t end, correct, active, candidates, bytes, peak;
    double loss;
    Counters counters;
};
struct Result {
    std::string name;
    std::vector<double> predictions;
    std::vector<Row> curve;
    std::vector<Event> events;
    std::vector<std::pair<std::uint32_t, PathRecord>> records;
    double cpu_seconds{};
    std::size_t bytes{}, peak{}, contexts{};
    Counters counters;
};
double cpu_time() {
    timespec ts{};
    if (clock_gettime(CLOCK_THREAD_CPUTIME_ID, &ts)) throw std::runtime_error("CPU clock failed");
    return double(ts.tv_sec) + double(ts.tv_nsec) * 1e-9;
}
std::ofstream output(const fs::path& path) {
    std::ofstream out(path);
    out.exceptions(std::ios::badbit | std::ios::failbit);
    out << std::setprecision(17);
    return out;
}
std::vector<Example> generate(unsigned seed, std::size_t phase_trials) {
    std::mt19937 rng(seed);
    std::vector<Example> stream;
    stream.reserve(phase_trials * 3);
    for (unsigned phase = 0; phase < 3; ++phase) {
        for (std::size_t i = 0; i < phase_trials; ++i) {
            Example x{}; x.phase = phase;
            for (auto& event : x.events) event = rng() % 16;
            const auto last = x.events[3];
            const unsigned long_rule = phase == 1 ? 15 : 14;
            const unsigned random_rule = phase == 1 ? 14 : 15;
            const bool two_rule = phase == 1 ? last < 2 : (last == 12 || last == 13);
            if (last == long_rule) {
                x.events[1] = rng() % 2; x.events[2] = rng() % 2;
                x.label = x.events[1];
            } else if (last == random_rule) x.label = rng() % 2;
            else if (two_rule) x.label = x.events[2] % 2;
            else x.label = last % 2;
            // Exact 3/100 probability using rejection sampling (avoid modulo bias).
            if (last != random_rule) {
                std::uint32_t flip;
                do { flip = rng(); } while (flip >= 4294967200u);
                if (flip % 100 < 3) x.label ^= 1;
            }
            stream.push_back(x);
        }
    }
    return stream;
}
void log_event(const Event& event, void* context) {
    static_cast<std::vector<Event>*>(context)->push_back(event);
}
template<class Model> Result run(Model& model, const std::string& name,
                                const std::vector<Example>& stream) {
    Result result; result.name = name;
    result.predictions.resize(stream.size());
    result.curve.reserve((stream.size() + 999) / 1000);
    if constexpr (std::is_same_v<Model, Adaptive>) {
        result.events.reserve(stream.size());
        model.set_event_sink(log_event, &result.events);
    }
    std::size_t correct = 0; double loss = 0;
    const auto start = cpu_time();
    for (std::size_t i = 0; i < stream.size(); ++i) {
        const auto& x = stream[i];
        const double p = model.predict(x.events);
        result.predictions[i] = p;
        correct += unsigned(p >= 0.5) == x.label;
        loss -= std::log(std::max(x.label ? p : 1 - p, 1e-15));
        model.learn(x.events, x.label);
        if ((i + 1) % 1000 == 0 || i + 1 == stream.size()) {
            Row row{}; row.end = i + 1; row.correct = correct; row.loss = loss;
            row.bytes = model.bytes();
            if constexpr (std::is_same_v<Model, Adaptive>) {
                row.active = model.active_paths(); row.candidates = model.candidates();
                row.peak = model.peak_bytes(); row.counters = model.counters();
            } else row.peak = model.bytes();
            result.curve.push_back(row); correct = 0; loss = 0;
        }
    }
    result.cpu_seconds = cpu_time() - start;
    result.bytes = model.bytes();
    if constexpr (std::is_same_v<Model, Adaptive>) {
        result.peak = model.peak_bytes(); result.counters = model.counters();
        result.records = model.records();
        result.contexts = model.active_paths();
        model.set_event_sink(nullptr, nullptr);
    } else { result.peak = model.bytes(); result.contexts = model.contexts(); }
    return result;
}
void counters_json(std::ostream& out, const Counters& c) {
    out << "{\"trials\":" << c.trials << ",\"proposals\":" << c.proposals
        << ",\"promotions\":" << c.promotions << ",\"utility_removals\":" << c.utility_removals
        << ",\"stale_removals\":" << c.stale_removals << ",\"replacements\":" << c.replacements
        << ",\"candidate_evictions\":" << c.candidate_evictions << ",\"lookups\":" << c.lookups
        << ",\"maintenance_visits\":" << c.maintenance_visits << "}";
}
int main(int argc, char** argv) try {
    unsigned seed = 0; std::size_t phase_trials = 30000; fs::path destination;
    for (int i = 1; i < argc; ++i) {
        const std::string arg = argv[i];
        if (i + 1 >= argc) throw std::invalid_argument("Missing argument value");
        const std::string value = argv[++i];
        if (arg == "--seed") seed = std::stoul(value);
        else if (arg == "--phase-trials") phase_trials = std::stoull(value);
        else if (arg == "--out") destination = value;
        else throw std::invalid_argument("Unknown argument: " + arg);
    }
    if (!seed || !phase_trials || phase_trials > 10000000 || destination.empty())
        throw std::invalid_argument("Usage: learnedfilter_paths_experiment --seed N --out NEW_DIR [--phase-trials 30000]");
    if (!fs::create_directories(destination)) throw std::runtime_error("Output directory already exists");
    const auto stream = generate(seed, phase_trials);
    std::vector<Result> results;
    for (unsigned order = 0; order <= 4; ++order) {
        Fixed model(order);
        results.push_back(run(model, order ? "fixed" + std::to_string(order) : "root", stream));
    }
    Settings settings;
    { Adaptive model(settings); results.push_back(run(model, "adaptive", stream)); }
    settings.remove = false;
    { Adaptive model(settings); results.push_back(run(model, "grow_only", stream)); }
    settings.gain_gate = false;
    { Adaptive model(settings); results.push_back(run(model, "support_only", stream)); }

    auto predictions = output(destination / "predictions.csv");
    predictions << "trial,phase,event0,event1,event2,event3,label";
    for (const auto& r : results) predictions << ',' << r.name;
    predictions << '\n';
    for (std::size_t i = 0; i < stream.size(); ++i) {
        predictions << i + 1 << ',' << stream[i].phase;
        for (auto token : stream[i].events) predictions << ',' << token;
        predictions << ',' << stream[i].label;
        for (const auto& r : results) predictions << ',' << r.predictions[i];
        predictions << '\n';
    }
    auto curve = output(destination / "learning.csv");
    curve << "model,end,correct,log_loss_sum,active,candidates,bytes,peak_bytes,promotions,utility_removals,stale_removals,replacements,candidate_evictions,lookups,maintenance_visits\n";
    auto events = output(destination / "events.csv");
    events << "model,trial,key,utility,kind\n";
    auto metadata = output(destination / "models.json");
    metadata << "{\"seed\":" << seed << ",\"phase_trials\":" << phase_trials << ",\"models\":{\n";
    for (std::size_t j = 0; j < results.size(); ++j) {
        const auto& r = results[j];
        for (const auto& row : r.curve)
            curve << r.name << ',' << row.end << ',' << row.correct << ',' << row.loss << ','
                  << row.active << ',' << row.candidates << ',' << row.bytes << ',' << row.peak << ','
                  << row.counters.promotions << ',' << row.counters.utility_removals << ','
                  << row.counters.stale_removals << ',' << row.counters.replacements << ','
                  << row.counters.candidate_evictions << ',' << row.counters.lookups << ','
                  << row.counters.maintenance_visits << '\n';
        for (const auto& event : r.events)
            events << r.name << ',' << event.trial << ',' << event.key << ',' << event.utility << ',' << event.kind << '\n';
        metadata << '"' << r.name << "\":{\"cpu_seconds\":" << r.cpu_seconds
                 << ",\"bytes\":" << r.bytes << ",\"peak_bytes\":" << r.peak
                 << ",\"contexts\":" << r.contexts << ",\"counters\":";
        counters_json(metadata, r.counters);
        metadata << ",\"records\":[";
        for (std::size_t k = 0; k < r.records.size(); ++k) {
            const auto& [key, record] = r.records[k];
            metadata << (k ? "," : "") << "{\"key\":" << key << ",\"path\":[";
            auto path = decode_path(key, settings);
            for (std::size_t t = 0; t < path.size(); ++t) metadata << (t ? "," : "") << path[t];
            metadata << "],\"active\":" << (record.active ? "true" : "false")
                     << ",\"zero\":" << record.counts.zero << ",\"one\":" << record.counts.one
                     << ",\"utility\":" << record.utility << ",\"visits\":" << record.visits
                     << ",\"last_seen\":" << record.last_seen << ",\"promoted_at_visit\":"
                     << record.promoted_at_visit << '}';
        }
        metadata << "]}" << (j + 1 < results.size() ? ",\n" : "\n");
        std::cout << r.name << " cpu_s=" << r.cpu_seconds << " peak_bytes=" << r.peak
                  << " active=" << r.contexts << " promotions=" << r.counters.promotions << '\n';
    }
    metadata << "}}\n";
    return 0;
} catch (const std::exception& error) {
    std::cerr << error.what() << '\n'; return 1;
}
