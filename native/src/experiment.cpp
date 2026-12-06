#include "learnedfilter/bundle.hpp"
#include "learnedfilter/baselines.hpp"
#include "learnedfilter/corpus.hpp"

#include <algorithm>
#include <chrono>
#include <cmath>
#include <ctime>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <numeric>
#include <random>
#include <set>
#include <stdexcept>
#include <string>
#include <thread>
#ifdef __linux__
#include <sys/resource.h>
#endif

namespace lf = learnedfilter;
using Clock = std::chrono::steady_clock;
using Seconds = std::chrono::duration<double>;
using Options = std::map<std::string, std::string>;

std::string option(const Options& o, const std::string& k, const std::string& fallback = "") {
    auto it = o.find(k);
    if (it != o.end()) return it->second;
    if (!fallback.empty()) return fallback;
    throw std::invalid_argument("Missing --" + k);
}
std::size_t count(const Options& o, const std::string& k, std::size_t fallback) {
    auto s = option(o, k, std::to_string(fallback));
    if (s.empty() || s.find_first_not_of("0123456789") != std::string::npos)
        throw std::invalid_argument("Invalid integer --" + k);
    return std::stoull(s);
}
lf::Mode mode(const std::string& s) {
    if (s == "dense") return lf::Mode::Dense;
    if (s == "accepted") return lf::Mode::Accepted;
    if (s == "sparse") return lf::Mode::Sparse;
    if (s == "hybrid") return lf::Mode::Hybrid;
    throw std::invalid_argument("Unknown mode");
}
std::vector<float> thresholds(const lf::Bundle& b, const Options& o) {
    const auto text = option(o, "lambda", "0");
    std::size_t consumed = 0;
    const auto lambda = std::stof(text, &consumed);
    if (consumed != text.size() || !std::isfinite(lambda) || lambda < 0)
        throw std::invalid_argument("Invalid lambda");
    auto t = b.threshold_scales;
    for (auto& value : t) value *= lambda;
    return t;
}
std::ofstream output(const std::string& path) {
    if (std::filesystem::exists(path)) throw std::runtime_error("Refusing overwrite: " + path);
    std::ofstream f(path, std::ios::binary);
    f.exceptions(std::ios::badbit | std::ios::failbit);
    f << std::setprecision(17);
    return f;
}
std::size_t prediction(std::span<const float> logits) {
    if (!std::all_of(logits.begin(), logits.end(), [](float x) { return std::isfinite(x); }))
        throw std::runtime_error("Non-finite inference output");
    return std::max_element(logits.begin(), logits.end()) - logits.begin();
}
struct Replay {
    const lf::Corpus& corpus;
    lf::Frontend frontend;
    lf::PCM pcm{};
    lf::Frame frame{};
    std::size_t index{};
    Replay(const lf::Corpus& c, const lf::Bundle& b) : corpus(c), frontend(b.frontend) {}
    void load(std::size_t i) {
        index = i;
        if (corpus.pcm()) std::copy_n(corpus.clip(i), pcm.size(), pcm.begin());
    }
    std::span<const float> at(std::size_t t) {
        if (corpus.pcm()) { frontend.frame(pcm, t, frame); return frame; }
        return {corpus.clip(index) + t * 40, 40};
    }
};

struct Engine {
    std::unique_ptr<lf::Filter> recurrent;
    std::unique_ptr<lf::Baseline> baseline;
    Engine(const Options& o, const lf::Bundle& b) {
        if (o.contains("baseline")) baseline = std::make_unique<lf::Baseline>(o.at("baseline"));
        else {
            const auto selected = mode(option(o, "mode", "dense"));
            if (selected == lf::Mode::Hybrid && !o.contains("crossover"))
                throw std::invalid_argument("Hybrid requires an explicit measured crossover");
            recurrent = std::make_unique<lf::Filter>(b.weights, selected, thresholds(b, o),
                         count(o, "crossover", 0), count(o, "rebuild", 0));
        }
    }
    void reset() { if (baseline) baseline->reset(); else recurrent->reset(); }
    void step(std::span<const float> x) { if (baseline) baseline->step(x); else recurrent->step(x); }
    std::span<const float> logits() { return baseline ? baseline->logits() : recurrent->logits(); }
    std::size_t changed_count() const { return recurrent ? recurrent->changed_count() : 0; }
    bool used_dense() const { return recurrent && recurrent->used_dense(); }
    std::size_t state_bytes() const { return baseline ? baseline->state_bytes() : recurrent->state_bytes(); }
};

void evaluate(const Options& o, const lf::Bundle& b, const lf::Corpus& c) {
    Engine f(o, b);
    Replay replay(c, b);
    const auto n = std::min(c.clips, count(o, "limit", c.clips));
    if (!n) throw std::invalid_argument("Evaluation requires at least one clip");
    std::vector<std::size_t> histogram(b.threshold_scales.size() + 1);
    std::size_t correct = 0, fallback = 0;
    auto predictions = output(option(o, "out") + ".csv");
    const bool save_logits = option(o, "logits", "0") == "1";
    predictions << "index,target,predicted";
    if (save_logits) for (std::size_t j = 0; j < f.logits().size(); ++j) predictions << ",logit_" << j;
    predictions << '\n';
    const auto start = Clock::now();
    for (std::size_t i = 0; i < n; ++i) {
        replay.load(i); f.reset();
        for (std::size_t t = 0; t < 98; ++t) {
            f.step(replay.at(t)); ++histogram[f.changed_count()]; fallback += f.used_dense();
        }
        const auto logits = f.logits();
        const auto p = prediction(logits); correct += p == c.labels[i];
        predictions << i << ',' << c.labels[i] << ',' << p;
        if (save_logits) for (auto value : logits) predictions << ',' << value;
        predictions << '\n';
    }
    auto json = output(option(o, "out") + ".json");
    json << "{\"clips\":" << n << ",\"correct\":" << correct
         << ",\"accuracy\":" << double(correct) / n
         << ",\"state_bytes\":" << f.state_bytes()
         << ",\"frames\":" << n * 98
         << ",\"seconds\":" << Seconds(Clock::now() - start).count()
         << ",\"dense_frames\":" << fallback << ",\"histogram\":[";
    for (std::size_t i = 0; i < histogram.size(); ++i) json << (i ? "," : "") << histogram[i];
    json << "]}\n";
}

void calibrate(const Options& o, const lf::Bundle& b, const lf::Corpus& c) {
    if (c.pcm()) throw std::invalid_argument("Calibration requires standardized features");
    lf::Filter f(b.weights, lf::Mode::Dense, thresholds(b, o));
    std::vector<double> mean(b.threshold_scales.size()), m2(mean.size());
    std::size_t n = 0;
    for (std::size_t i = 0; i < c.clips; ++i) {
        f.reset();
        for (std::size_t t = 0; t < 98; ++t) {
            f.step({c.clip(i) + 40 * t, 40}); ++n;
            for (std::size_t j = 0; j < mean.size(); ++j) {
                const double delta = f.joined()[j] - mean[j];
                mean[j] += delta / double(n);
                m2[j] += delta * (f.joined()[j] - mean[j]);
            }
        }
    }
    auto out = output(option(o, "out"));
    for (auto v : m2) {
        const float scale = v > 0 ? float(std::sqrt(v / double(n))) : 1.F;
        out.write(reinterpret_cast<const char*>(&scale), sizeof(scale));
    }
    std::cout << "{\"frames\":" << n << "}\n";
}

void audit(const Options& o, const lf::Bundle& b, const lf::Corpus& c) {
    const auto& w = b.weights;
    const auto n = std::min(c.clips, count(o, "limit", 128));
    std::vector<std::size_t> order(c.clips);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(20261206);
    std::shuffle(order.begin(), order.end(), rng);
    auto out = output(option(o, "out"));
    out << "mode,case,max_state_error,max_logit_error,max_invariant_error,prediction_disagreements\n";
    for (const auto& name : {"dense", "accepted", "sparse", "hybrid"}) {
        lf::Filter f(w, mode(name), std::vector<float>(w.inputs + w.hidden, 0),
                     count(o, "crossover", 0), count(o, "rebuild", 0));
        Replay replay(c, b);
        std::vector<double> h(w.hidden), next(w.hidden), joined(w.inputs + w.hidden), logits(w.classes), sum(w.hidden);
        lf::Frame synthetic{};
        for (std::size_t example = 0; example < n + 4; ++example) {
            f.reset(); std::fill(h.begin(), h.end(), 0);
            std::fill(sum.begin(), sum.end(), 0);
            if (example >= 4) replay.load(order[example - 4]);
            double state_error = 0, invariant_error = 0, logit_error = 0;
            for (std::size_t t = 0; t < 98; ++t) {
                std::span<const float> x;
                if (example >= 4) x = replay.at(t);
                else {
                    for (std::size_t j = 0; j < 40; ++j)
                        synthetic[j] = example == 0 ? 0.F : example == 1 ? float(t) * .001F :
                            example == 2 ? (t % 2 ? 1.F : -1.F) : .1F * std::sin(float(t * 41 + j));
                    x = synthetic;
                }
                std::copy(x.begin(), x.end(), joined.begin());
                std::copy(h.begin(), h.end(), joined.begin() + 40);
                for (std::size_t i = 0; i < w.hidden; ++i) {
                    double affine = w.bias[i];
                    for (std::size_t j = 0; j < joined.size(); ++j) affine += w.matrix[j * w.hidden + i] * joined[j];
                    next[i] = (1. - w.leak) * h[i] + w.leak * std::tanh(affine);
                    if (!w.gate_bias.empty()) {
                        const double gate = 1. / (1. + std::exp(-(affine + w.gate_bias[i] - w.bias[i])));
                        next[i] = gate * h[i] + (w.zeta * (1. - gate) + w.nu) * std::tanh(affine);
                    }
                    sum[i] += next[i];
                }
                h.swap(next); f.step(x);
                for (std::size_t i = 0; i < w.hidden; ++i) {
                    state_error = std::max(state_error, std::abs(f.hidden()[i] - h[i]));
                    if (mode(name) != lf::Mode::Dense) {
                        double affine = w.bias[i];
                        for (std::size_t j = 0; j < joined.size(); ++j)
                            affine += double(w.matrix[j * w.hidden + i]) * f.accepted()[j];
                        invariant_error = std::max(invariant_error, std::abs(f.accumulator()[i] - affine));
                    }
                }
            }
            auto actual = f.logits();
            for (std::size_t label = 0; label < w.classes; ++label) {
                logits[label] = w.readout_bias[label];
                for (std::size_t i = 0; i < w.hidden; ++i)
                    logits[label] += w.readout[label * w.hidden + i] * (w.mean_pooling ? sum[i] / 98. : h[i]);
                logit_error = std::max(logit_error, std::abs(actual[label] - logits[label]));
            }
            const auto p = std::size_t(std::max_element(logits.begin(), logits.end()) - logits.begin());
            out << name << ',' << (example < 4 ? "synthetic_" : "real_") << (example < 4 ? example : order[example - 4])
                << ',' << state_error << ',' << logit_error << ',' << invariant_error << ',' << (prediction(actual) != p) << '\n';
        }
    }
}

void sweep(const Options& o, const lf::Bundle& b) {
    const auto width = b.threshold_scales.size(), iterations = count(o, "iterations", 20000);
    if (!iterations) throw std::invalid_argument("Zero iterations");
    std::vector<float> x(width), zero(width);
    std::mt19937 rng(20261206);
    std::vector<std::size_t> activity(width + 1);
    std::iota(activity.begin(), activity.end(), 0);
    auto out = output(option(o, "out"));
    out << "block,changed,mode,nanoseconds,checksum\n";
    for (std::size_t block = 0; block < count(o, "blocks", 10); ++block) {
        std::shuffle(activity.begin(), activity.end(), rng);
        for (auto k : activity) {
            std::vector<std::string> names{"dense", "accepted", "sparse"};
            std::shuffle(names.begin(), names.end(), rng);
            for (const auto& name : names) {
                lf::Filter f(b.weights, mode(name), zero);
                std::fill(x.begin(), x.end(), 0);
                for (std::size_t j = 0; j < k; ++j) x[j] = 1;
                for (int i = 0; i < 100; ++i) f.update_affine(x);
                const auto start = Clock::now();
                for (std::size_t i = 0; i < iterations; ++i) {
                    for (std::size_t j = 0; j < k; ++j) x[j] = i % 2 ? 1.F : -1.F;
                    f.update_affine(x);
                }
                const double ns = Seconds(Clock::now() - start).count() * 1e9 / iterations;
                out << block << ',' << k << ',' << name << ',' << ns << ',' << f.accumulator()[0] << '\n';
            }
        }
    }
}

double percentile(std::vector<double> data, double q) {
    if (data.empty()) return 0;
    const auto index = std::size_t(std::ceil(q * data.size())) - 1;
    std::nth_element(data.begin(), data.begin() + index, data.end());
    return data[index];
}
double unix_seconds() {
    return Seconds(std::chrono::system_clock::now().time_since_epoch()).count();
}

void benchmark(const Options& o, const lf::Bundle& b, const lf::Corpus& c) {
    if (std::filesystem::exists(option(o, "out")) ||
        std::filesystem::exists(option(o, "out") + ".latency.bin"))
        throw std::runtime_error("Refusing benchmark output overwrite");
    const auto pacing = option(o, "paced", "0");
    if (pacing != "0" && pacing != "1") throw std::invalid_argument("--paced must be 0 or 1");
    const bool paced = pacing == "1";
    const auto clips = count(o, "clips", 180);
    if (!clips || clips > 10000000) throw std::invalid_argument("Invalid clip count");
    Engine f(o, b);
    Replay replay(c, b);
    std::vector<std::size_t> order(c.clips);
    std::iota(order.begin(), order.end(), 0);
    std::mt19937 rng(static_cast<unsigned>(count(o, "seed", 20261206)));
    std::shuffle(order.begin(), order.end(), rng);
    const auto warmup = count(o, "warmup", 0);
    const auto warm_start = Clock::now();
    for (std::size_t i = 0; i < 100 || Seconds(Clock::now() - warm_start).count() < warmup; ++i) {
        if (paced && warmup && i >= warmup) break;
        if (paced && warmup) std::this_thread::sleep_until(warm_start + std::chrono::seconds(i));
        replay.load(order[i % order.size()]); f.reset();
        for (std::size_t t = 0; t < 98; ++t) {
            if (paced && warmup) std::this_thread::sleep_until(warm_start + std::chrono::seconds(i)
                + std::chrono::milliseconds(25 + t * 10));
            f.step(replay.at(t));
        }
        (void)f.logits();
    }
    if (paced && warmup) std::this_thread::sleep_until(warm_start + std::chrono::seconds(warmup));
    // All allocation, corpus loading and warmup occur before this measured interval.
    std::vector<double> latency(clips * 98), service(clips * 98), resets(clips);
    std::vector<std::size_t> labels(clips);
    const double unix_start = unix_seconds();
    const auto start = Clock::now(); const auto cpu_start = std::clock();
    for (std::size_t i = 0; i < clips; ++i) {
        if (paced) std::this_thread::sleep_until(start + std::chrono::seconds(i));
        const auto reset_start = Clock::now();
        replay.load(order[i % order.size()]); f.reset();
        resets[i] = Seconds(Clock::now() - reset_start).count();
        for (std::size_t t = 0; t < 98; ++t) {
            const auto available = start + std::chrono::seconds(i) + std::chrono::milliseconds(25 + t * 10);
            if (paced) std::this_thread::sleep_until(available);
            const auto begin = Clock::now();
            f.step(replay.at(t));
            if (t == 97) labels[i] = prediction(f.logits());
            const auto end = Clock::now();
            service[i * 98 + t] = Seconds(end - begin).count();
            latency[i * 98 + t] = Seconds(end - (paced ? available : begin)).count();
        }
    }
    if (paced) std::this_thread::sleep_until(start + std::chrono::seconds(clips));
    const double cpu_seconds = double(std::clock() - cpu_start) / CLOCKS_PER_SEC;
    const double elapsed = Seconds(Clock::now() - start).count(), unix_end = unix_seconds();
    long peak_rss_kib = -1;
#ifdef __linux__
    rusage usage{};
    if (getrusage(RUSAGE_SELF, &usage)) throw std::runtime_error("Cannot read process resource usage");
    peak_rss_kib = usage.ru_maxrss;
#endif
    auto out = output(option(o, "out"));
    const auto misses = std::count_if(latency.begin(), latency.end(), [](double x) { return x > .010; });
    out << "{\"clips\":" << clips << ",\"paced\":" << (paced ? "true" : "false")
        << ",\"pcm_frontend\":" << (c.pcm() ? "true" : "false")
        << ",\"unix_start\":" << unix_start << ",\"unix_end\":" << unix_end
        << ",\"seconds\":" << elapsed << ",\"cpu_seconds\":" << cpu_seconds
        << ",\"clips_per_second\":" << clips / elapsed
        << ",\"p50_seconds\":" << percentile(latency, .5)
        << ",\"p99_seconds\":" << percentile(latency, .99)
        << ",\"service_p99_seconds\":" << percentile(service, .99)
        << ",\"deadline_misses\":" << misses
        << ",\"reset_total_seconds\":" << std::accumulate(resets.begin(), resets.end(), 0.)
        << ",\"checksum\":" << std::accumulate(labels.begin(), labels.end(), std::size_t(0))
        << ",\"state_bytes\":" << f.state_bytes()
        << ",\"peak_rss_kib\":" << peak_rss_kib
        << ",\"warmup_seconds_requested\":" << warmup << "}\n";
    auto raw = output(option(o, "out") + ".latency.bin");
    raw.write(reinterpret_cast<const char*>(latency.data()), latency.size() * sizeof(double));
}

int main(int argc, char** argv) {
    try {
        if (argc < 2 || argc % 2) throw std::invalid_argument("Usage: learnedfilter_experiment evaluate|calibrate|audit|sweep|benchmark --key value ...");
        Options o;
        const std::set<std::string> allowed{"model", "data", "out", "mode", "lambda", "crossover",
            "rebuild", "limit", "iterations", "blocks", "paced", "clips", "seed", "baseline", "logits", "warmup"};
        for (int i = 2; i < argc; i += 2) {
            const std::string key = argv[i];
            if (!key.starts_with("--") || !allowed.contains(key.substr(2)) ||
                !o.emplace(key.substr(2), argv[i + 1]).second)
                throw std::invalid_argument("Invalid or repeated option");
        }
        const auto b = lf::load_bundle(option(o, "model"));
        const std::string command = argv[1];
        if (command == "sweep") { sweep(o, b); return 0; }
        const auto c = lf::load_corpus(option(o, "data"));
        if (command == "evaluate") evaluate(o, b, c);
        else if (command == "calibrate") calibrate(o, b, c);
        else if (command == "audit") audit(o, b, c);
        else if (command == "benchmark") benchmark(o, b, c);
        else throw std::invalid_argument("Unknown command");
    } catch (const std::exception& error) {
        std::cerr << error.what() << '\n'; return 1;
    }
}
