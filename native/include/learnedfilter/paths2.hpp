#pragma once
#include "learnedfilter/paths.hpp"
#include <array>
#include <limits>

namespace learnedfilter::paths2 {
using paths::Counts;
using paths::Settings;
using paths::PathRecord;
using paths::Counters;
enum class Stage : unsigned { candidate, active, dormant };
struct Options {
    Settings common{};
    bool local{false}, directed{false}, retain{false};
    std::size_t proposal_period{8}, exploration_period{64}, dormant_budget{64};
    std::size_t dormant_trials{65536}, reactivation_visits{8};
    double error_threshold{0.12};
};
struct Record {
    PathRecord path{};
    Stage stage{Stage::candidate};
    double priority{};
    std::size_t position{}, expiry_position{}, retired_at{}, dormant_visits{};
};
struct Extra {
    std::size_t heap_comparisons{}, heap_repairs{}, opportunities{}, admissions{}, gated{}, retirements{};
    std::size_t reactivations{}, forgotten{}, dormant_scores{};
};
class Indexed {
public:
    explicit Indexed(Options options = {});
    Indexed(const Indexed&) = delete;
    Indexed& operator=(const Indexed&) = delete;
    double predict(std::span<const unsigned> x) const;
    void learn(std::span<const unsigned> x, unsigned label);
    std::size_t bytes() const { return sizeof(*this) + allocation_.current; }
    std::size_t peak_bytes() const { return sizeof(*this) + allocation_.peak; }
    std::size_t active_paths() const { return heaps_[1].size(); }
    std::size_t candidates() const { return heaps_[0].size(); }
    std::size_t dormant_paths() const { return heaps_[2].size(); }
    const Counters& counters() const { return counters_; }
    const Extra& extra() const { return extra_; }
    std::vector<std::pair<std::uint32_t, Record>> records() const;
    void verify() const; // Expensive structural invariant audit, outside experiments.
private:
    using Item = std::pair<const std::uint32_t, Record>;
    using Map = std::unordered_map<std::uint32_t, Record, std::hash<std::uint32_t>,
        std::equal_to<std::uint32_t>, paths::CountingAllocator<Item>>;
    struct Entry { std::uint32_t key; Record* record; };
    using Heap = std::vector<Entry, paths::CountingAllocator<Entry>>;
    struct Probe { double error{}; std::size_t visits{}; };
    Options o_;
    paths::Allocation allocation_{};
    Map records_;
    std::array<Heap, 4> heaps_;
    Counts root_{};
    std::array<Probe,16> probes_{};
    mutable Counters counters_{};
    mutable Extra extra_{};
    bool less(unsigned h, const Entry& a, const Entry& b) const;
    std::size_t& position(unsigned h, const Entry& entry);
    void exchange(unsigned h, std::size_t a, std::size_t b);
    void repair(unsigned h, std::size_t i);
    void push(unsigned h, std::uint32_t key);
    void erase_heap(unsigned h, std::uint32_t key);
    void forget(std::uint32_t key);
    void retire(std::uint32_t key, bool stale, bool replacement = false);
    void promote(std::uint32_t key);
    void admit(std::span<const std::uint32_t> keys);
    void maintain();
    void update_priority(std::uint32_t key);
};

// Conditional, fixed-share context mixture; see PLAN.md for precise attribution.
class Mixture {
public:
    Mixture();
    double predict(std::span<const unsigned> x) const;
    void learn(std::span<const unsigned> x, unsigned label);
    std::size_t bytes() const { return sizeof(*this) + nodes_.capacity()*sizeof(Node); }
private:
    struct Node { Counts counts{}; double weight{0.5}; };
    Settings settings_{};
    std::vector<Node> nodes_;
    std::size_t predictions(std::span<const unsigned> x, std::array<std::uint32_t,5>& keys,
                           std::array<double,5>& local, std::array<double,5>& mixed) const;
};
} // namespace learnedfilter::paths2
