#pragma once
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <span>
#include <unordered_map>
#include <vector>

namespace learnedfilter::paths {
struct Allocation {
    std::size_t current{}, peak{};
};
template<class T> struct CountingAllocator {
    using value_type = T;
    Allocation* state{};
    explicit CountingAllocator(Allocation* s = nullptr) : state(s) {}
    template<class U> CountingAllocator(const CountingAllocator<U>& other) : state(other.state) {}
    T* allocate(std::size_t n) {
        T* p = std::allocator<T>{}.allocate(n);
        state->current += n * sizeof(T);
        if (state->current > state->peak) state->peak = state->current;
        return p;
    }
    void deallocate(T* p, std::size_t n) noexcept {
        state->current -= n * sizeof(T);
        std::allocator<T>{}.deallocate(p, n);
    }
    template<class U> bool operator==(const CountingAllocator<U>& other) const { return state == other.state; }
};
struct Settings {
    std::uint32_t alphabet{16}, depth{4};
    std::size_t active_budget{64}, candidate_budget{128}, min_visits{24};
    std::size_t stale_trials{4096}, maintenance_period{64};
    double decay{0.99}, prior{2.0}, utility_rate{0.05}, rent{0.02};
    bool remove{true}, gain_gate{true};
    void validate() const;
};
struct Counts {
    double zero{}, one{};
    double probability(double backoff, double prior) const;
    void learn(unsigned label, double decay);
};
struct Counters {
    std::size_t trials{}, proposals{}, promotions{}, utility_removals{}, stale_removals{};
    std::size_t replacements{}, candidate_evictions{}, lookups{}, maintenance_visits{};
};
struct PathRecord {
    Counts counts;
    double utility{};
    std::size_t visits{}, last_seen{}, promoted_at_visit{};
    bool active{};
};
struct Event {
    std::size_t trial{};
    std::uint32_t key{};
    double utility{};
    unsigned kind{}; // 0 promote, 1 utility removal, 2 stale removal, 3 replacement
};
using EventSink = void (*)(const Event&, void*);

class Adaptive {
public:
    explicit Adaptive(Settings settings = {});
    Adaptive(const Adaptive&) = delete;
    Adaptive& operator=(const Adaptive&) = delete;
    double predict(std::span<const unsigned> sequence) const;
    void learn(std::span<const unsigned> sequence, unsigned label);
    std::size_t active_paths() const { return active_; }
    std::size_t candidates() const { return records_.size() - active_; }
    std::size_t bytes() const;
    std::size_t peak_bytes() const;
    const Counters& counters() const { return counters_; }
    const Settings& settings() const { return s_; }
    void set_event_sink(EventSink sink, void* context) { sink_ = sink; sink_context_ = context; }
    // Sorted exported records support inspection, not prediction or learning.
    std::vector<std::pair<std::uint32_t, PathRecord>> records() const;
private:
    using Item = std::pair<const std::uint32_t, PathRecord>;
    using Map = std::unordered_map<std::uint32_t, PathRecord, std::hash<std::uint32_t>,
                                   std::equal_to<std::uint32_t>, CountingAllocator<Item>>;
    Settings s_;
    Allocation allocation_;
    Map records_;
    Counts root_;
    mutable Counters counters_;
    std::size_t active_{};
    EventSink sink_{};
    void* sink_context_{};
    void maintain();
    void admit(std::span<const std::uint32_t> keys);
    void event(std::uint32_t key, const PathRecord& record, unsigned kind);
};

class Fixed {
public:
    explicit Fixed(std::uint32_t order, Settings settings = {});
    double predict(std::span<const unsigned> sequence) const;
    void learn(std::span<const unsigned> sequence, unsigned label);
    std::size_t bytes() const { return sizeof(*this) + counts_.capacity() * sizeof(Counts); }
    std::size_t contexts() const { return counts_.size(); }
private:
    Settings s_;
    std::uint32_t order_;
    std::vector<Counts> counts_;
};

// Index 0 is root. Suffixes are encoded most recent event first, one key per depth.
std::size_t context_keys(std::span<const unsigned> sequence, const Settings& s,
                         std::span<std::uint32_t> output);
std::vector<unsigned> decode_path(std::uint32_t key, const Settings& s);
} // namespace learnedfilter::paths
