#include "learnedfilter/paths.hpp"
#include <algorithm>
#include <cmath>
#include <limits>
#include <stdexcept>

namespace learnedfilter::paths {
void Settings::validate() const {
    if (alphabet < 2 || alphabet > 16 || depth < 1 || depth > 5 ||
        !active_budget || !candidate_budget || !min_visits || !stale_trials ||
        !maintenance_period || !std::isfinite(decay) || decay <= 0 || decay > 1 ||
        !std::isfinite(prior) || prior <= 0 || !std::isfinite(utility_rate) ||
        utility_rate <= 0 || utility_rate > 1 || !std::isfinite(rent) || rent <= 0)
        throw std::invalid_argument("Invalid path settings");
}
double Counts::probability(double backoff, double prior) const {
    return (one + prior * backoff) / (zero + one + prior);
}
void Counts::learn(unsigned label, double decay) {
    zero *= decay; one *= decay;
    if (label) one += 1; else zero += 1;
}
std::size_t context_keys(std::span<const unsigned> sequence, const Settings& s,
                         std::span<std::uint32_t> output) {
    const auto n = std::min<std::size_t>(sequence.size(), s.depth);
    if (output.size() < n) throw std::invalid_argument("Path key buffer too small");
    for (const auto token : sequence)
        if (token >= s.alphabet) throw std::invalid_argument("Event outside alphabet");
    std::uint32_t code = 0, offset = 1, width = s.alphabet;
    for (std::size_t d = 0; d < n; ++d) {
        code = code * s.alphabet + sequence[sequence.size() - 1 - d];
        output[d] = offset + code;
        offset += width; width *= s.alphabet;
    }
    return n;
}
std::vector<unsigned> decode_path(std::uint32_t key, const Settings& s) {
    if (!key) return {};
    std::uint32_t offset = 1, width = s.alphabet;
    for (std::size_t depth = 1; depth <= s.depth; ++depth) {
        if (key >= offset && key < offset + width) {
            std::vector<unsigned> result;
            auto code = key - offset;
            for (std::size_t j = 0; j < depth; ++j) {
                result.push_back(code % s.alphabet); code /= s.alphabet;
            }
            return result; // Chronological order: oldest to newest.
        }
        offset += width; width *= s.alphabet;
    }
    throw std::invalid_argument("Invalid path key");
}
Adaptive::Adaptive(Settings settings)
    : s_(settings), records_(0, std::hash<std::uint32_t>{}, std::equal_to<std::uint32_t>{},
                             CountingAllocator<Item>{&allocation_}) {
    s_.validate();
    records_.reserve(s_.active_budget + s_.candidate_budget);
}
double Adaptive::predict(std::span<const unsigned> sequence) const {
    std::array<std::uint32_t, 5> keys{};
    const auto n = context_keys(sequence, s_, keys);
    double probability = root_.probability(0.5, s_.prior);
    for (std::size_t d = 0; d < n; ++d) {
        ++counters_.lookups;
        const auto it = records_.find(keys[d]);
        if (it != records_.end() && it->second.active)
            probability = it->second.counts.probability(probability, s_.prior);
    }
    return probability;
}
void Adaptive::event(std::uint32_t key, const PathRecord& record, unsigned kind) {
    if (sink_) sink_({counters_.trials, key, record.utility, kind}, sink_context_);
}
void Adaptive::admit(std::span<const std::uint32_t> keys) {
    if (keys.empty()) return;
    for (std::size_t attempt = 0; attempt < keys.size(); ++attempt) {
        const auto key = keys[(counters_.trials - 1 + attempt) % keys.size()];
        ++counters_.lookups;
        if (records_.contains(key)) continue;
        if (candidates() >= s_.candidate_budget) {
            auto victim = records_.end();
            double lowest = std::numeric_limits<double>::infinity();
            for (auto it = records_.begin(); it != records_.end(); ++it) {
                ++counters_.maintenance_visits;
                if (it->second.active) continue;
                const auto& r = it->second;
                const double age = static_cast<double>(counters_.trials - r.last_seen);
                const double support = (r.counts.zero + r.counts.one) *
                    std::exp(-age / static_cast<double>(s_.stale_trials));
                if (support < lowest || (support == lowest &&
                    (victim == records_.end() || it->first < victim->first))) {
                    lowest = support; victim = it;
                }
            }
            if (victim == records_.end()) throw std::logic_error("No candidate to evict");
            records_.erase(victim); ++counters_.candidate_evictions;
        }
        PathRecord record; record.last_seen = counters_.trials;
        records_.emplace(key, record); ++counters_.proposals;
        return;
    }
}
void Adaptive::maintain() {
    if (!s_.remove || counters_.trials % s_.maintenance_period) return;
    for (auto it = records_.begin(); it != records_.end();) {
        ++counters_.maintenance_visits;
        const auto& r = it->second;
        const bool stale = counters_.trials - r.last_seen > s_.stale_trials;
        const bool unhelpful = r.active && r.visits - r.promoted_at_visit >= s_.min_visits &&
                              r.utility < s_.rent * 0.5;
        if (stale || unhelpful) {
            if (r.active) {
                --active_;
                if (stale) ++counters_.stale_removals; else ++counters_.utility_removals;
                event(it->first, r, stale ? 2 : 1);
            }
            it = records_.erase(it);
        } else ++it;
    }
}
void Adaptive::learn(std::span<const unsigned> sequence, unsigned label) {
    if (label > 1) throw std::invalid_argument("Path outcomes must be binary");
    std::array<std::uint32_t, 5> keys{};
    const auto n = context_keys(sequence, s_, keys);
    ++counters_.trials;
    admit({keys.data(), n});
    // Compute every candidate score from the model BEFORE the current label update.
    std::array<double, 5> gain{};
    double backoff = root_.probability(0.5, s_.prior);
    for (std::size_t d = 0; d < n; ++d) {
        ++counters_.lookups;
        const auto it = records_.find(keys[d]);
        if (it == records_.end()) continue;
        const double local = it->second.counts.probability(backoff, s_.prior);
        gain[d] = std::log(std::max(label ? local : 1 - local, 1e-15)) -
                  std::log(std::max(label ? backoff : 1 - backoff, 1e-15));
        if (it->second.active) backoff = local;
    }
    for (std::size_t d = 0; d < n; ++d) {
        ++counters_.lookups;
        const auto it = records_.find(keys[d]);
        if (it == records_.end()) continue;
        auto& r = it->second;
        r.utility += s_.utility_rate * (gain[d] - r.utility);
        r.counts.learn(label, s_.decay);
        ++r.visits; r.last_seen = counters_.trials;
    }
    root_.learn(label, s_.decay);
    maintain();
    for (std::size_t d = 0; d < n; ++d) {
        ++counters_.lookups;
        auto it = records_.find(keys[d]);
        if (it == records_.end() || it->second.active) continue;
        auto& r = it->second;
        if (r.visits < s_.min_visits || (s_.gain_gate && r.utility <= s_.rent)) continue;
        if (active_ >= s_.active_budget) {
            if (!s_.remove) continue;
            auto victim = records_.end();
            for (auto other = records_.begin(); other != records_.end(); ++other) {
                ++counters_.maintenance_visits;
                if (!other->second.active) continue;
                if (victim == records_.end() || other->second.utility < victim->second.utility ||
                    (other->second.utility == victim->second.utility && other->first < victim->first))
                    victim = other;
            }
            if (victim == records_.end() || r.utility <= victim->second.utility + s_.rent) continue;
            event(victim->first, victim->second, 3);
            records_.erase(victim); --active_; ++counters_.replacements;
        }
        r.active = true; r.promoted_at_visit = r.visits;
        ++active_; ++counters_.promotions; event(it->first, r, 0);
    }
}
std::size_t Adaptive::bytes() const { return sizeof(*this) + allocation_.current; }
std::size_t Adaptive::peak_bytes() const { return sizeof(*this) + allocation_.peak; }
std::vector<std::pair<std::uint32_t, PathRecord>> Adaptive::records() const {
    std::vector<std::pair<std::uint32_t, PathRecord>> result;
    for (const auto& item : records_) result.push_back(item);
    std::sort(result.begin(), result.end(), [](const auto& a, const auto& b) { return a.first < b.first; });
    return result;
}
Fixed::Fixed(std::uint32_t order, Settings settings) : s_(settings), order_(order) {
    s_.validate();
    if (order > s_.depth) throw std::invalid_argument("Fixed order exceeds maximum");
    std::size_t size = 1, width = 1;
    for (std::uint32_t d = 0; d < order; ++d) { width *= s_.alphabet; size += width; }
    counts_.resize(size);
}
double Fixed::predict(std::span<const unsigned> sequence) const {
    std::array<std::uint32_t, 5> keys{};
    const auto n = context_keys(sequence, s_, keys);
    double probability = counts_[0].probability(0.5, s_.prior);
    for (std::size_t d = 0; d < std::min<std::size_t>(n, order_); ++d)
        probability = counts_[keys[d]].probability(probability, s_.prior);
    return probability;
}
void Fixed::learn(std::span<const unsigned> sequence, unsigned label) {
    if (label > 1) throw std::invalid_argument("Path outcomes must be binary");
    std::array<std::uint32_t, 5> keys{};
    const auto n = context_keys(sequence, s_, keys);
    counts_[0].learn(label, s_.decay);
    for (std::size_t d = 0; d < std::min<std::size_t>(n, order_); ++d)
        counts_[keys[d]].learn(label, s_.decay);
}
} // namespace learnedfilter::paths
