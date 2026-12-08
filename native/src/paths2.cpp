#include "learnedfilter/paths2.hpp"
#include <algorithm>
#include <cmath>
#include <stdexcept>
#include <unordered_set>

namespace learnedfilter::paths2 {
Indexed::Indexed(Options options) : o_(options),
 records_(0, std::hash<std::uint32_t>{}, std::equal_to<std::uint32_t>{},
          paths::CountingAllocator<Item>(&allocation_)),
 heaps_{Heap{paths::CountingAllocator<Entry>(&allocation_)},
        Heap{paths::CountingAllocator<Entry>(&allocation_)},
        Heap{paths::CountingAllocator<Entry>(&allocation_)},
        Heap{paths::CountingAllocator<Entry>(&allocation_)}} {
    o_.common.validate();
    if (!o_.proposal_period || !o_.exploration_period || !o_.dormant_budget ||
        !o_.dormant_trials || !o_.reactivation_visits || o_.exploration_period%o_.proposal_period ||
        !std::isfinite(o_.error_threshold) ||
        o_.error_threshold < 0 || o_.error_threshold > 1 ||
        (o_.retain && !o_.local) || (o_.directed && !o_.local))
        throw std::invalid_argument("Invalid indexed path options");
    const auto n = o_.common.active_budget + o_.common.candidate_budget +
                   (o_.retain ? o_.dormant_budget : 0);
    records_.reserve(n);
    heaps_[0].reserve(o_.common.candidate_budget);
    heaps_[1].reserve(o_.common.active_budget);
    heaps_[2].reserve(o_.retain ? o_.dormant_budget : 0);
    heaps_[3].reserve(n);
}
std::size_t& Indexed::position(unsigned h, const Entry& entry) {
    return h == 3 ? entry.record->expiry_position : entry.record->position;
}
bool Indexed::less(unsigned h, const Entry& a, const Entry& b) const {
    ++extra_.heap_comparisons;
    const auto& x = *a.record; const auto& y = *b.record;
    if (h == 3) {
        const auto dx = x.path.last_seen + (x.stage == Stage::dormant ? o_.dormant_trials : o_.common.stale_trials);
        const auto dy = y.path.last_seen + (y.stage == Stage::dormant ? o_.dormant_trials : o_.common.stale_trials);
        return dx == dy ? a.key < b.key : dx < dy;
    }
    return x.priority == y.priority ? a.key < b.key : x.priority < y.priority;
}
void Indexed::exchange(unsigned h, std::size_t a, std::size_t b) {
    std::swap(heaps_[h][a], heaps_[h][b]);
    position(h, heaps_[h][a]) = a; position(h, heaps_[h][b]) = b;
}
void Indexed::repair(unsigned h, std::size_t i) {
    ++extra_.heap_repairs;
    auto& heap = heaps_[h];
    while (i && less(h, heap[i], heap[(i-1)/2])) { exchange(h, i, (i-1)/2); i = (i-1)/2; }
    while (2*i+1 < heap.size()) {
        auto child = 2*i+1;
        if (child+1 < heap.size() && less(h, heap[child+1], heap[child])) ++child;
        if (!less(h, heap[child], heap[i])) break;
        exchange(h, i, child); i = child;
    }
}
void Indexed::push(unsigned h, std::uint32_t key) {
    ++counters_.lookups;
    Entry entry{key, &records_.at(key)};
    position(h, entry) = heaps_[h].size(); heaps_[h].push_back(entry);
    repair(h, heaps_[h].size()-1);
}
void Indexed::erase_heap(unsigned h, std::uint32_t key) {
    ++counters_.lookups;
    auto& heap = heaps_[h]; const auto i = position(h, Entry{key, &records_.at(key)});
    if (i >= heap.size() || heap[i].key != key) throw std::logic_error("Corrupt heap position");
    if (i+1 != heap.size()) { heap[i] = heap.back(); position(h, heap[i]) = i; }
    heap.pop_back(); if (i < heap.size()) repair(h, i);
}
void Indexed::forget(std::uint32_t key) {
    const auto stage = records_.at(key).stage;
    erase_heap(unsigned(stage), key); erase_heap(3, key);
    records_.erase(key);
    if (stage == Stage::dormant) ++extra_.forgotten;
}
void Indexed::update_priority(std::uint32_t key) {
    auto& r = records_.at(key);
    if (r.stage == Stage::active) r.priority = r.path.utility;
    else if (r.stage == Stage::candidate)
        r.priority = std::log(r.path.counts.zero+r.path.counts.one) +
                     double(r.path.last_seen)/double(o_.common.stale_trials);
    // Dormant priority is fixed at retirement; visits do not strengthen its evidence.
    repair(unsigned(r.stage), r.position); repair(3, r.expiry_position);
}
void Indexed::retire(std::uint32_t key, bool stale, bool replacement) {
    if (replacement) ++counters_.replacements;
    else if (stale) ++counters_.stale_removals;
    else ++counters_.utility_removals;
    if (!o_.retain) { forget(key); return; }
    if (dormant_paths() >= o_.dormant_budget) forget(heaps_[2][0].key);
    auto& r = records_.at(key);
    erase_heap(1, key);
    r.stage = Stage::dormant; r.path.active = false;
    r.retired_at = counters_.trials; r.dormant_visits = 0; r.path.utility = 0;
    r.priority = std::log(r.path.counts.zero+r.path.counts.one) +
                 double(r.retired_at)/double(o_.dormant_trials);
    push(2, key); repair(3, r.expiry_position); ++extra_.retirements;
}
void Indexed::promote(std::uint32_t key) {
    auto& r = records_.at(key);
    const bool dormant = r.stage == Stage::dormant;
    erase_heap(unsigned(r.stage), key);
    r.stage = Stage::active; r.path.active = true;
    r.path.promoted_at_visit = r.path.visits; r.priority = r.path.utility;
    push(1, key); repair(3, r.expiry_position); ++counters_.promotions;
    if (dormant) ++extra_.reactivations;
}
void Indexed::admit(std::span<const std::uint32_t> keys) {
    if (keys.empty()) return;
    const auto rotation = o_.local ? extra_.admissions++ : counters_.trials-1;
    for (std::size_t i=0; i<keys.size(); ++i) {
        const auto key = keys[(rotation+i)%keys.size()]; ++counters_.lookups;
        if (records_.contains(key)) continue;
        if (candidates() >= o_.common.candidate_budget) {
            forget(heaps_[0][0].key); ++counters_.candidate_evictions;
        }
        Record r; r.path.last_seen = counters_.trials;
        r.priority = -std::numeric_limits<double>::infinity();
        records_.emplace(key,r); push(0,key); push(3,key); ++counters_.proposals;
        return;
    }
}
void Indexed::maintain() {
    if (!o_.common.remove) return;
    if (!o_.local) {
        if (counters_.trials % o_.common.maintenance_period) return;
        // Only this equivalence control retains version 1's periodic full scan.
        for (auto it=records_.begin(); it!=records_.end();) {
            ++counters_.maintenance_visits;
            const auto key = it->first; const auto r = it->second.path; ++it;
            const bool stale = counters_.trials-r.last_seen > o_.common.stale_trials;
            const bool unhelpful = r.active && r.visits-r.promoted_at_visit >= o_.common.min_visits &&
                                  r.utility < o_.common.rent*0.5;
            if (stale || unhelpful) {
                if (r.active) retire(key,stale); else forget(key);
            }
        }
    } else if (!heaps_[3].empty()) {
        ++counters_.maintenance_visits;
        const auto key = heaps_[3][0].key; const auto& r=records_.at(key);
        const auto ttl = r.stage==Stage::dormant ? o_.dormant_trials : o_.common.stale_trials;
        if (counters_.trials-r.path.last_seen > ttl) {
            if (r.path.active) retire(key,true); else forget(key);
        }
    }
}
double Indexed::predict(std::span<const unsigned> x) const {
    std::array<std::uint32_t,5> keys{};
    const auto n=paths::context_keys(x,o_.common,keys);
    double p=root_.probability(0.5,o_.common.prior);
    for (std::size_t d=0; d<n; ++d) {
        ++counters_.lookups; const auto it=records_.find(keys[d]);
        if (it!=records_.end() && it->second.path.active)
            p=it->second.path.counts.probability(p,o_.common.prior);
    }
    return p;
}
void Indexed::learn(std::span<const unsigned> x, unsigned label) {
    if (label>1) throw std::invalid_argument("Binary outcomes required");
    std::array<std::uint32_t,5> keys{};
    const auto n=paths::context_keys(x,o_.common,keys);
    // Admission uses only old error evidence; the present label never gates admission.
    const double p=o_.directed ? predict(x) : 0.5;
    ++counters_.trials;
    bool allowed=!o_.local;
    if (o_.local) {
        const bool opportunity=counters_.trials%o_.proposal_period==0;
        if (opportunity) ++extra_.opportunities;
        allowed=opportunity;
        if (o_.directed) {
            const auto probe=probes_[x.empty()?0:x.back()];
            allowed=(opportunity && probe.visits>=32 && probe.error>o_.error_threshold) ||
                    counters_.trials%o_.exploration_period==0;
            if (opportunity && !allowed) ++extra_.gated;
        }
    }
    if (allowed) admit({keys.data(),n});
    std::array<double,5> gain{};
    double backoff=root_.probability(0.5,o_.common.prior);
    for (std::size_t d=0; d<n; ++d) {
        ++counters_.lookups; const auto it=records_.find(keys[d]);
        if (it==records_.end()) continue;
        const auto& r=it->second.path;
        const auto local=r.counts.probability(backoff,o_.common.prior);
        gain[d]=std::log(std::max(label?local:1-local,1e-15))-
                std::log(std::max(label?backoff:1-backoff,1e-15));
        if (r.active) backoff=local;
    }
    for (std::size_t d=0; d<n; ++d) {
        ++counters_.lookups; const auto it=records_.find(keys[d]);
        if (it==records_.end()) continue;
        auto& node=it->second; auto& r=node.path;
        r.utility+=o_.common.utility_rate*(gain[d]-r.utility);
        if (node.stage!=Stage::dormant) r.counts.learn(label,o_.common.decay);
        else { ++node.dormant_visits; ++extra_.dormant_scores; }
        ++r.visits; r.last_seen=counters_.trials; update_priority(keys[d]);
    }
    root_.learn(label,o_.common.decay);
    if (o_.directed) {
        auto& probe=probes_[x.empty()?0:x.back()];
        probe.error+=0.05*((p-double(label))*(p-double(label))-probe.error); ++probe.visits;
    }
    if (o_.local && o_.common.remove) {
        for (std::size_t d=0; d<n; ++d) {
            ++counters_.maintenance_visits;
            const auto it=records_.find(keys[d]);
            if (it!=records_.end() && it->second.path.active) {
                const auto& r=it->second.path;
                if (r.visits-r.promoted_at_visit>=o_.common.min_visits && r.utility<o_.common.rent*0.5)
                    retire(keys[d],false);
            }
        }
    }
    maintain();
    for (std::size_t d=0; d<n; ++d) {
        ++counters_.lookups; const auto it=records_.find(keys[d]);
        if (it==records_.end() || it->second.path.active) continue;
        const auto& node=it->second; const auto& r=node.path;
        if ((node.stage==Stage::dormant ? node.dormant_visits<o_.reactivation_visits : r.visits<o_.common.min_visits) ||
            (o_.common.gain_gate && r.utility<=o_.common.rent)) continue;
        if (active_paths()>=o_.common.active_budget) {
            if (!o_.common.remove) continue;
            const auto victim=heaps_[1][0].key;
            if (r.utility<=records_.at(victim).path.utility+o_.common.rent) continue;
            // Detach a dormant path before retiring the victim so bounded
            // retention cannot evict the very evidence being reactivated.
            if (node.stage==Stage::dormant) {
                erase_heap(2,keys[d]);
                auto& promoting=records_.at(keys[d]);
                promoting.stage=Stage::active; promoting.path.active=true;
                promoting.path.promoted_at_visit=promoting.path.visits;
                promoting.priority=promoting.path.utility;
                repair(3,promoting.expiry_position);
                retire(victim,false,true);
                push(1,keys[d]); ++counters_.promotions; ++extra_.reactivations;
                continue;
            }
            retire(victim,false,true);
        }
        promote(keys[d]);
    }
}
std::vector<std::pair<std::uint32_t,Record>> Indexed::records() const {
    std::vector<std::pair<std::uint32_t,Record>> result(records_.begin(),records_.end());
    std::sort(result.begin(),result.end(),[](const auto& a,const auto& b){return a.first<b.first;});
    return result;
}
void Indexed::verify() const {
    if (active_paths()>o_.common.active_budget || candidates()>o_.common.candidate_budget ||
        dormant_paths()>(o_.retain?o_.dormant_budget:0) ||
        heaps_[3].size()!=records_.size() || records_.size()!=active_paths()+candidates()+dormant_paths())
        throw std::logic_error("Record budgets or heap sizes violated");
    for (unsigned h=0; h<4; ++h) {
        std::unordered_set<std::uint32_t> seen;
        for (std::size_t i=0; i<heaps_[h].size(); ++i) {
            auto key=heaps_[h][i].key; const auto& r=records_.at(key);
            if (!seen.insert(key).second || (h==3?r.expiry_position:r.position)!=i ||
                (h!=3 && unsigned(r.stage)!=h) || heaps_[h][i].record!=&r || (r.stage==Stage::active)!=r.path.active ||
                (i && less(h,heaps_[h][i],heaps_[h][(i-1)/2]))) throw std::logic_error("Heap invariant violated");
        }
    }
}
Mixture::Mixture() : nodes_(69905) {}
std::size_t Mixture::predictions(std::span<const unsigned> x, std::array<std::uint32_t,5>& keys,
                               std::array<double,5>& local,std::array<double,5>& mixed) const {
    keys[0]=0;
    auto n=paths::context_keys(x,settings_,std::span<std::uint32_t>(keys).subspan(1))+1;
    for (std::size_t j=n; j-->0;) {
        const auto& node=nodes_[keys[j]];
        local[j]=node.counts.probability(0.5,1.0);
        mixed[j]=j+1==n?local[j]:node.weight*local[j]+(1-node.weight)*mixed[j+1];
    }
    return n;
}
double Mixture::predict(std::span<const unsigned> x) const {
    std::array<std::uint32_t,5> keys{}; std::array<double,5> local{},mixed{};
    predictions(x,keys,local,mixed); return mixed[0];
}
void Mixture::learn(std::span<const unsigned> x, unsigned label) {
    if (label>1) throw std::invalid_argument("Binary outcomes required");
    std::array<std::uint32_t,5> keys{}; std::array<double,5> local{},mixed{};
    const auto n=predictions(x,keys,local,mixed);
    for (std::size_t i=0; i<n; ++i) {
        auto& node=nodes_[keys[i]];
        if (i+1<n) {
            const double posterior=node.weight*(label?local[i]:1-local[i])/(label?mixed[i]:1-mixed[i]);
            node.weight=0.001+(1-2*0.001)*posterior;
        }
        node.counts.learn(label,0.99);
    }
}
} // namespace learnedfilter::paths2
