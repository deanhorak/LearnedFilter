#include "learnedfilter/paths2.hpp"
#include <iostream>
#include <random>
#include <stdexcept>
using namespace learnedfilter;
void require(bool x,const char* message) { if(!x) throw std::runtime_error(message); }
int main() try {
    std::mt19937 rng(851);
    paths::Adaptive legacy; paths2::Indexed indexed;
    for (unsigned t=0;t<120000;++t) {
        std::array<unsigned,4> x{}; for(auto& e:x)e=rng()%16;
        unsigned y=(t/30000)%2 ? x[2]%2 : x[3]%2;
        if(rng()%17==0)y^=1;
        require(legacy.predict(x)==indexed.predict(x),"Indexed/legacy prediction mismatch");
        legacy.learn(x,y); indexed.learn(x,y);
        if(t%1000==0) {
            indexed.verify(); auto a=legacy.records(); auto b=indexed.records();
            require(a.size()==b.size(),"Record count mismatch");
            for(std::size_t i=0;i<a.size();++i) {
                auto& u=a[i].second; auto& v=b[i].second.path;
                require(a[i].first==b[i].first && u.active==v.active && u.utility==v.utility &&
                        u.counts.one==v.counts.one && u.counts.zero==v.counts.zero &&
                        u.visits==v.visits && u.last_seen==v.last_seen &&
                        u.promoted_at_visit==v.promoted_at_visit,"Indexed state mismatch");
            }
        }
    }
    paths2::Options o; o.local=true; o.directed=true; o.retain=true;
    o.common.alphabet=2; o.common.depth=2; o.common.active_budget=2;
    o.common.candidate_budget=4; o.dormant_budget=2; o.proposal_period=2;
    o.exploration_period=8; o.common.stale_trials=128; o.dormant_trials=512;
    paths2::Indexed retained(o);
    bool checked_frozen=false;
    for(unsigned t=0;t<30000;++t) {
        std::array<unsigned,2> x{unsigned(rng()%2),unsigned(rng()%2)};
        unsigned y=((t/1000)%2?x[0]:x[1]);
        auto before=retained.records(); retained.learn(x,y); auto after=retained.records();
        for(auto& a:before) for(auto& b:after)
            if(a.first==b.first && a.second.stage==paths2::Stage::dormant &&
               b.second.stage==paths2::Stage::dormant &&
               a.second.retired_at==b.second.retired_at) {
                require(a.second.path.counts.zero==b.second.path.counts.zero &&
                        a.second.path.counts.one==b.second.path.counts.one,"Dormant counts changed");
                checked_frozen=true;
            }
        retained.verify();
    }
    require(checked_frozen && retained.extra().retirements && retained.extra().reactivations,
            "Retirement/reactivation not exercised");
    require(retained.extra().forgotten,"Permanent forgetting not exercised");
    // Present target must not select a candidate, and invalid input changes no state.
    paths2::Options d; d.local=true; d.directed=true;
    paths2::Indexed first(d),second(d);
    std::array<unsigned,4> x{1,2,3,4};
    for(int t=0;t<63;++t) {first.learn(x,0);second.learn(x,0);}
    first.learn(x,0);second.learn(x,1);
    auto a=first.records(),b=second.records();
    require(a.size()==b.size(),"Target leaks into admission");
    for(std::size_t i=0;i<a.size();++i)require(a[i].first==b[i].first,"Admission target leakage");
    auto trials=first.counters().trials;
    bool rejected=false;try {first.learn(x,2);}catch(const std::invalid_argument&){rejected=true;}
    require(rejected && first.counters().trials==trials,"Invalid label mutated state");
    paths2::Mixture mixture;
    require(mixture.predict(x)==0.5,"Mixture prior");
    mixture.learn(x,1);
    require(std::abs(mixture.predict(x)-0.75)<1e-14,"Mixture single observation");
    for(unsigned t=0;t<3000;++t) {
        for(auto& e:x)e=rng()%16;
        auto p=mixture.predict(x);require(p>0 && p<1,"Mixture probability invalid");
        mixture.learn(x,x[3]%2);
    }
    std::cout<<"Indexed parity, heap bounds, retention, admission and mixture checks passed\n";
    return 0;
} catch(const std::exception& e) {std::cerr<<e.what()<<'\n';return 1;}
