#include "learnedfilter/paths2.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <ctime>
#include <filesystem>
#include <fstream>
#include <iomanip>
#include <iostream>
#include <map>
#include <memory>
#include <random>
#include <sched.h>
#include <sstream>
#include <stdexcept>
#include <string>
#include <vector>
using namespace learnedfilter;
namespace fs=std::filesystem;
struct Example {std::array<unsigned,4> x{};unsigned y{},phase{};};
struct Snapshot {std::size_t bytes{},peak{},active{},candidate{},dormant{};paths::Counters c{};paths2::Extra e{};};
struct Model {
    virtual ~Model()=default;
    virtual double predict(const Example& x)=0;
    virtual void learn(const Example& x)=0;
    virtual Snapshot snapshot()const=0;
    virtual std::string state()const=0;
};
void path_json(std::ostream& out,std::uint32_t key,const paths::PathRecord& r,unsigned stage) {
    out<<"{\"key\":"<<key<<",\"stage\":"<<stage<<",\"zero\":"<<r.counts.zero
       <<",\"one\":"<<r.counts.one<<",\"utility\":"<<r.utility<<",\"visits\":"<<r.visits
       <<",\"last_seen\":"<<r.last_seen<<",\"promoted_at_visit\":"<<r.promoted_at_visit<<'}';
}
template<class T> struct Adapter:Model {
    T model;
    template<class... Args> explicit Adapter(Args... args):model(args...){}
    double predict(const Example& x)override{return model.predict(x.x);}
    void learn(const Example& x)override{model.learn(x.x,x.y);}
    Snapshot snapshot()const override {
        Snapshot s; s.bytes=model.bytes();s.peak=s.bytes;
        if constexpr(std::is_same_v<T,paths::Adaptive> || std::is_same_v<T,paths2::Indexed>) {
            s.peak=model.peak_bytes();s.active=model.active_paths();s.candidate=model.candidates();
            s.c=model.counters();
        }
        if constexpr(std::is_same_v<T,paths2::Indexed>) {s.dormant=model.dormant_paths();s.e=model.extra();}
        return s;
    }
    std::string state()const override {
        if constexpr(std::is_same_v<T,paths2::Indexed>) model.verify();
        std::ostringstream out;out<<std::setprecision(17)<<'[';
        if constexpr(std::is_same_v<T,paths::Adaptive> || std::is_same_v<T,paths2::Indexed>) {
            bool comma=false;
            for(const auto& [key,r]:model.records()) {
                if(comma)out<<',';comma=true;
                if constexpr(std::is_same_v<T,paths::Adaptive>)path_json(out,key,r,unsigned(r.active));
                else path_json(out,key,r.path,unsigned(r.stage));
            }
        }
        out<<']';return out.str();
    }
};
std::unique_ptr<Model> make_model(const std::string& name) {
    if(name.starts_with("fixed"))return std::make_unique<Adapter<paths::Fixed>>(unsigned(name.back()-'0'));
    if(name=="mixture")return std::make_unique<Adapter<paths2::Mixture>>();
    if(name=="legacy")return std::make_unique<Adapter<paths::Adaptive>>();
    paths2::Options o;
    if(name!="indexed")o.local=true;
    if(name=="directed" || name=="retained")o.directed=true;
    if(name=="retained")o.retain=true;
    if(name!="indexed" && name!="bounded" && name!="directed" && name!="retained")throw std::invalid_argument("Model name");
    return std::make_unique<Adapter<paths2::Indexed>>(o);
}
double cpu_time(){timespec t{};if(clock_gettime(CLOCK_THREAD_CPUTIME_ID,&t))throw std::runtime_error("Clock");return t.tv_sec+t.tv_nsec*1e-9;}
std::vector<Example> generate(unsigned seed,const std::string& workload,std::size_t n) {
    std::mt19937 rng(seed);std::vector<Example> stream;stream.reserve(3*n);
    for(unsigned phase=0;phase<3;++phase)for(std::size_t t=0;t<n;++t) {
        Example e;e.phase=phase;for(auto& token:e.x)token=rng()%16;
        auto last=e.x[3];bool informative=true;
        if(workload=="noise"){e.y=rng()%2;informative=false;}
        else if(last==(phase==1?15u:14u)){e.x[1]=rng()%2;e.x[2]=rng()%2;e.y=e.x[1];}
        else if(last==(phase==1?14u:15u)){e.y=rng()%2;informative=false;}
        else if(phase==1?last<2:(last==12||last==13))e.y=e.x[workload=="gaps"?1:2]%2;
        else e.y=last%2;
        if(informative){std::uint32_t v;do{v=rng();}while(v>=4294967200u);if(v%100<3)e.y^=1;}
        stream.push_back(e);
    }return stream;
}
void counters(std::ostream& o,const Snapshot& s) {
    const auto& c=s.c;const auto& e=s.e;
    o<<"{\"proposals\":"<<c.proposals<<",\"promotions\":"<<c.promotions
     <<",\"utility_removals\":"<<c.utility_removals<<",\"stale_removals\":"<<c.stale_removals
     <<",\"replacements\":"<<c.replacements<<",\"candidate_evictions\":"<<c.candidate_evictions
     <<",\"lookups\":"<<c.lookups<<",\"maintenance_visits\":"<<c.maintenance_visits
     <<",\"heap_comparisons\":"<<e.heap_comparisons<<",\"heap_repairs\":"<<e.heap_repairs
     <<",\"opportunities\":"<<e.opportunities<<",\"gated\":"<<e.gated
     <<",\"retirements\":"<<e.retirements<<",\"reactivations\":"<<e.reactivations
     <<",\"forgotten\":"<<e.forgotten<<",\"dormant_scores\":"<<e.dormant_scores<<'}';
}
struct Result {
    std::vector<double> p;
    std::array<double,3> cpu{},construction{},inference{};
    std::vector<Snapshot> curve;
    Snapshot final;
    std::string state;
};
std::ofstream file(const fs::path& p){std::ofstream f(p);f.exceptions(std::ios::failbit|std::ios::badbit);f<<std::setprecision(17);return f;}
void numbers(std::ostream& o,const std::array<double,3>& a){o<<'['<<a[0]<<','<<a[1]<<','<<a[2]<<']';}
int main(int argc,char** argv)try {
    unsigned seed=0;fs::path destination;std::size_t n=30000;
    for(int i=1;i<argc;++i){std::string arg=argv[i];if(i+1==argc)throw std::invalid_argument("Missing value");
        std::string v=argv[++i];if(arg=="--seed")seed=std::stoul(v);else if(arg=="--out")destination=v;
        else if(arg=="--phase-trials")n=std::stoull(v);else throw std::invalid_argument("Unknown option");}
    if(!seed || destination.empty() || !n || n>1000000)throw std::invalid_argument("--seed N --out NEW_DIR [--phase-trials N]");
    if(!fs::create_directories(destination))throw std::runtime_error("Output already exists");
    cpu_set_t allowed,chosen;CPU_ZERO(&allowed);CPU_ZERO(&chosen);
    if(sched_getaffinity(0,sizeof(allowed),&allowed))throw std::runtime_error("Read affinity");
    int pinned=-1;for(int i=0;i<CPU_SETSIZE;++i)if(CPU_ISSET(i,&allowed)){pinned=i;break;}
    if(pinned<0)throw std::runtime_error("No available CPU");CPU_SET(pinned,&chosen);
    if(sched_setaffinity(0,sizeof(chosen),&chosen))throw std::runtime_error("Pin CPU");
    const std::vector<std::string> names{"fixed1","fixed2","fixed3","fixed4","mixture","legacy","indexed","bounded","directed","retained"};
    for(const std::string workload:{"switch","gaps","noise"}) {
        auto folder=destination/workload;fs::create_directory(folder);
        auto stream=generate(seed,workload,n);std::map<std::string,Result> results;
        std::mt19937 order_rng(seed+20261208);
        for(unsigned repeat=0;repeat<3;++repeat) {
            auto order=names;std::shuffle(order.begin(),order.end(),order_rng);
            for(const auto& name:order) {
                auto& r=results[name];std::vector<double> predictions(stream.size()),frozen(stream.size());
                std::vector<Snapshot> curve;curve.reserve((stream.size()+999)/1000);
                auto start=cpu_time();auto model=make_model(name);r.construction[repeat]=cpu_time()-start;
                start=cpu_time();
                for(std::size_t i=0;i<stream.size();++i) {
                    predictions[i]=model->predict(stream[i]);model->learn(stream[i]);
                    if((i+1)%1000==0 || i+1==stream.size())curve.push_back(model->snapshot());
                }
                r.cpu[repeat]=cpu_time()-start;
                auto final=model->snapshot();auto state=model->state();
                start=cpu_time();for(std::size_t i=0;i<stream.size();++i)frozen[i]=model->predict(stream[i]);
                r.inference[repeat]=cpu_time()-start;
                // Keep replay observable to the compiler; probabilities must remain valid.
                if(!std::all_of(frozen.begin(),frozen.end(),[](double p){return p>0 && p<1;}))throw std::runtime_error("Frozen probability");
                if(!repeat){r.p=std::move(predictions);r.curve=std::move(curve);r.final=final;r.state=state;}
                else if(r.p!=predictions || r.state!=state)throw std::runtime_error("Nondeterministic repeat");
            }
        }
        if(results.at("legacy").p!=results.at("indexed").p || results.at("legacy").state!=results.at("indexed").state)
            throw std::runtime_error("Indexed implementation changed learning decisions");
        auto pred=file(folder/"predictions.csv");pred<<"trial,phase,x0,x1,x2,x3,label";
        for(auto& name:names)pred<<','<<name;pred<<'\n';
        for(std::size_t i=0;i<stream.size();++i){pred<<i+1<<','<<stream[i].phase;for(auto t:stream[i].x)pred<<','<<t;
            pred<<','<<stream[i].y;for(auto& name:names)pred<<','<<results.at(name).p[i];pred<<'\n';}
        auto curve=file(folder/"learning.csv");
        curve<<"model,end,correct,log_loss_sum,active,candidate,dormant,bytes,proposals,promotions,retirements,reactivations,forgotten\n";
        auto meta=file(folder/"models.json");meta<<"{\"seed\":"<<seed<<",\"workload\":\""<<workload<<"\",\"phase_trials\":"<<n
            <<",\"pinned_cpu\":"<<pinned<<",\"repeat_order_seed\":"<<seed+20261208<<",\"parity_pass\":true,\"models\":{";
        bool comma=false;
        for(auto& name:names) {
            auto& r=results.at(name);if(comma)meta<<',';comma=true;
            meta<<'"'<<name<<"\":{\"bytes\":"<<r.final.bytes<<",\"peak_bytes\":"<<r.final.peak
                <<",\"active\":"<<r.final.active<<",\"candidate\":"<<r.final.candidate<<",\"dormant\":"<<r.final.dormant
                <<",\"loop_cpu\":";numbers(meta,r.cpu);meta<<",\"construction_cpu\":";numbers(meta,r.construction);
            meta<<",\"frozen_prediction_cpu\":";numbers(meta,r.inference);meta<<",\"counters\":";counters(meta,r.final);
            meta<<",\"records\":"<<r.state<<'}';
            for(std::size_t j=0;j<r.curve.size();++j){std::size_t begin=j*1000,end=std::min(begin+1000,stream.size()),correct=0;double loss=0;
                for(auto i=begin;i<end;++i){auto p=r.p[i];correct+=unsigned(p>=0.5)==stream[i].y;loss-=std::log(stream[i].y?p:1-p);}
                const auto& s=r.curve[j];curve<<name<<','<<end<<','<<correct<<','<<loss<<','<<s.active<<','<<s.candidate<<','<<s.dormant<<','<<s.bytes
                    <<','<<s.c.proposals<<','<<s.c.promotions<<','<<s.e.retirements<<','<<s.e.reactivations<<','<<s.e.forgotten<<'\n';}
            auto times=r.cpu;std::sort(times.begin(),times.end());
            std::cout<<seed<<' '<<workload<<' '<<name<<" cpu="<<times[1]<<" bytes="<<r.final.peak<<" proposals="<<r.final.c.proposals<<'\n';
        }meta<<"}}\n";
    }return 0;
}catch(const std::exception& e){std::cerr<<e.what()<<'\n';return 1;}
