// Real-time outputs are immutable. Only replay already received packets within the lag window.
#include "filter.hpp"
#include <deque>
#include <iomanip>
#include <iostream>
#include <sstream>
#include <string>
#include <tuple>

namespace tracking {
enum class Mode{Laser,Arrival,Drop,Plain,Replay};
constexpr int lag=250;

inline bool before(const Hit& a,const Hit& b){
    return std::tie(a.capture,a.kind)<std::tie(b.capture,b.kind);
}
struct Item{
    Hit z;
    Filter after;
    bool rejected;
};
struct Stats {
    int used=0, skipped=0, expired=0, rejected=0, reprocessed=0, peak=0;
};
class Estimator {
    Mode mode;
    Filter checkpoint;
    std::deque<Item> pending;
    Stats counters;
    int clock=0;
    int newest=0;
    Kind latest_kind=Kind::Lidar;

    void advance(int now){
        require(now>=clock && now<=86400000,"invalid arrival order");
        clock=now;
        while(!pending.empty() && pending.front().z.capture<clock-lag){
            checkpoint=pending.front().after;
            pending.pop_front();
        }
    }
public:
    Estimator(Mode m,double x,double y):mode(m),checkpoint(x,y){}
    const Stats& stats()const{return counters;}
    void add(Hit z){
        z.validate();
        advance(z.arrival);
        if(mode==Mode::Laser && z.kind==Kind::Radar){
            ++counters.skipped;
            return;
        }
        if(mode==Mode::Arrival || mode==Mode::Drop){
            if(mode==Mode::Arrival)z.capture=z.arrival;
            else if(std::tie(z.capture,z.kind)<=std::tie(newest,latest_kind)){
                ++counters.expired;
                return;
            }
            newest=z.capture;latest_kind=z.kind;
            ++counters.used;
            counters.rejected+=!checkpoint.update(z,true).accepted;
            return;
        }
        if(z.capture<z.arrival-lag){
            ++counters.expired;
            return;
        }
        auto at=std::lower_bound(pending.begin(),pending.end(),z,
                                 [](const Item& a,const Hit& b){return before(a.z,b);});
        if(at!=pending.end() && !before(z,at->z)){
            require(z.a==at->z.a && z.b==at->z.b && z.c==at->z.c,"conflicting packet");
            ++counters.skipped;
            return;
        }
        ++counters.used;
        counters.reprocessed+=static_cast<int>(pending.end()-at);
        at=pending.insert(at,{z,checkpoint,false});
        Filter state=(at==pending.begin())?checkpoint:(at-1)->after;
        for(;at!=pending.end();++at){
            counters.rejected-=at->rejected;
            at->rejected=!state.update(at->z,mode!=Mode::Plain).accepted;
            counters.rejected+=at->rejected;
            at->after=state;
        }
        counters.peak=std::max(counters.peak,static_cast<int>(pending.size()));
    }
    Filter estimate(int now){
        advance(now);
        Filter state=pending.empty()?checkpoint:pending.back().after;
        state.predict(now);
        return state;
    }
};

inline void finish(std::istringstream& s){
    require(!s.fail(),"missing or invalid field");
    std::string more;
    require(!(s>>more),"extra field");
}

int stream(std::istream& in,std::ostream& out){
    using Bank=std::array<Estimator,5>;
    bool active=false;
    Bank bank={Estimator(Mode::Laser,0,0),Estimator(Mode::Arrival,0,0),Estimator(Mode::Drop,0,0),
               Estimator(Mode::Plain,0,0),Estimator(Mode::Replay,0,0)};
    std::string line,op;
    int tick=-1,records=0;
    out<<std::setprecision(17);
    while(std::getline(in,line)){
        require(line.size()<512,"record too long");
        std::istringstream s(line);
        require(bool(s>>op),"blank line");
        if(op=="S"){
            require(!active,"second start");
            double x=0,y=0;s>>x>>y;finish(s);
            bank={Estimator(Mode::Laser,x,y),Estimator(Mode::Arrival,x,y),Estimator(Mode::Drop,x,y),
                  Estimator(Mode::Plain,x,y),Estimator(Mode::Replay,x,y)};
            active=true;tick=-1;
        }else if(op=="L" || op=="R"){
            require(active,"missing start");
            Hit packet{op=="L"?Kind::Lidar:Kind::Radar,0,0,0,0};
            s>>packet.capture>>packet.arrival>>packet.a>>packet.b;
            if(op=="R")s>>packet.c;
            finish(s);
            require(packet.arrival>tick,"measurement received after publishing this tick");
            for(auto& filter:bank)filter.add(packet);
        }else if(op=="T"){
            int now=-1;s>>now;finish(s);
            require(active && now>tick,"non-increasing output time");
            tick=now;
            out<<"T "<<tick;
            for(auto& filter:bank){
                const auto v=filter.estimate(now);
                for(size_t j=0;j<4;++j)out<<' '<<v.x(j);
                out<<' '<<v.P(0,0)<<' '<<v.P(0,1)<<' '<<v.P(1,1);
            }
            out<<'\n';
        }else if(op=="E"){
            finish(s);
            require(active && tick>=0,"empty sequence");
            out<<"E";
            for(auto& filter:bank){
                const auto& v=filter.stats();
                out<<' '<<v.used<<' '<<v.skipped<<' '<<v.expired<<' '<<v.rejected
                   <<' '<<v.reprocessed<<' '<<v.peak;
            }
            out<<'\n';active=false;++records;
        }else throw std::runtime_error("unknown record");
    }
    require(!active && records>0,"incomplete input");
    return 0;
}
} // namespace tracking

#ifndef TRACKER_LIBRARY
int main(){
    try{
        std::ios::sync_with_stdio(false);
        std::cin.tie(nullptr);
        return tracking::stream(std::cin,std::cout);
    }catch(const std::exception& e){
        std::cerr<<"tracker: "<<e.what()<<'\n';
        return 2;
    }
}
#endif
