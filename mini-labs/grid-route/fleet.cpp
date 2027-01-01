// C++17, standard library only. See fleet.md for the bounded planning contract.
#include <algorithm>
#include <array>
#include <cmath>
#include <iostream>
#include <functional>
#include <queue>
#include <stdexcept>
#include <set>
#include <string>
#include <tuple>
#include <vector>

using Path = std::vector<int>;
using Paths = std::vector<Path>;
using Ban = std::array<int,4>;  // agent, arrival tick, from (-1 means any), to
using Rules = std::vector<Ban>;

struct Map {
    int w, h, k, horizon, budget;
    std::vector<std::string> rows;
    std::vector<int> start, goal;
    bool open(int x,int y) const {
        return x>=0 && x<w && y>=0 && y<h && rows[y][x]=='.';
    }
    int distance(int a,int b) const {
        return std::abs(a%w-b%w)+std::abs(a/w-b/w);
    }
};

int at(const Path& p,int tick) {return p[std::min(tick,int(p.size())-1)];}

Path single(const Map& m,int agent,const Rules& rules) {
    const int cells=m.w*m.h, start=m.start[agent], goal=m.goal[agent];
    std::vector<Rules> by_time(m.horizon+1);
    int last_forbidden=-1;
    for (const auto& r:rules) if (r[0]==agent) {
        by_time[r[1]].push_back(r);
        if (r[3]==goal && (r[2]<0 || r[2]==goal)) last_forbidden=std::max(last_forbidden,r[1]);
    }
    auto allowed=[&](int t,int a,int b) {
        for (const auto& r:by_time[t]) if (r[3]==b && (r[2]<0 || r[2]==a)) return false;
        return true;
    };
    if (!allowed(0,start,start)) return {};
    using Item=std::tuple<int,int,int>;  // f, -tick, cell
    std::priority_queue<Item,std::vector<Item>,std::greater<Item>> q;
    std::vector<int> parent(cells*(m.horizon+1),-2);
    parent[start]=-1;
    q.emplace(m.distance(start,goal),0,start);
    const int dx[]={1,0,-1,0,0}, dy[]={0,1,0,-1,0};
    while (!q.empty()) {
        auto [f,neg,u]=q.top();q.pop();
        int t=-neg;
        if (f>m.horizon) break;
        if (u==goal && t>last_forbidden) {
            Path result;
            for (int j=t*cells+u;j!=-1;j=parent[j]) result.push_back(j%cells);
            std::reverse(result.begin(),result.end());
            return result;
        }
        if (t==m.horizon) continue;
        for (int d=0;d<5;++d) {
            int x=u%m.w+dx[d], y=u/m.w+dy[d], v=m.w*y+x;
            if (!m.open(x,y) || !allowed(t+1,u,v)) continue;
            int code=(t+1)*cells+v;
            // Cell and tick determine all future options, and all arrivals here cost t+1.
            if (parent[code]!=-2) continue;
            parent[code]=t*cells+u;
            q.emplace(t+1+m.distance(v,goal),-t-1,v);
        }
    }
    return {};
}

int cost(const Paths& routes) {
    int sum=0;
    for (const auto& p:routes) sum+=int(p.size())-1;
    return sum;
}

Rules conflict(const Paths& paths,int horizon) {
    for (int t=0;t<=horizon;++t)
        for (int i=0;i<int(paths.size());++i) for (int j=i+1;j<int(paths.size());++j) {
            int u=at(paths[i],t), v=at(paths[j],t);
            if (u==v) return {{i,t,-1,u},{j,t,-1,v}};
            if (t>0 && at(paths[i],t-1)==v && at(paths[j],t-1)==u)
                return {{i,t,v,u},{j,t,u,v}};
        }
    return {};
}

struct Result {std::string status;Paths paths;int popped;int orders=0;};

Result sequential(const Map& m,bool reserve) {
    Paths paths;
    for (int i=0;i<m.k;++i) {
        Rules rules;
        if (reserve) for (const auto& p:paths) for (int t=0;t<=m.horizon;++t) {
            rules.push_back({i,t,-1,at(p,t)});
            if (t>0) rules.push_back({i,t,at(p,t),at(p,t-1)});
        }
        Path p=single(m,i,rules);
        if (p.empty()) return {reserve?"blocked_order":"no_plan_in_horizon",{},0};
        paths.push_back(std::move(p));
    }
    bool hit=!conflict(paths,m.horizon).empty();
    if (reserve && hit) throw std::logic_error("Reservation failure");
    return {hit?"conflict":"ok",std::move(paths),0};
}

struct Node {
    int total,serial;
    Rules rules;
    Paths paths;
    bool operator<(const Node& b) const {
        return std::tie(total,serial)>std::tie(b.total,b.serial);
    }
};

Result cbs(const Map& m,const Result& initial) {
    if (initial.paths.empty()) return {"no_plan_in_horizon",{},0};
    int serial=0,popped=0;
    std::priority_queue<Node> q;
    std::set<Rules> seen;
    q.push({cost(initial.paths),serial++,{},initial.paths});
    while (!q.empty()) {
        if (popped>=m.budget) return {"budget",{},popped};
        Node n=q.top();q.pop();++popped;
        Rules branches=conflict(n.paths,m.horizon);
        if (branches.empty()) return {"ok",std::move(n.paths),popped};
        for (const auto& ban:branches) {
            auto rules=n.rules;
            rules.insert(std::lower_bound(rules.begin(),rules.end(),ban),ban);
            if (!seen.insert(rules).second) continue;
            int agent=ban[0];
            auto path=single(m,agent,rules);
            if (path.empty()) continue;
            auto paths=n.paths;
            paths[agent]=std::move(path);
            int c=cost(paths);
            q.push({c,serial++,std::move(rules),std::move(paths)});
        }
    }
    return {"no_plan_in_horizon",{},popped};
}

// If the search budget runs out, try at most 2k deterministic priority orders.
// A returned fallback path is feasible, with no claim of optimality.
Result recover(const Map& m,const Result& primary) {
    if (primary.status!="budget") return primary;
    Result best=primary;
    std::set<std::vector<int>> tried;
    for (int dir:{1,-1}) for (int first=0;first<m.k;++first) {
        std::vector<int> order;
        for (int j=0;j<m.k;++j) order.push_back((first+m.k+j*dir)%m.k);
        if (!tried.insert(order).second) continue;
        Map rotated=m;
        for (int i=0;i<m.k;++i) {
            rotated.start[i]=m.start[order[i]];
            rotated.goal[i]=m.goal[order[i]];
        }
        Result candidate=sequential(rotated,true);
        if (candidate.status!="ok") continue;
        if (best.status=="ok" && cost(best.paths)<=cost(candidate.paths)) continue;
        best.paths.resize(m.k);
        for (int i=0;i<m.k;++i) best.paths[order[i]]=std::move(candidate.paths[i]);
        best.status="ok";
    }
    best.orders=int(tried.size());
    return best;
}

void print(const Result& r) {
    std::cout << "{\"status\":\"" << r.status << "\",\"popped\":" << r.popped
              << ",\"orders\":" << r.orders << ",\"cost\":" << (r.paths.empty()?-1:cost(r.paths)) << ",\"paths\":[";
    bool first=true;
    for (const auto& p:r.paths) {
        if (!first) std::cout << ',';
        first=false;
        std::cout << '[';
        for (int j=0;j<int(p.size());++j) std::cout << (j?",":"") << p[j];
        std::cout << ']';
    }
    std::cout << "]}";
}

bool parse(Map& m) {
    std::cin >> std::ws;
    if (std::cin.eof()) return false;
    if (!(std::cin >> m.w >> m.h >> m.k >> m.horizon >> m.budget)
        || m.w<1 || m.h<1 || m.w>32 || m.h>32 || m.k<1 || m.k>8
        || m.horizon<0 || m.horizon>128 || m.budget<1 || m.budget>4096)
        throw std::invalid_argument("Invalid grid, horizon, or budget");
    m.rows.resize(m.h);
    for (auto& row:m.rows) if (!(std::cin >> row) || int(row.size())!=m.w
                           || row.find_first_not_of(".#")!=std::string::npos)
        throw std::invalid_argument("Invalid map row");
    m.start.clear();m.goal.clear();
    for (int i=0;i<m.k;++i) {
        int a,b;
        if (!(std::cin >> a >> b) || a<0 || b<0 || a>=m.w*m.h || b>=m.w*m.h ||
            !m.open(a%m.w,a/m.w) || !m.open(b%m.w,b/m.w))
            throw std::invalid_argument("Invalid endpoint");
        m.start.push_back(a);m.goal.push_back(b);
    }
    for (const auto* ids:{&m.start,&m.goal}) if (int(std::set<int>(ids->begin(),ids->end()).size())!=m.k)
        throw std::invalid_argument("Starts must be distinct and goals must be distinct");
    return true;
}

int main() {
    try {
        Map m{};
        while (parse(m)) {
            Result raw=sequential(m,false),fixed=sequential(m,true),joint=cbs(m,raw);
            std::cout << "{\"solo\":";print(raw);
            std::cout << ",\"fixed\":";print(fixed);
            std::cout << ",\"cbs\":";print(joint);
            std::cout << ",\"hybrid\":";print(recover(m,joint));
            std::cout << "}\n";
        }
    } catch(const std::exception& e) {
        std::cerr << e.what() << '\n';
        return 2;
    }
}
