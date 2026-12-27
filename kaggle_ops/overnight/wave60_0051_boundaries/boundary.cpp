#include <algorithm>
#include <array>
#include <bitset>
#include <cassert>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <iostream>
#include <numeric>
#include <random>
#include <unordered_set>
#include <vector>
#include <unistd.h>
using namespace std;
using Clock=chrono::steady_clock;
constexpr int N=262;
using Bits=bitset<N>;
using Order=vector<int>;
using Pair=array<int,2>;
static auto started=Clock::now();
double elapsed(){ return chrono::duration<double>(Clock::now()-started).count(); }

struct Graph {
    int cap;
    Order order;
    array<Pair,N> dep{};
    array<Bits,N> users{};
    array<int,N> count{};
    void add(int out,int a,int b){
        assert(out>=1 && out<=259 && a>=-2 && a<out && b>=-2 && b<out);
        int i=out+2;
        order.push_back(i);
        dep[i]={a+2,b+2};
        users[a+2].set(i);
        users[b+2].set(i);
        count[a+2]++;
        count[b+2]++;
    }
    bool ready(int i,const Bits& done) const {
        auto [a,b]=dep[i];
        return done[a] && done[b];
    }
    int delta(int i,const Bits& done) const {
        auto [a,b]=dep[i];
        Bits next=done;
        next.set(i);
        return 1-int((users[a]&~next).none())-int(b!=a && (users[b]&~next).none());
    }
    int entry(const Bits& done) const {
        int live=0;
        for(int i=0;i<N;i++) live+=done[i] && (users[i]&~done).any();
        return live;
    }
    // Count both operand reads, including a self-operation, before reserving the output.
    array<int,4> quality(const Order& seq) const {
        auto left=count;
        int live=(left[0]>0)+(left[1]>0);
        int peak=live,over=0,amount=0,near=0;
        for(int i:seq){
            auto [a,b]=dep[i];
            live-=--left[a]==0;
            live-=--left[b]==0;
            int slot=live+1;
            peak=max(peak,slot);
            over+=slot>cap;
            amount+=max(0,slot-cap);
            near+=max(0,slot-cap+3);
            live+=left[i]>0;
        }
        assert(live==0);
        return {peak,over,amount,near};
    }
    void verify(const Order& seq) const {
        assert(seq.size()==order.size());
        Bits done;
        done.set(0).set(1);
        for(int i:seq){
            assert(ready(i,done) && !done[i]);
            done.set(i);
        }
        assert(quality(seq)[0]<=cap);
    }
};

struct Sparse {
    const Graph& g;
    int low,high;
    size_t maxsets;
    double until;
    Order nodes,head,tail,path,answer;
    unordered_set<Bits> seen;
    uint64_t ready=0,blocked=0,dead=0;
    vector<int> levels;
    bool cut=false;
    int initial=0;
    Sparse(const Graph& graph,int l,int h,size_t cap,double deadline):
        g(graph),low(l),high(h),maxsets(cap),until(deadline){
        for(int i:g.order){
            if(i-2<low) head.push_back(i);
            else if(i-2<=high) nodes.push_back(i);
            else tail.push_back(i);
        }
        levels.resize(nodes.size()+1);
    }
    bool dfs(Bits done,int live){
        if(path.size()==nodes.size()){
            answer=head;
            answer.insert(answer.end(),path.begin(),path.end());
            answer.insert(answer.end(),tail.begin(),tail.end());
            g.verify(answer);
            return true;
        }
        if(seen.size()>=maxsets || (seen.size()%2048==0 && elapsed()>=until)){
            cut=true;
            return false;
        }
        if(!seen.insert(done).second) return false;
        levels[path.size()]++;
        vector<Pair> possible;
        for(int i:nodes){
            if(done[i] || !g.ready(i,done)) continue;
            ready++;
            int slot=live+g.delta(i,done);
            if(slot>g.cap){
                blocked++;
                continue;
            }
            int next=slot-int(g.users[i].none());
            // Prefer release while retaining proximity to the incoming order.
            possible.push_back({(next-live)*7+i,i});
        }
        if(possible.empty()) dead++;
        sort(possible.begin(),possible.end());
        for(auto [cost,i]:possible){
            if(cut) break;
            int next=live+g.delta(i,done)-int(g.users[i].none());
            path.push_back(i);
            done.set(i);
            if(dfs(done,next)) return true;
            path.pop_back();
            done.reset(i);
        }
        return false;
    }
    bool solve(){
        Bits done;
        done.set(0).set(1);
        for(int i:head) done.set(i);
        initial=g.entry(done);
        assert(initial<=g.cap);
        return dfs(done,initial);
    }
    void report(double sec) const {
        cout<<"{\"low\":"<<low<<",\"high\":"<<high<<",\"variables\":"<<nodes.size()
            <<",\"state_cap\":"<<maxsets<<",\"sets\":"<<seen.size()
            <<",\"entry\":"<<initial<<",\"ready\":"<<ready<<",\"blocked\":"<<blocked
            <<",\"dead\":"<<dead<<",\"truncated\":"<<cut<<",\"hit\":"<<(!answer.empty())
            <<",\"complete_negative\":"<<(!cut && answer.empty())<<",\"seconds\":"<<sec<<",\"levels\":[";
        for(size_t k=0;k<levels.size();k++) cout<<(k?",":"")<<levels[k];
        cout<<"]}";
    }
};

struct Search {
    const Graph& g;
    mt19937 random{19809};
    Order answer;
    uint64_t attempts=0;
    int best_over=10000, minpeak=10000;
    static int penalty(array<int,4> q){
        return 500*q[2]+160*q[1]+8*q[3];
    }
    // The order graph permits intermediate overflow, but never a dependency violation.
    bool relocate(Order& seq){
        int n=int(seq.size());
        int from=random()%n;
        int i=seq[from];
        auto [a,b]=g.dep[i];
        int l=from,r=from;
        while(l>0 && seq[l-1]!=a && seq[l-1]!=b) l--;
        while(r+1<n && !g.users[i][seq[r+1]]) r++;
        if(l==r) return false;
        int to;
        if(random()%5==0) to=random()%2?l:r;
        else {
            int span=random()%3==0?6:n;
            int left=max(l,from-span),right=min(r,from+span);
            to=left+int(random()%(right-left+1));
        }
        if(to==from) return false;
        if(to<from) rotate(seq.begin()+to,seq.begin()+from,seq.begin()+from+1);
        else rotate(seq.begin()+from,seq.begin()+from+1,seq.begin()+to+1);
        return true;
    }
    bool walk(double end){
        Order best=g.order;
        int best_cost=penalty(g.quality(best));
        for(int round=0;round<50 && elapsed()<end;round++){
            Order current=round%3?best:g.order;
            int score=penalty(g.quality(current));
            for(int step=0;step<60000;step++){
                if((step&2047)==0 && elapsed()>=end) return false;
                Order trial=current;
                if(!relocate(trial)) continue;
                if(random()%9==0) relocate(trial);
                attempts++;
                auto q=g.quality(trial);
                best_over=min(best_over,q[1]);
                minpeak=min(minpeak,q[0]);
                if(q[0]<=g.cap){
                    g.verify(trial);
                    answer=trial;
                    return true;
                }
                int c=penalty(q);
                if(c<best_cost){
                    best_cost=c;
                    best=trial;
                }
                double heat=(round%2?410.:160.)*exp(-4.5*step/60000.);
                if(c<=score || generate_canonical<double,32>(random)<exp((score-c)/heat)){
                    current.swap(trial);
                    score=c;
                }
            }
        }
        return false;
    }
};

struct State {
    Bits done;
    array<uint16_t,N> path{};
    int live=0;
    int cost=0;
    int late=0;
};

Order beam(const Graph& g, int width,int bias,double until){
    State origin;
    origin.done.set(0).set(1);
    origin.live=g.entry(origin.done);
    vector<State> active={origin};
    uint64_t pruned=0,states=0;
    int depth=0;
    Order answer;
    bool cut=false;
    for(int k=0;k<int(g.order.size());k++){
        if(elapsed()>until){ cut=true; break; }
        unordered_set<Bits> seen;
        vector<State> candidates;
        for(auto& s:active){
            int first=0;
            while(s.done[g.order[first]]) ++first;
            // Bound fan-out and the total resident candidate memory independently.
            for(int j=first;j<int(g.order.size());j++){
                int i=g.order[j];
                if(s.done[i] || !g.ready(i,s.done)) continue;
                int slot=s.live+g.delta(i,s.done);
                if(slot>g.cap) continue;
                Bits done=s.done;
                done.set(i);
                if(!seen.insert(done).second) continue;
                State next=s;
                next.path[k]=uint16_t(i);
                next.done=done;
                next.live=slot-g.users[i].none();
                next.late+=j-k;
                next.cost=next.live*100 + bias*next.late + max(0,j-first);
                candidates.push_back(next);
                states++;
                if(candidates.size()>=120000){ cut=true; break; }
            }
            if(cut) break;
        }
        if(cut || candidates.empty()) break;
        depth=k+1;
        if(depth==int(g.order.size())){
            auto& s=candidates.front();
            answer.assign(s.path.begin(),s.path.begin()+depth);
            g.verify(answer);
            break;
        }
        auto cmp=[](const State& a,const State& b){return a.cost<b.cost;};
        if(candidates.size()>size_t(width)){
            pruned+=candidates.size()-width;
            nth_element(candidates.begin(),candidates.begin()+width,candidates.end(),cmp);
            candidates.resize(width);
        }
        sort(candidates.begin(),candidates.end(),cmp);
        candidates.swap(active);
    }
    cout<<"{\"width\":"<<width<<",\"bias\":"<<bias<<",\"states\":"<<states
        <<",\"pruned\":"<<pruned<<",\"cut\":"<<cut<<",\"max_depth\":"<<depth
        <<",\"hit\":"<<(!answer.empty())<<"}";
    return answer;
}

void show(const Order& order){
    cout<<"[";
    for(size_t i=0;i<order.size();++i) cout<<(i?",":"")<<order[i]-2;
    cout<<"]";
}

int main(){
    alarm(150);
    cout<<boolalpha;
    Graph graph{48},toy{2};
    int n;
    assert(cin>>n);
    assert(n==258);
    for(int j=0;j<n;j++){
        int i,x,y;
        assert(cin>>i>>x>>y);
        graph.add(i,x,y);
    }
    toy.add(1,-1,-1); toy.add(2,1,-1); toy.add(3,-1,-1); toy.add(4,3,-1); toy.add(5,1,1);
    assert(toy.quality(toy.order)[0]==3);
    Sparse pos(toy,1,5,64,10);
    assert(pos.solve());
    Graph tiny=toy;
    tiny.cap=1;
    Sparse neg(tiny,1,5,64,10);
    assert(!neg.solve() && !neg.cut);
    assert(graph.quality(graph.order)[0]==49 && graph.quality(graph.order)[1]==7);
    cout<<"{\"toy_order\":";
    show(pos.answer);
    cout<<",\"toy_negative\":true,\"control\":";
    double t=elapsed();
    Sparse control(graph,106,129,1000,10);
    assert(!control.solve() && !control.cut && control.seen.size()==52);
    assert(control.ready==422 && control.blocked==322 && control.dead==7);
    control.report(elapsed()-t);
    t=elapsed();
    uint64_t check=0;
    // Simulate the quality scan on the known order with a rotating observed read for timing.
    for(int j=0;j<32768;j++){
        auto q=graph.quality(graph.order);
        check+=q[j%4];
    }
    double sample=elapsed()-t;
    double estimate=sample*3000000./32768;
    double budget=clamp(estimate*2+24,25.,105.);
    double until=elapsed()+budget;
    cout<<",\"pilot_s\":"<<sample<<",\"pilot_size\":32768,\"checksum\":"<<check
        <<",\"walk_estimate_s\":"<<estimate<<",\"budget_s\":"<<budget<<",\"sparse\":[";
    Order answer;
    int stage=0;
    for(auto [l,h]:vector<Pair>{{105,131},{96,143},{90,155},{73,165},{34,185}}){
        if(!answer.empty()) break;
        if(stage++) cout<<",";
        double prior=elapsed();
        Sparse trial(graph,l,h,stage<=2?400000:200000,min(until,prior+2.5));
        trial.solve();
        trial.report(elapsed()-prior);
        answer=trial.answer;
    }
    cout<<"],\"walk\":";
    if(answer.empty()){
        Search walk{graph};
        walk.walk(min(until,elapsed()+max(5.,estimate*2+3.)));
        cout<<"{\"attempts\":"<<walk.attempts<<",\"min_peak\":"<<walk.minpeak
            <<",\"min_over\":"<<walk.best_over<<",\"hit\":"<<(!walk.answer.empty())<<"}";
        answer=walk.answer;
    } else cout<<"null";
    cout<<",\"beams\":[";
    int run=0;
    for(int bias:{25,5,1,0}){
        if(!answer.empty() || elapsed()>=until) break;
        if(run++) cout<<",";
        answer=beam(graph,2000,bias,until);
    }
    cout<<"],\"order\":";
    show(answer);
    cout<<",\"elapsed_s\":"<<elapsed()<<",\"timed_out\":"<<(elapsed()>=until)<<"}\n";
}
