#include <algorithm>
#include <array>
#include <bit>
#include <cassert>
#include <chrono>
#include <cstdint>
#include <iostream>
#include <vector>
#include <unistd.h>
using namespace std;
using U = uint32_t;
using Clock = chrono::steady_clock;

struct Node {
    U readers = 0, bit = 0;
    bool suffix = false;
};
struct Move {
    U need = 0;
    int a, b;
};
struct Stats {
    uint64_t reachable = 0, ready = 0, blocked = 0, fresh = 0, dead = 0;
    U example = 0, options = 0;
    int live = 0;
};

struct Window {
    int n, limit, carry=0, first;
    U full;
    array<Node,512> nodes{};
    array<Move,24> moves{};
    vector<Node> tracked;

    Window(const vector<array<int,3>>& rows, int lo, int hi, int cap):
        n(hi-lo+1),limit(cap),first(lo) {
        assert(n>=1 && n<=24 && lo>=1);
        full=(U(1)<<n)-1;
        for(auto [z,x,y]:rows){
            assert(z>=1 && z<500 && x<z && y<z && x>=-2 && y>=-2);
            if(z<lo) continue;
            int a=x+2,b=y+2;
            if(z>hi){
                nodes[a].suffix=nodes[b].suffix=true;
                continue;
            }
            U bit=U(1)<<(z-lo);
            nodes[z+2].bit=bit;
            nodes[a].readers|=bit;
            nodes[b].readers|=bit;
            moves[z-lo]={nodes[a].bit|nodes[b].bit,a,b};
        }
        for(int v=-2;v<=hi;v++){
            const Node& r=nodes[v+2];
            if(!r.bit && r.suffix) carry++;
            else if(r.suffix || r.readers) tracked.push_back(r);
        }
    }

    int live(U done) const {
        int total=carry;
        for(auto& v:tracked){
            total+=(!v.bit || (done&v.bit)) && (v.suffix || (v.readers & ~done));
        }
        return total;
    }

    bool dies(int id,U after) const {
        const auto& v=nodes[id];
        return !v.suffix && (v.readers&~after)==0;
    }

    U legal(U done,int before,U& ready) const {
        U todo=full^done, good=0;
        ready=0;
        while(todo){
            U bit=todo&-todo;
            todo^=bit;
            auto& t=moves[countr_zero(bit)];
            if((t.need & ~done)!=0) continue;
            ready|=bit;
            U after=done|bit;
            int freed=dies(t.a,after) + (t.a!=t.b && dies(t.b,after));
            // A target with no future read still needs a destination for one instruction.
            if(before-freed+1<=limit) good|=bit;
        }
        return good;
    }

    double pilot() const {
        auto start=Clock::now();
        uint64_t checksum=0;
        // Measure the full transition predicate at many widths, not just reachable masks.
        for(U i=0;i<(1u<<18);i++){
            U done=(i*2654435761U)&full,ready;
            checksum+=legal(done,live(done),ready);
            checksum+=ready;
        }
        double sec=chrono::duration<double>(Clock::now()-start).count();
        cout<<"\"pilot_masks\":262144,\"checksum\":"<<checksum<<",\"pilot_s\":"<<sec<<",";
        return sec;
    }

    void run(bool actual){
        double budget=2;
        if(actual){
            double projected=pilot()*64;
            budget=2*projected+6;
            assert(budget<90);
            cout<<"\"projection_upper_s\":"<<projected<<",\"cutoff_s\":"<<budget<<",";
        }
        auto start=Clock::now();
        vector<uint8_t> parent(full+1,0);
        vector<Stats> layers(n+1);
        parent[0]=255;
        U scanned=0;
        for(U m=0;m<=full;m++){
            if((m&65535)==0 && chrono::duration<double>(Clock::now()-start).count()>budget){
                cerr<<"subset guard"<<endl;
                exit(73);
            }
            scanned++;
            if(!parent[m]) continue;
            auto& row=layers[popcount(m)];
            row.reachable++;
            if(m==full) break;
            int count=live(m);
            assert(count<=limit);
            U ready=0;
            U ok=legal(m,count,ready);
            assert(ready);
            row.ready+=popcount(ready);
            row.blocked+=popcount(ready^ok);
            if(!ok){
                if(!row.dead){
                    row.example=m;
                    row.options=ready;
                    row.live=count;
                }
                row.dead++;
            }
            while(ok){
                U bit=ok&-ok;
                ok^=bit;
                U after=m|bit;
                if(parent[after]) continue;
                parent[after]=uint8_t(countr_zero(bit)+1);
                row.fresh++;
            }
        }
        assert(scanned==full+1);
        vector<int> witness;
        if(parent[full]){
            U m=full;
            while(m){
                int j=parent[m]-1;
                assert(j>=0 && j<n && (m&(1u<<j)));
                witness.push_back(first+j);
                m^=1u<<j;
            }
            reverse(witness.begin(),witness.end());
        }
        double sec=chrono::duration<double>(Clock::now()-start).count();
        assert(sec<budget);
        if(!actual) assert(bool(parent[full])==(limit==2));
        cout<<"\"carry\":"<<carry<<",\"enter\":"<<live(0)<<",\"exit\":"<<live(full)
            <<",\"scanned\":"<<scanned<<",\"seconds\":"<<sec
            <<",\"feasible\":"<<(parent[full]?"true":"false")<<",\"order\":[";
        for(size_t i=0;i<witness.size();++i) cout<<(i?",":"")<<witness[i];
        cout<<"],\"levels\":[";
        for(int i=0;i<=n;i++){
            auto& r=layers[i];
            cout<<(i?",":"")<<"{\"k\":"<<i<<",\"reachable\":"<<r.reachable<<",\"ready\":"<<r.ready
                <<",\"blocked\":"<<r.blocked<<",\"fresh\":"<<r.fresh<<",\"dead\":"<<r.dead
                <<",\"example\":"<<r.example<<",\"options\":"<<r.options<<",\"live\":"<<r.live<<"}";
        }
        cout<<"]";
    }
};

int main(){
    alarm(100);
    int n,lo,hi,cap;
    assert(cin>>n>>lo>>hi>>cap);
    assert(n==258 && lo==106 && hi==129 && cap==48);
    vector<array<int,3>> rows(n);
    for(auto& r:rows) assert(cin>>r[0]>>r[1]>>r[2]);
    vector<array<int,3>> toy={{1,-1,-1},{2,1,-1},{3,-1,-1},{4,3,-1},{5,1,1}};
    cout<<"{\"toy\":{";
    Window(toy,1,5,2).run(false);
    cout<<"},\"impossible\":{";
    Window(toy,1,5,1).run(false);
    cout<<"},\"actual\":{";
    Window(rows,lo,hi,cap).run(true);
    cout<<"}}\n";
}
