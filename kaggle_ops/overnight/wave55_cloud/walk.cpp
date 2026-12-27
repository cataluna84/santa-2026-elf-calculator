#include "join.hpp"
#include "reg_sched.hpp"
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>

using namespace std;
namespace rs=reg_sched;
using Program=vector<rs::Instruction>;
struct Rule { U a,b; unsigned op; };
using Graph=map<U,Rule>;
using Clock=chrono::steady_clock;
rs::PuzzleSpec spec;
set<U> starts,targets;
mt19937_64 rng;
using Time=Clock::time_point;
Time deadline;
int baseline;
static void ensure(bool ok,const string& why){
    if(!ok) throw runtime_error(why);
}
static U value(Rule r){
    uint64_t out=0;
    return rs::eval_op(static_cast<rs::Op>(r.op),r.a,r.b,spec.value_limit,out)?out:0;
}
static Graph lift(const Program& p){
    ensure(rs::verify_program(spec,p).ok,"invalid program");
    vector<U> reg(48);
    copy(spec.starting_values.begin(),spec.starting_values.end(),reg.begin());
    Graph g;
    for(auto ins:p){
        Rule r{reg[ins.i],reg[ins.j],unsigned(ins.op)};
        U x=value(r);
        ensure(x,"bad step");
        if(!starts.count(x)) g.emplace(x,r);
        reg[ins.d]=x;
    }
    return g;
}
static U signature(const Graph& g){
    U h=14695981039346656037ULL;
    for(auto& [x,r]:g){
        for(U v:{x,r.a,r.b,U(r.op)}) h=(h^v)*1099511628211ULL;
    }
    return h;
}
static vector<U> ordered(const Graph& g){
    set<U> known=starts;
    vector<U> order;
    set<U> open;
    function<void(U)> visit=[&](U x){
        if(known.count(x)) return;
        ensure(open.insert(x).second,"cycle");
        const auto& r=g.at(x);
        ensure(value(r)==x,"wrong recipe");
        visit(r.a);
        visit(r.b);
        known.insert(x);
        open.erase(x);
        order.push_back(x);
    };
    for(U t:targets) visit(t);
    return order;
}
static Program schedule(const Graph& g,const vector<U>& order,bool strict){
    rs::FixedDag d;
    map<U,int> id;
    auto add=[&](U x,int a,int b,unsigned op){
        id[x]=d.num_nodes++;
        d.values.push_back(x);
        d.pred_a.push_back(a);
        d.pred_b.push_back(b);
        d.is_start.push_back(a<0);
        d.is_target.push_back(targets.count(x));
        d.op.push_back(static_cast<rs::Op>(op));
        d.any_defined_unit.push_back(false);
    };
    for(U x:spec.starting_values){
        if(!id.count(x)) add(x,-1,-1,0);
        d.start_node_ids.push_back(id.at(x));
    }
    for(U x:order){
        auto r=g.at(x);
        add(x,id.at(r.a),id.at(r.b),r.op);
    }
    rs::ScheduleOptions opt;
    opt.seed=rng();
    opt.mode=strict?rs::Mode::Thorough:rs::Mode::Fast;
    opt.time_budget_ms=strict?450:10;
    opt.early_stop_at_target=true;
    opt.allow_cross_recipes=false;
    opt.prune_dead_nodes=false;
    auto result=rs::schedule_fixed_dag(spec,d,opt);
    if(!result.feasible) return {};
    ensure(result.program.size()==order.size()&&rs::verify_program(spec,result.program).ok,"bad scheduled output");
    return result.program;
}
struct Split {
    U t;
    set<U> cone,ban;
};
static vector<Split> cuts(const Graph& g){
    map<U,set<U>> users;
    for(auto& [x,r]:g){
        users[r.a].insert(x);
        users[r.b].insert(x);
    }
    vector<Split> list;
    for(auto& [x,rule]:g){
        if(!targets.count(x)&&users[x].size()<2) continue;
        Split c{x,{x},{}};
        vector<U> work{x};
        while(!work.empty()){
            auto r=g.at(work.back());
            work.pop_back();
            for(U a:{r.a,r.b}){
                if(starts.count(a)||targets.count(a)||c.cone.count(a)) continue;
                if(all_of(users[a].begin(),users[a].end(),[&](U z){return c.cone.count(z);})){
                    c.cone.insert(a);
                    work.push_back(a);
                }
            }
        }
        if(c.cone.size()<2) continue;
        c.ban=c.cone;
        work.push_back(x);
        while(!work.empty()){
            U a=work.back();
            work.pop_back();
            for(U y:users[a]) if(c.ban.insert(y).second) work.push_back(y);
        }
        list.push_back(move(c));
    }
    shuffle(list.begin(),list.end(),rng);
    stable_sort(list.begin(),list.end(),[](const Split& a,const Split& b){
        return min<size_t>(5,a.cone.size())>min<size_t>(5,b.cone.size());
    });
    return list;
}
struct Pool {
    vector<U> v;
    vector<Rule> rules;
    unsigned k;
    explicit Pool(const Graph& g,const Split& c){
        v.assign(starts.begin(),starts.end());
        for(auto& [x,r]:g) if(!c.ban.count(x)) v.push_back(x);
        shuffle(v.begin(),v.end(),rng);
        k=v.size();
        rules.resize(k);
        unordered_set<U> seen(v.begin(),v.end());
        for(unsigned i=0;i<k;i++) for(unsigned j=0;j<k;j++) for(unsigned op=0;op<4;op++){
            if((op==0||op==2)&&i>j) continue;
            Rule r{v[i],v[j],op};
            U x=value(r);
            if(x&&x!=c.t&&seen.insert(x).second){
                rules.push_back(r);
                v.push_back(x);
            }
        }
    }
    U materialize(Graph& child,const Split& c,unsigned code)const{
        unsigned n=v.size();
        if(code<k) return v.at(code);
        if(code<n){
            U x=v.at(code);
            if(c.ban.count(x)&&!c.cone.count(x)) return 0;
            child.emplace(x,rules[code]);
            return x;
        }
        unsigned off=code-n,j=off/6,op=off%6;
        U a=materialize(child,c,k+j/k),b=v.at(j%k);
        if(!a) return 0;
        const unsigned ops[]={0,1,1,2,3,3};
        if(op==2||op==5) swap(a,b);
        Rule r{a,b,ops[op]};
        U x=value(r);
        ensure(x!=0,"GPU reconstruction");
        if(x==c.t||(c.ban.count(x)&&!c.cone.count(x))) return 0;
        if(!starts.count(x)) child.emplace(x,r);
        return x;
    }
};
struct Counts{
    U calls=0,matches=0,discard=0,blocked=0,over=0,repeat=0,complete=0,raw_short=0,shorter=0;
    U novel=0,sched=0,valid=0,strict=0,neutral=0,up=0,fail=0,strict_fail=0;
    U bydepth[6]{};
};
static bool expired(){return Clock::now()>=deadline;}
struct Candidate {
    Graph g;
    vector<U> order;
    int fresh;
};
static vector<Candidate> repairs(const Graph& g,const Split& c,int allowed,Counts& stats,set<U>& known){
    Pool pool(g,c);
    int budget=min(5,int(c.cone.size())+allowed-int(g.size()));
    if(budget<2) return {};
    Query q=search(pool.v,pool.k,c.t,spec.value_limit,budget);
    ++stats.calls;
    ++stats.bydepth[budget];
    stats.matches+=q.attempted;
    stats.discard+=q.collision;
    Graph kept=g;
    for(U x:c.cone) kept.erase(x);
    vector<Candidate> candidates;
    for(auto& hit:q.hits){
        Graph child=kept;
        U x=pool.materialize(child,c,hit.x),y=pool.materialize(child,c,hit.y);
        if(!x||!y||x==c.t||y==c.t){++stats.blocked;continue;}
        Rule rule{x,y,hit.op};
        ensure(value(rule)==c.t,"GPU residual");
        child.emplace(c.t,rule);
        auto order=ordered(child);
        if(int(order.size())>allowed){++stats.over;continue;}
        bool raw=int(child.size())<baseline;
        if(order.size()!=child.size()){
            Graph trimmed;
            for(U v:order) trimmed[v]=child.at(v);
            child.swap(trimmed);
        }
        if(!known.insert(signature(child)).second){++stats.repeat;continue;}
        ++stats.complete;
        stats.raw_short+=raw;
        stats.shorter+=int(child.size())<baseline;
        int fresh=count_if(order.begin(),order.end(),[&](U v){return !g.count(v);});
        stats.novel+=fresh>0;
        if(!fresh&&child.size()>=g.size()) continue;
        candidates.push_back({move(child),move(order),fresh});
    }
    shuffle(candidates.begin(),candidates.end(),rng);
    stable_sort(candidates.begin(),candidates.end(),[](const Candidate& a,const Candidate& b){
        return a.g.size()!=b.g.size()?a.g.size()<b.g.size():a.fresh>b.fresh;
    });
    return candidates;
}

static void init(){
    starts.insert(spec.starting_values.begin(),spec.starting_values.end());
    targets.insert(spec.targets.begin(),spec.targets.end());
}
static void fixture(){
    spec.starting_values={2,3};
    spec.targets={11};
    spec.value_limit=100;
    init();
    baseline=3;
    Graph g{{4,{2,2,0}},{8,{4,4,0}},{11,{8,3,0}}};
    auto list=cuts(g);
    ensure(list.size()==1&&list.front().cone.size()==3,"cut control");
    Counts stats;
    set<U> known;
    auto cand=repairs(g,list.front(),2,stats,known);
    auto it=find_if(cand.begin(),cand.end(),[](const Candidate& x){return x.g.count(9)&&x.order.size()==2;});
    ensure(it!=cand.end()&&schedule(it->g,it->order,true).size()==2,"3->2 reconstruction");
    Pool p(g,list.front());
    ensure(search(p.v,p.k,41,100,2).hits.empty(),"unreachable");
    auto bigger=search(p.v,p.k,11,100,5);
    ensure(!bigger.hits.empty(),"deep join");
    cout<<"cuda_positive=3:2 negative=41 deep=ok\n";
}

static Program read_input(){
    int n,m;
    cin>>spec.value_limit>>n>>m>>baseline;
    ensure(cin.good()&&n>0&&n<=48&&m>0&&baseline>0,"input");
    spec.starting_values.resize(n);
    spec.targets.resize(m);
    for(auto& x:spec.starting_values) cin>>x;
    for(auto& x:spec.targets) cin>>x;
    init();
    Program prog;
    for(int l=0;l<baseline;l++){
        char op;
        int a,b,d;
        rs::Op code;
        ensure(bool(cin>>op>>a>>b>>d)&&rs::char_to_op(op,code)&&min({a,b,d})>=0&&max({a,b,d})<48,"instruction");
        prog.push_back({code,uint8_t(a),uint8_t(b),uint8_t(d)});
    }
    return prog;
}

static void run(int gpu,U seed,int seconds,const string& out){
    auto input=read_input();
    Graph anchor=lift(input),cur=anchor;
    ensure(int(ordered(cur).size())==baseline&&cur.size()==input.size(),"lossy warm start");
    U initial=signature(cur);
    Program best=input;
    Counts stats;
    set<U> known{initial};
    ofstream events(out+".events");
    auto t0=Clock::now();
    deadline=t0+chrono::seconds(seconds);
    int epochs=0,bridges=0;
    // A one-write overage is a temporary bridge. Only a verified tie or
    // strict child may replace the warm graph at a transaction boundary.
    while(!expired()&&int(best.size())==baseline&&stats.valid<512){
        bool moved=false;
        ++epochs;
        auto list=cuts(cur);
        ensure(!list.empty(),"no cut");
        auto commit=[&](const vector<Candidate>& repairs){
            int tried=0;
            for(const auto& child:repairs){
                if(expired()||int(child.order.size())>baseline) break;
                bool strict=int(child.order.size())<baseline;
                if(!strict&&tried>=6) break;
                ++tried;
                ++stats.sched;
                auto p=schedule(child.g,child.order,strict);
                if(p.empty()){
                    ++stats.fail;
                    stats.strict_fail+=strict;
                    continue;
                }
                ensure(lift(p).size()==child.g.size(),"schedule drift");
                ++stats.valid;
                stats.strict+=strict;
                stats.neutral+=!strict;
                cur=child.g;
                events<<rs::program_to_json(p)<<'\n';
                if(strict) best=p;
                return true;
            }
            return false;
        };
        for(const auto& cut:list){
            if(expired()) break;
            auto cand=repairs(cur,cut,baseline+1,stats,known);
            if(commit(cand)){ moved=true; break; }
            auto it=find_if(cand.begin(),cand.end(),[](const Candidate& c){return int(c.order.size())==baseline+1&&c.fresh;});
            if(it==cand.end()||expired()) continue;
            ++stats.up;
            auto seconds_list=cuts(it->g);
            int tried=0;
            for(const auto& second:seconds_list){
                if(expired()||tried>=5) break;
                if(second.t==cut.t||second.cone.size()<3) continue;
                ++tried;
                auto follow=repairs(it->g,second,baseline,stats,known);
                if(commit(follow)){
                    moved=true;
                    ++bridges;
                    break;
                }
            }
            if(moved) break;
        }
        if(!moved||epochs%12==0) cur=anchor;
    }
    events.close();
    ensure(bool(events)&&stats.calls&&rs::verify_program(spec,best).ok,"output");
    ofstream final(out+".raw");
    final<<rs::program_to_json(best)<<'\n';
    final.close();
    ensure(bool(final),"raw");
    cout<<"gpu="<<gpu<<" seed="<<seed<<" initial="<<initial<<" ops="<<baseline<<" final="<<best.size()
        <<" calls="<<stats.calls<<" hits="<<stats.matches<<" bin_loss="<<stats.discard
        <<" blocked="<<stats.blocked<<" over="<<stats.over<<" repeat="<<stats.repeat
        <<" complete="<<stats.complete<<" raw_short="<<stats.raw_short<<" dce_short="<<stats.shorter
        <<" fresh="<<stats.novel<<" sched="<<stats.sched<<" valid="<<stats.valid<<" fail="<<stats.fail
        <<" strict="<<stats.strict<<" strict_fail="<<stats.strict_fail<<" neutral="<<stats.neutral<<" up="<<stats.up
        <<" bridge_success="<<bridges<<" epochs="<<epochs;
    for(int i=2;i<=5;i++) cout<<" d"<<i<<"="<<stats.bydepth[i];
    cout<<" ms="<<chrono::duration_cast<chrono::milliseconds>(Clock::now()-t0).count()<<'\n';
}
int main(int argc,char** argv){
    try{
        ensure(argc==3||argc==5,"arguments");
        int gpu=stoi(argv[1]);
        device_init(gpu);
        if(argc==3){
            ensure(string(argv[2])=="check","fixture");
            fixture();
        } else {
            U seed=stoull(argv[2]);
            rng.seed(seed);
            run(gpu,seed,stoi(argv[3]),argv[4]);
        }
    } catch(const exception& e){
        cerr<<e.what()<<'\n';
        return 1;
    }
}
