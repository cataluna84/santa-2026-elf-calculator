#include "reg_sched.hpp"
#include <bitset>
#include <fstream>
#include <iostream>
#include <map>
#include <set>
#include <stdexcept>
using namespace std;
namespace rs=reg_sched;
using U=uint64_t;
using Clock=chrono::steady_clock;
constexpr int N=320;
using Bits=bitset<N>;
struct Eq{
    U a=0,b=0;
    unsigned op=0;
    bool operator==(const Eq&)const=default;
};
using Graph=map<U,Eq>;
struct Query{
    U mask;
    int root,release,excess;
    Bits kept;
};
using Count=map<string,long long>;
void need(bool ok,const string& s){if(!ok) throw runtime_error(s);}
double dt(Clock::time_point base){return chrono::duration<double>(Clock::now()-base).count();}
string csv(const Count& s,bool header){
    ostringstream line;
    bool first=true;
    for(const auto& [k,v]:s){
        if(!first) line<<',';
        if(header) line<<k; else line<<v;
        first=false;
    }
    return line.str();
}
struct Case{
    string id;
    int head=0,n=0,bits=0;
    rs::PuzzleSpec p;
    Graph g[2];
    vector<U> vals;
    map<U,int> idx;
    Bits only[2],both,initial,target,different,readers[N],active,domain[N],desc[N],cone[N];
    array<int,N> sel{},pa[2]{},pb[2]{},a{},b{},vis{};
    vector<int> order;
    vector<U> masks;
    set<pair<U,U>> unique;
    vector<Query> query;
    vector<U> shorter;
    Count totals,repair;
    map<int,Count> strata;
    set<pair<int,string>> seen;
    int best[2]{};
    string folder;
    U eval(Eq r)const{
        U v=0;
        return rs::eval_op(rs::Op(r.op),r.a,r.b,p.value_limit,v)?v:0;
    }
    void load(istream& in){
        int ns,nt;
        need(bool(in>>id>>p.value_limit>>ns>>nt>>head),"input");
        p.starting_values.resize(ns);
        p.targets.resize(nt);
        for(auto& v:p.starting_values) in>>v;
        for(auto& v:p.targets) in>>v;
        for(auto& parent:g){
            for(int j=0;j<head;j++){
                U x; Eq r;
                need(bool(in>>x>>r.op>>r.a>>r.b),"equation");
                need(x&&eval(r)==x&&parent.emplace(x,r).second,"parent DAG");
            }
        }
        init();
    }
    void init(){
        need(int(g[0].size())==head&&int(g[1].size())==head,"cost");
        best[0]=best[1]=head;
        set<U> universe(p.starting_values.begin(),p.starting_values.end());
        for(auto& parent:g) for(auto& [x,r]:parent) universe.insert(x);
        vals.assign(universe.begin(),universe.end());
        n=vals.size();
        need(n<N,"node cap");
        for(int i=0;i<n;i++) idx[vals[i]]=i;
        for(U v:p.starting_values) initial.set(idx.at(v));
        for(U v:p.targets) target.set(idx.at(v));
        sel.fill(-1);
        Bits used[2];
        for(int i=0;i<n;i++) if(!initial[i]){
            U v=vals[i];
            if(g[0].count(v)&&g[1].count(v)){
                both.set(i);
                if(g[0].at(v)!=g[1].at(v)){
                    different.set(i);
                    sel[i]=bits++;
                }
            }else only[g[1].count(v)].set(i);
            for(int j=0;j<2;j++){
                auto r=g[g[j].count(v)?j:1-j].at(v);
                need(eval(r)==v,"invalid equation");
                pa[j][i]=idx.at(r.a);
                pb[j][i]=idx.at(r.b);
                if(g[j].count(v)){
                    used[j].set(pa[j][i]);
                    used[j].set(pb[j][i]);
                }
            }
        }
        need(bits<63&&bits>0,"recipe bits");
        for(int j=0;j<2;j++){
            U m=j?((1ULL<<bits)-1):0;
            need(bind_mask(m)&&active==(initial|both|only[j]),"parent reconstruction");
        }
        totals={{"head",head},{"changes",bits},{"terminal_changes",(long long)(different&target).count()},
                {"shared_nonstart",(long long)both.count()},{"private_each",(long long)only[0].count()},
                {"diff_read_h",(long long)(different&used[0]).count()},
                {"diff_read_s",(long long)(different&used[1]).count()},
                {"diff_read_both",(long long)(different&used[0]&used[1]).count()},
                {"diff_read_either",(long long)(different&(used[0]|used[1])).count()},
                {"diff_read_internal",(long long)(different&~target&used[0]&used[1]).count()},
                {"possible",1LL<<bits}};
        for(auto k:{"masks","cycles","duplicate","unmixed","mixed","short_controls","controls_selected",
                    "eligible_splices","cheap_splices","internal","diff_internal","cost_pass","cost_diff",
                    "lineage_pass","lineage_diff","changed_reader_h","changed_reader_s","lineage_changed_h",
                    "lineage_changed_s","missing_a","missing_b","missing_both","jobs","same_job","cap_skip",
                    "cost_target_read","lineage_target_read","protected_target_read"}) totals[k]=0;
        for(auto k:{"donor_scheduled","donor_fail","donor_valid","donor_short","bridge_scheduled",
                    "bridge_fail","bridge_valid","bridge_short","jobs_tested","pairs","fresh","has_fresh",
                    "depth3","depth3_skip","two","three","fresh_sets","arithmetic_hits","direct_cap"}) repair[k]=0;
    }
    bool visit(int i,U mask){
        if(active[i]) return true;
        if(vis[i]==1) return false;
        vis[i]=1;
        int j=sel[i]>=0&&((mask>>sel[i])&1);
        a[i]=pa[j][i];
        b[i]=pb[j][i];
        if(!visit(a[i],mask)||!visit(b[i],mask)) return false;
        active.set(i);
        order.push_back(i);
        return true;
    }
    bool bind_mask(U mask){
        order.clear();
        active=initial;
        vis.fill(0);
        for(U x:p.targets) if(!visit(idx.at(x),mask)) return false;
        return true;
    }
    void prepare(){
        U full=(U(1)<<bits)-1;
        mt19937_64 rng(560066);
        if(bits<=17){
            masks.resize(full+1);
            iota(masks.begin(),masks.end(),U(0));
        }else{
            // Both parental neighborhoods plus a fixed interior sample, independent of costs.
            function<void(U,int,int)> rec=[&](U m,int from,int depth){
                masks.push_back(m); masks.push_back(full^m);
                if(depth==4) return;
                for(int i=from;i<bits;i++) rec(m|(U(1)<<i),i+1,depth+1);
            };
            rec(0,0,0);
            for(int j=0;j<131072;j++) masks.push_back(rng()&full);
            sort(masks.begin(),masks.end());
            masks.erase(std::unique(masks.begin(),masks.end()),masks.end());
        }
        shuffle(masks.begin(),masks.end(),rng);
    }
    bool changed_reader(int x,int j)const{
        for(int r=readers[x]._Find_first();r<N;r=readers[x]._Find_next(r)){
            if(only[1-j][r]||a[r]!=pa[j][r]||b[r]!=pb[j][r]) return true;
        }
        return false;
    }
    void scan(U mask){
        ++totals["masks"];
        if(!bind_mask(mask)){++totals["cycles"];return;}
        U z=0;
        for(int x:order) if(sel[x]>=0) z|=U(1)<<sel[x];
        if(!unique.emplace(z,mask&z).second){++totals["duplicate"];return;}
        if((active&only[0]).none()||(active&only[1]).none()){++totals["unmixed"];return;}
        int extra=int(order.size())-head;
        auto& s=strata[extra];
        auto count=[&](const char* k){++s[k];++totals[k];};
        count("mixed");
        if(extra<0){
            count("short_controls");
            if(shorter.size()<96){shorter.push_back(mask);count("controls_selected");}
        }
        for(int i:order){readers[i].reset();cone[i].reset();}
        for(int i:order){readers[a[i]].set(i);readers[b[i]].set(i);}
        for(auto it=order.rbegin();it!=order.rend();++it){
            int i=*it;
            desc[i].reset();
            domain[i].reset();
            if(!target[i]){
                need(readers[i].any(),"dead internal");
                domain[i].set();
            }
            // An ancestor disappears iff every route to a target traverses the export.
            for(int j=readers[i]._Find_first();j<N;j=readers[i]._Find_next(j)){
                if(!target[i]) domain[i]&=domain[j];
                desc[i]|=desc[j];
                desc[i].set(j);
            }
            domain[i].set(i);
            for(int j=domain[i]._Find_first();j<N;j=domain[i]._Find_next(j)) cone[j].set(i);
        }
        bool cheap=false,eligible=false;
        for(int x:order){
            if(!readers[x].any()) continue;
            bool h=changed_reader(x,0),bside=changed_reader(x,1);
            if(target[x]) count("protected_target_read");
            else{
                count("internal");
                if(different[x]) count("diff_internal");
                if(h) count("changed_reader_h");
                if(bside) count("changed_reader_s");
            }
            int released=cone[x].count();
            if(!target[x]){
                s["max_release"]=max(s["max_release"],1LL*released);
                if(h&&bside) count("changed_reader_both");
            }
            if(released<extra+3) continue;
            Bits keep=active&~(cone[x]|desc[x]);
            bool aa=(keep&only[0]).any(),bb=(keep&only[1]).any();
            if(target[x]){
                count("cost_target_read");
                if(aa&&bb) count("lineage_target_read");
                continue;
            }
            cheap=true;
            count("cost_pass");
            if(different[x]) count("cost_diff");
            if(!(aa&&bb)){
                count(!aa&&!bb?"missing_both":!aa?"missing_a":"missing_b");
                continue;
            }
            eligible=true;
            count("lineage_pass");
            if(different[x]) count("lineage_diff");
            if(h) count("lineage_changed_h");
            if(bside) count("lineage_changed_s");
            if(query.size()>=32768){count("cap_skip");continue;}
            // Same retained inputs and export produce the same arithmetic. Keep
            // distinct reader contexts for scheduling by storing different masks.
            if(!seen.emplace(x,keep.to_string()+":"+to_string(extra-released)).second) count("same_job");
            query.push_back({mask,x,released,extra,keep});
            count("jobs");
        }
        if(cheap) count("cheap_splices");
        if(eligible) count("eligible_splices");
    }
    Graph graph(U mask){
        need(bind_mask(mask),"invalid control");
        Graph r;
        for(int i:order){
            int j=sel[i]>=0&&((mask>>sel[i])&1);
            U x=vals[i];
            r[x]=g[g[j].count(x)?j:1-j].at(x);
        }
        return r;
    }
    void schedule(const Graph& r,U mask,bool bridge,U export_value=0){
        string tag=bridge?"bridge":"donor";
        ++repair[tag+"_short"];
        if(repair[tag+"_scheduled"]>=96) return;
        ++repair[tag+"_scheduled"];
        rs::FixedDag d;
        map<U,int> ids;
        set<U> path;
        auto append=[&](U x,int l,int right,unsigned op){
            ids[x]=d.num_nodes++;
            d.values.push_back(x);
            d.is_start.push_back(l<0);
            d.is_target.push_back(find(p.targets.begin(),p.targets.end(),x)!=p.targets.end());
            d.pred_a.push_back(l); d.pred_b.push_back(right);
            d.op.push_back(rs::Op(op));d.any_defined_unit.push_back(false);
        };
        for(U x:p.starting_values){
            if(!ids.count(x)) append(x,-1,-1,0);
            d.start_node_ids.push_back(ids.at(x));
        }
        function<void(U)> rec=[&](U x){
            if(ids.count(x)) return;
            need(path.insert(x).second,"witness cycle");
            auto f=r.at(x);
            need(eval(f)==x,"witness arithmetic");
            rec(f.a);rec(f.b);
            append(x,ids.at(f.a),ids.at(f.b),f.op);
            path.erase(x);
        };
        for(U t:p.targets) rec(t);
        need(ids.size()==r.size()+initial.count()&&int(r.size())<head,"witness count");
        rs::ScheduleOptions opt;
        opt.mode=rs::Mode::Thorough;
        opt.time_budget_ms=240;
        opt.allow_cross_recipes=false;
        opt.early_stop_at_target=true;
        opt.prune_dead_nodes=false;
        opt.seed=560066;
        auto result=rs::schedule_fixed_dag(p,d,opt);
        if(!result.feasible){++repair[tag+"_fail"];return;}
        need(result.program.size()==r.size()&&rs::verify_program(p,result.program).ok,"invalid returned program");
        ++repair[tag+"_valid"];
        if(int(r.size())<best[bridge]){
            best[bridge]=int(r.size());
            if(!folder.empty()){
                ofstream out(folder+"/"+id+"_"+tag+".raw");
                out<<mask<<" "<<export_value<<'\n'<<rs::program_to_json(result.program)<<'\n';
                out.close();
                need(bool(out),"candidate write");
            }
        }
    }
    template<class F> void equations(U x,U y,F f){
        for(Eq r: {Eq{x,y,0},Eq{x,y,1},Eq{y,x,1},Eq{x,y,2},Eq{x,y,3},Eq{y,x,3}}){
            U value=eval(r);
            if(value) f(value,r);
        }
    }
    void solve(const Query& q){
        ++repair["jobs_tested"];
        U t=vals[q.root];
        int budget=q.release-q.excess-1;
        need(budget>=2,"eligibility");
        vector<U> kept,lhs,rhs;
        for(int x=q.kept._Find_first();x<N;x=q.kept._Find_next(x)){
            kept.push_back(vals[x]);
            if(only[0][x]) lhs.push_back(vals[x]);
            if(only[1][x]) rhs.push_back(vals[x]);
        }
        need(!lhs.empty()&&!rhs.empty(),"lineage");
        map<U,Eq> fresh;
        for(auto x:lhs) for(auto y:rhs){
            ++repair["pairs"];
            equations(x,y,[&](U z,Eq r){if(!idx.count(z)) fresh.emplace(z,r);});
        }
        if(fresh.empty()) return;
        ++repair["has_fresh"];
        repair["fresh"]+=fresh.size();
        unordered_map<U,Eq> inverse;
        for(auto k:kept){
            // All six inverse operations are generated from t and k; reconstruct
            // the forward operator instead of assuming commutativity.
            equations(t,k,[&](U z,Eq){
                if(idx.count(z)||inverse.count(z)) return;
                equations(z,k,[&](U y,Eq r){if(y==t) inverse.emplace(z,r);});
            });
        }
        auto record=[&](U z,Eq first,U v,Eq mid,Eq last){
            ++repair[v?"three":"two"];
            ++repair["arithmetic_hits"];
            if(repair["bridge_scheduled"]>=96){++repair["direct_cap"];return;}
            auto r=graph(q.mask);
            need(int(r.size())==q.excess+head,"mixed length");
            r[z]=first;
            if(v) r[v]=mid;
            r[t]=last;
            set<U> remain(p.starting_values.begin(),p.starting_values.end());
            Graph trimmed;
            function<void(U)> rec=[&](U x){
                if(!remain.insert(x).second) return;
                auto f=r.at(x);trimmed.emplace(x,f);rec(f.a);rec(f.b);
            };
            for(auto w:p.targets) rec(w);
            need(int(trimmed.size())==head+q.excess-q.release+(v?3:2),"outside reader lost");
            need(trimmed.count(t)&&trimmed.count(z)&&trimmed.count(first.a)&&trimmed.count(first.b),"bridge not reached");
            schedule(trimmed,q.mask,true,t);
        };
        auto done=repair["arithmetic_hits"];
        for(auto& [z,first]:fresh){
            auto it=inverse.find(z);
            if(it!=inverse.end()) record(z,first,0,{},it->second);
            equations(z,z,[&](U y,Eq r){if(y==t&&r.op!=3) record(z,first,0,{},r);});
        }
        if(budget>=3){
            if(repair["depth3"]<2048){
                ++repair["depth3"];
                for(auto& [z,first]:fresh) for(U k:kept){
                    equations(z,k,[&](U y,Eq r){
                        auto it=inverse.find(y);
                        if(y!=z&&it!=inverse.end()) record(z,first,y,r,it->second);
                    });
                }
            }else ++repair["depth3_skip"];
        }
        if(repair["arithmetic_hits"]>done) ++repair["fresh_sets"];
    }
    void report(){
        ofstream f(folder+"/"+id+"_counts.csv");
        Count out=totals;
        out.insert(repair.begin(),repair.end());
        out["best_h"]=best[0];out["best_b"]=best[1];
        f<<csv(out,true)<<'\n'<<csv(out,false)<<'\n';
        ofstream bins(folder+"/"+id+"_strata.csv");
        Count keys;
        for(auto& [ex,s]:strata) for(auto& [k,c]:s) keys[k]=0;
        bins<<"excess,"<<csv(keys,true)<<'\n';
        for(auto& [ex,s]:strata){
            auto all=keys;
            for(auto& [k,c]:s) all[k]=c;
            bins<<ex<<','<<csv(all,false)<<'\n';
        }
    }
};
void fixture(bool protect){
    Case c;
    c.head=8;c.p.value_limit=100;
    c.p.starting_values={2,3,5};
    c.p.targets={6,10,34};
    if(protect) c.p.targets.push_back(19);
    for(auto& g:c.g) g={{7,{2,5,0}},{14,{7,7,0}},{19,{5,14,0}},{17,{19,2,1}},{34,{17,17,0}}};
    c.g[0].insert({{4,{2,2,0}},{6,{2,4,0}},{10,{4,6,0}}});
    c.g[1].insert({{8,{3,5,0}},{6,{8,2,1}},{10,{2,8,0}}});
    c.init();c.prepare();
    for(auto m:c.masks)c.scan(m);
    need(c.totals["mixed"]==2&&c.shorter.empty(),"synthetic mixed count");
    for(auto q:c.query)c.solve(q);
    if(protect) need(c.query.empty()&&c.best[1]==8,"protected test");
    else need(c.query.size()==2&&c.best[1]==7&&c.repair["bridge_valid"]>=1,"positive bridge");
}
int main(int argc,char** argv){
    try{
        need(argc==3,"parameters");
        auto begin=Clock::now();
        double seconds=stod(argv[2]);
        need(seconds>0&&seconds<=900,"budget");
        fixture(false);fixture(true);
        cout<<"positive=8:7 protected=8:8"<<endl;
        vector<Case> cases(3);
        size_t total=0,pilot=0;
        auto t0=Clock::now();
        for(auto& c:cases){
            c.folder=argv[1];c.load(cin);c.prepare();
            total+=c.masks.size();
            auto count=min<size_t>(16384,c.masks.size());
            for(size_t i=0;i<count;i++)c.scan(c.masks[i]);
            pilot+=count;
        }
        double project=dt(t0)*total/pilot;
        cout<<"pilot_masks="<<pilot<<" total="<<total<<" pilot_sec="<<dt(t0)<<" projected_sec="<<project<<endl;
        need(dt(begin)+project*1.5+45<seconds,"pilot too slow");
        double stop=min(seconds-30,dt(begin)+max(8.,project*2.2));
        for(auto& c:cases){
            for(size_t i=16384;i<c.masks.size();i++){
                if(!(i%1024)) need(dt(begin)<stop,"scan guard");
                c.scan(c.masks[i]);
            }
            auto& s=c.totals;
            need(s["masks"]==s["cycles"]+s["duplicate"]+s["unmixed"]+s["mixed"],"scan drift");
            cout<<c.id<<" masks="<<s["masks"]<<" mixed="<<s["mixed"]<<" cost="<<s["cost_pass"]<<" eligible="<<s["lineage_pass"]<<endl;
            c.report();
        }
        for(auto& c:cases){
            for(auto mask:c.shorter){
                need(dt(begin)<seconds-15,"control guard");
                c.schedule(c.graph(mask),mask,false);
            }
            c.report();
            if(c.query.empty()) continue;
            size_t sample=min<size_t>(64,c.query.size());
            auto start=Clock::now();
            for(size_t i=0;i<sample;i++){
                need(dt(begin)<seconds-10,"repair pilot guard");
                c.solve(c.query[i]);
            }
            double estimate=dt(start)*c.query.size()/sample;
            cout<<c.id<<" jobs="<<c.query.size()<<" probe_n="<<sample<<" sec="<<dt(start)<<" projected="<<estimate<<endl;
            need(dt(begin)+estimate*1.4+10<seconds,"repair projection");
            double deadline=min(seconds-10,dt(begin)+max(8.,estimate*2.2));
            for(size_t i=sample;i<c.query.size();i++){
                need(dt(begin)<deadline,"repair guard");
                c.solve(c.query[i]);
            }
            c.report();
        }
        cout<<"complete seconds="<<dt(begin)<<endl;
    }catch(const exception& e){
        cerr<<e.what()<<endl;
        return 2;
    }
}
