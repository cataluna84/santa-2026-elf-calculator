#include "regbeam_solver.cpp"
#include <fstream>
#include <iomanip>
#include <set>
#include <tuple>

namespace regbeam_v5 {
namespace {
using Values = std::vector<uint64_t>;
using Program = std::vector<santa2026::Instruction>;
using santa2026::Puzzle;
using StateKey = std::tuple<int,int,Values,Values>;

void ensure(bool ok, const std::string& why) {
    if (!ok) throw std::runtime_error(why);
}

#include "gates.inc"

void sentinels() {
    DagBeamState st;
    st.ops = 90;
    st.T_rem = {1,2,3,4,5,6};
    st.est_rem = 20;
    ensure(gate(st,1,100,true)==0, "equality");
    st.est_rem = 20.25;
    ensure(gate(st,1,100,true)==2 && gate(st,1,100,false)==0, "positive");
    ensure(gate(st,0,100,true)==0 && gate(st,1,0,true)==0, "root/unknown incumbent");
    st.ops = 99;
    ensure(gate(st,1,100,true)==1 && gate(st,1,100,false)==1, "earlier filter");
    st.ops = 98;
    ensure(gate(st,1,100,true)==2 && gate(st,1,100,false)==0, "earlier equality");
    st.T_rem = {1};
    st.est_rem = 10;
    ensure(gate(st,1,100,true)==0, "short suffix equality");
    st.est_rem = 9.99;
    ensure(gate(st,1,100,true)==0, "below");
    ensure(estimate_remaining_ops({2,3},{5})==1.0 && estimate_remaining_ops({1},{})==0.0,
           "remaining cost");
    std::cout << "PASS earlier bound > and =, estimate > = <, root, absent incumbent, bypass, short suffix, estimate\n";
}

Values pool(const SsaDag& dag) {
    Values k;
    for (auto& nd : dag.nodes) k.push_back(nd.val);
    std::sort(k.begin(),k.end());
    ensure(std::adjacent_find(k.begin(),k.end())==k.end(),"duplicate value in replay");
    return k;
}

bool has(const Values& k, uint64_t x) {
    return std::binary_search(k.begin(),k.end(),x);
}

Values missing(const Values& targets, const Values& k) {
    Values rem;
    for (uint64_t t : targets) if (!has(k,t)) rem.push_back(t);
    return rem;
}

void certificate(const SsaDag& dag, const SsaDag& original) {
    // Every prefix is a dependency-closed subset with exactly the incumbent
    // edges. The frozen, already verified register program orders its completion.
    std::map<uint64_t,int> index;
    for (size_t i=0;i<original.nodes.size();++i) index.emplace(original.nodes[i].val,int(i));
    std::set<int> done;
    for (size_t i=0;i<dag.nodes.size();++i) {
        const auto& nd = dag.nodes[i];
        int at = index.at(nd.val);
        const auto& orig = original.nodes[at];
        ensure(orig.is_start==nd.is_start && !done.count(at),"inconsistent identity");
        if (!nd.is_start) {
            ensure(nd.pred_a>=0 && nd.pred_b>=0 && nd.pred_a<int(i) && nd.pred_b<int(i)
                && orig.op==nd.op && original.nodes.at(orig.pred_a).val==dag.nodes[nd.pred_a].val
                && original.nodes.at(orig.pred_b).val==dag.nodes[nd.pred_b].val,"wrong edge");
        }
        done.insert(at);
    }
    for (size_t i=0;i<original.nodes.size();++i) if (!done.count(int(i))) {
        const auto& nd = original.nodes[i];
        ensure(!nd.is_start && done.count(nd.pred_a) && done.count(nd.pred_b),"broken continuation");
        done.insert(int(i));
    }
    ensure(done.size()==original.nodes.size(),"incomplete certificate");
}

struct Passage {
    int net=0, cap=0, direct=0, fast=0, quick=0, post=0;
    std::string first="none";
};

Passage extend(DagBeamState& st, const Puzzle& puzzle, const SsaDag& original,
               const LnsRuinResult& ruin, const DagReachability& dr, int idx,
               uint64_t& seed, int incumbent, int k) {
    const int M = int(ruin.R_T_missing.size());
    int max_bits = bit_len(ruin.R_T_missing.back());
    int rem_allow = incumbent+5-st.ops-(int(st.T_rem.size())-1);
    Passage p;
    p.cap = std::min((max_bits>=55)?8:((max_bits>=45)?7:6),rem_allow);
    if (rem_allow<2) p.first="rem_allow";
    CandidateChain ch;
    ch.target=dr.unique_targets[idx];
    ensure(has(st.T_rem,ch.target),"missing next target");
    // Replay only the original producers necessary to close this target.
    // Unrelated precomputation in the linear schedule is not a chain input.
    for (int i=original.n_starts;i<=dr.target_node[idx];++i) {
        auto& v=original.nodes[i];
        if (dr.reach[i].test(idx) && !has(st.K,v.val)) {
            ch.steps.push_back({v.op,original.nodes[v.pred_a].val,original.nodes[v.pred_b].val,v.val});
        }
    }
    ensure(verify_chain_against_K(ch,st.K,puzzle.value_limit,ch.net_ops)
           && ch.net_ops==int(ch.steps.size()) && ch.net_ops>0,"invalid source chain");
    p.net=ch.net_ops;
    p.quick=st.ops+ch.net_ops+std::max(0,int(st.T_rem.size())-1);
    if (p.quick>incumbent+4 && p.first=="none") p.first="pre_append";
    DagBeamState next;
    ensure(append_chain_lns(puzzle,st.dag,compute_dag_liveness(st.dag),ch,next.dag),"append failed");
    p.direct=compute_dag_liveness(next.dag).peak;
    int peak=p.direct;
    if (peak>puzzle.registers) {
        int limit=std::max(puzzle.registers+10,LnsConfig{}.soft_peak_cap);
        p.fast=check_partial_dag_peak(puzzle,next.dag,limit,++seed,false,peak)?1:-1;
        if (p.fast<0 && p.first=="none") p.first="fast_peak_unresolved";
    }
    next.peak_live=peak;
    next.ops=int(next.dag.nodes.size())-next.dag.n_starts;
    next.K=pool(next.dag);
    std::unordered_set<uint64_t> covered{ch.target};
    for (const auto& step : ch.steps) if (has(ruin.R_T_missing,step.out)) covered.insert(step.out);
    for (uint64_t t : st.T_rem) if (!covered.count(t)) next.T_rem.push_back(t);
    int next_cov=M-int(next.T_rem.size());
    ensure(next_cov==k+1 && next_cov<=M && next.ops==st.ops+p.net
        && next.T_rem==missing(dr.unique_targets,next.K),"coverage or cost drift");
    p.post=next.ops+int(next.T_rem.size());
    if (p.post>incumbent+4 && p.first=="none") p.first="post_append";
    next.est_rem=estimate_remaining_ops(next.K,next.T_rem);
    st=std::move(next);
    return p;
}

void audit(const Puzzle& puzzle, const Program& prog, uint64_t base_seed, const std::string& out) {
    auto vr=santa2026::verify_program(puzzle,prog,true);
    ensure(vr.valid && vr.length==int(prog.size()) && vr.peak_live_regs<=puzzle.registers,"incumbent");
    SsaDag original;
    ensure(lift_program_to_dag(puzzle,prog,original),"SSA");
    const int S=original.n_starts;
    const int incumbent=vr.length;
    auto dr=compute_dag_reachability(puzzle,original);
    ensure(missing(dr.unique_targets,pool(original)).empty(),"missing root");
    std::ofstream cuts(out+"/"+puzzle.id+"_cuts.csv");
    std::ofstream log(out+"/"+puzzle.id+"_layers.csv");
    ensure(cuts.good() && log.good(),"output paths");
    cuts << "id,pct,cut_ops,incumbent,peak,nonstart_targets,ripped,M,kept,freed,removed_before_cut,kept_after_cut,root_alias,eligible\n";
    log << "id,pct,k,M,original_write,original_remaining,original_est,original_gate,ops,remaining,incumbent,K,ops_plus_n,limit4,estimate,slack,threshold,margin,continuation,finish,gate,bypass,chain,nominal_cap,quick,post,direct_peak,fast_peak,peak,entry,earlier_path,over_dynamic_path,first_estimate,duplicate,K_hash,T_hash\n";
    log << std::setprecision(17);
    std::map<StateKey,std::string> states;
    int nonstart=0;
    for (int u : dr.target_node) if (u>=S) ++nonstart;
    int total=0;
    for (double frac : kMacroFracs) {
        int pct=int(std::lround(frac*100.0));
        auto ruin=ruin_macro_suffix_dce(puzzle,original,dr,frac,22);
        int split=int(std::lround(frac*incumbent));
        int M=int(ruin.R_T_missing.size());
        bool ok=ruin.valid && M>=3;
        int removed_before=0,kept_after=0;
        for (int u=S;u<int(original.nodes.size());++u) {
            bool kept=has(ruin.K_kept,original.nodes[u].val);
            if (u-S<split && !kept) ++removed_before;
            if (u-S>=split && kept) ++kept_after;
        }
        StateKey root{0,ruin.kept_ops,ruin.K_kept,ruin.R_T_missing};
        cuts << puzzle.id<<','<<pct<<','<<split<<','<<incumbent<<','<<vr.peak_live_regs<<','<<nonstart
             <<','<<ruin.ruined_target_indices.size()<<','<<M<<','<<ruin.kept_ops<<','<<ruin.freed_ops
             <<','<<removed_before<<','<<kept_after<<','<<(states.count(root)?states.at(root):"-")<<','<<ok<<'\n';
        if (!ok) continue;
        ensure(ruin.cur_ops==incumbent && ruin.kept_ops==split-removed_before+kept_after
               && ruin.kept_ops+ruin.freed_ops==incumbent && pool(ruin.kept_dag)==ruin.K_kept
               && missing(dr.unique_targets,ruin.K_kept)==ruin.R_T_missing,"DCE mismatch");
        std::vector<int> order;
        for (int j=0;j<int(dr.target_node.size());++j)
            if (has(ruin.R_T_missing,dr.unique_targets[j])) order.push_back(j);
        std::sort(order.begin(),order.end(),[&](int a,int b){return dr.target_node[a]<dr.target_node[b];});
        ensure(int(order.size())==M && M<=22,"target order");
        DagBeamState st;
        st.dag=ruin.kept_dag;
        st.K=ruin.K_kept;
        st.T_rem=ruin.R_T_missing;
        st.ops=ruin.kept_ops;
        st.peak_live=std::min(compute_dag_liveness(st.dag).peak,vr.peak_live_regs);
        st.est_rem=estimate_remaining_ops(st.K,st.T_rem);
        uint64_t seed=base_seed+17;
        int first=-1, upstream=-1, over=-1;
        for (int k=0;k<=M;++k) {
            Passage info;
            int write=split;
            if (k>0) {
                write=dr.target_node[order[k-1]]-S+1;
                info=extend(st,puzzle,original,ruin,dr,order[k-1],seed,incumbent,k-1);
                if (info.first!="none" && upstream<0) upstream=k;
                if (info.net>info.cap && over<0) over=k;
            }
            certificate(st.dag,original);
            int n=int(st.T_rem.size());
            int cur=st.ops;
            int finish=incumbent;
            int continuation=finish-cur;
            ensure(n==M-k && continuation>=n && cur==int(st.K.size())-S,"remaining costs");
            double slack=8+std::max(0,n-4);
            int on=k==M?-1:gate(st,k,incumbent,true);
            int off=k==M?-1:gate(st,k,incumbent,false);
            if (on==1 && upstream<0) upstream=k;
            if (on==2 && upstream<0 && first<0) first=k;
            // Literal write accounting is a diagnostic only, never an operand pool for replay.
            DagBeamState raw;
            raw.ops=write;
            for (int i=0;i<S+write;++i) raw.K.push_back(original.nodes.at(i).val);
            std::sort(raw.K.begin(),raw.K.end());
            raw.T_rem=missing(dr.unique_targets,raw.K);
            raw.est_rem=estimate_remaining_ops(raw.K,raw.T_rem);
            if (k) ensure(raw.T_rem==st.T_rem,"literal target disagreement");
            StateKey key{k,cur,st.K,st.T_rem};
            auto [it,created]=states.emplace(key,std::to_string(pct)+":"+std::to_string(k));
            log << puzzle.id<<','<<pct<<','<<k<<','<<M<<','<<write<<','<<raw.T_rem.size()<<','<<raw.est_rem
                <<','<<(k==M||!k?-1:gate(raw,k,incumbent,true))<<','<<cur<<','<<n<<','<<incumbent
                <<','<<st.K.size()<<','<<cur+n<<','<<incumbent+4<<','<<st.est_rem<<','<<slack<<','<<incumbent+slack
                <<','<<cur+st.est_rem-(incumbent+slack)<<','<<continuation<<','<<finish<<','<<on<<','<<off
                <<','<<info.net<<','<<info.cap<<','<<info.quick<<','<<info.post<<','<<info.direct<<','<<info.fast
                <<','<<st.peak_live<<','<<info.first<<','<<upstream<<','<<over<<','<<first<<','<<(created?"-":it->second)
                <<','<<hash_k_set(st.K)<<','<<hash_t_rem(st.T_rem)<<'\n';
            ++total;
        }
        ensure(st.T_rem.empty() && st.ops==incumbent && pool(st.dag)==pool(original),"completion parity");
    }
    cuts.flush();
    log.flush();
    ensure(log.good() && cuts.good(),"write");
    std::cout << "PASS " << puzzle.id << " ops="<<incumbent<<" peak="<<vr.peak_live_regs
              <<" cuts=3 states="<<total<<" unique="<<states.size()<<'\n';
}
}
}

int main(int argc, char** argv) {
    using namespace regbeam_v5;
    if (argc==2 && std::string(argv[1])=="checks") {
        sentinels();
        return 0;
    }
    ensure(argc==5,"usage: audit puzzles.csv id seed output_dir");
    auto puzzles=io::load_puzzles_csv(argv[1]);
    auto progs=io::load_programs_csv("head.csv");
    audit(puzzles.at(argv[2]),progs.at(argv[2]),std::stoull(argv[3]),argv[4]);
}
