// Joint minimum-DAG extraction over alternative definitions, plus <=R-register scheduling.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstring>
#include <queue>
#include <random>
#include <unordered_map>
#include <unordered_set>
#include <vector>
using namespace std; typedef uint64_t U64; typedef int32_t I32;
static inline U64 mix(U64 x){x^=x>>30;x*=0xbf58476d1ce4e5b9ULL;x^=x>>27;x*=0x94d049bb133111ebULL;return x^(x>>31);}
static inline U64 inv(int k,U64 u,U64 y,U64 lim){switch(k){
 case 0:return u>y?u-y:0; case 1:return (y<=lim&&u<=lim-y)?u+y:0; case 2:return y>u?y-u:0;
 case 3:return (y>1&&u>y&&u%y==0)?u/y:0; case 4:return (y>1&&u<=lim/y)?u*y:0;
 default:return (u>1&&y>u&&y%u==0)?y/u:0;}}

extern "C" int resolve_d2(const U64*v,int n,const U64*S,int ns,const U64*d1,int nd,U64 lim,int maxw,
                          I32*out_hit,I32*out_d1,I32*out_s,I32*out_code,int cap){
  size_t sz=1; while(sz<(size_t)nd*4)sz<<=1; vector<I32> tab(sz,-1);
  for(int i=0;i<nd;i++){size_t h=mix(d1[i])&(sz-1);while(tab[h]>=0)h=(h+1)&(sz-1);tab[h]=i;}
  int m=0;
  for(int q=0;q<n;q++){int w=0; int off=(int)(mix(v[q])%ns);
    for(int jj=0;jj<ns&&w<maxw;jj++){int j=(jj+off)%ns; for(int k=0;k<6&&w<maxw;k++){U64 x=inv(k,v[q],S[j],lim); if(!x)continue;
      size_t h=mix(x)&(sz-1); while(tab[h]>=0&&d1[tab[h]]!=x)h=(h+1)&(sz-1);
      if(tab[h]>=0){ if(m>=cap)return m; out_hit[m]=q;out_d1[m]=tab[h];out_s[m]=j;out_code[m]=k;m++;w++; }}}}
  return m;
}

struct Sched {
  int n=0; vector<int> A,B; vector<vector<int>> cons; int ns=0;
  vector<int> ord,pos;
  // Local nodes 0..n-1; starts have A=-1.
  int cost(const vector<int>&o,int R,double&soft){
    static thread_local vector<int> def,last,diff; int m=o.size(); def.assign(n,-1); last.assign(n,-1);
    for(int t=0;t<m;t++){int u=o[t];def[u]=t;last[A[u]]=t;last[B[u]]=t;}
    diff.assign(m+2,0);
    for(int v=0;v<n;v++) if(last[v]>=0&&last[v]>def[v]+1){diff[def[v]+1]++;diff[last[v]]--;}
    int live=0,pk=0; soft=0;
    for(int t=0;t<m;t++){live+=diff[t];int w=live+1;if(w>pk)pk=w;if(w>R-2){double d=w-(R-2);soft+=d*d*d;}}
    return pk;
  }
  int solve(int R,int iters,mt19937_64&g){
    double s; int pk=cost(ord,R,s); int m=ord.size(); if(pk<=R)return pk;
    vector<int> best=ord,cur=ord; double cs=s; int bp=pk;
    for(int it=0;it<iters;it++){
      pos.assign(n,-1); for(int t=0;t<m;t++)pos[cur[t]]=t;
      int p=g()%m,u=cur[p]; int lo=max(pos[A[u]],pos[B[u]])+1,hi=m-1; for(int c:cons[u])hi=min(hi,pos[c]-1);
      if(hi<=lo)continue; int q; int r=g()%4; if(r==0)q=lo;else if(r==1)q=hi;else q=lo+g()%(hi-lo+1); if(q==p)continue;
      vector<int> c2=cur;
      if(q>p)rotate(c2.begin()+p,c2.begin()+p+1,c2.begin()+q+1); else rotate(c2.begin()+q,c2.begin()+p,c2.begin()+p+1);
      double s2; int k2=cost(c2,R,s2); double T=4.0*(1.0-(double)it/iters)+0.05;
      if(s2<=cs||exp((cs-s2)/T)*(double)UINT64_MAX>(double)g()){cur.swap(c2);cs=s2; if(k2<bp){bp=k2;best=cur;if(bp<=R)break;}}
    }
    ord=best; return bp;
  }
};

struct Egx {
  int M,ns; const I32*off;const I32*A;const I32*B;const I32*tg;int nt;
  vector<int> stamp,state; int st=0; vector<int> stk;
  // Number of needed non-start nodes under choice ch, or -1 on a cycle.
  int eval(const vector<int>&ch,vector<int>*need){
    st+=2; int cnt=0; if(need)need->clear();
    for(int i=0;i<nt;i++){ int r=tg[i]; if(r<ns||stamp[r]==st+1)continue;
      stk.clear();stk.push_back(r);
      while(!stk.empty()){int u=stk.back();
        if(u<ns||stamp[u]==st+1){stk.pop_back();continue;}
        int e=ch[u];int a=A[e],b=B[e];
        if(stamp[u]!=st){stamp[u]=st; bool push=false;
          if(a>=ns&&stamp[a]!=st+1){if(stamp[a]==st)return -1;stk.push_back(a);push=true;}
          if(b>=ns&&b!=a&&stamp[b]!=st+1){if(stamp[b]==st)return -1;stk.push_back(b);push=true;}
          if(push)continue;}
        else { if((a>=ns&&stamp[a]!=st+1)||(b>=ns&&stamp[b]!=st+1)){
            bool push=false; if(a>=ns&&stamp[a]!=st+1){if(stamp[a]==st)return -1;stk.push_back(a);push=true;}
            if(b>=ns&&stamp[b]!=st+1){if(stamp[b]==st)return -1;stk.push_back(b);push=true;} if(push)continue;} }
        stamp[u]=st+1;cnt++;if(need)need->push_back(u);stk.pop_back();
      }}
    return cnt;
  }
};

// Returns number of recorded solutions. key[] gives the parent's schedule position (-1 when absent).
extern "C" int egx_run(int M,int ns,const I32*off,const I32*A,const I32*B,const I32*init,const I32*tg,int nt,
                       const float*key,int R,int base_total,int slack,U64 seed,int64_t evals,double temp,int sched_iters,
                       int cap,I32*o_total,I32*o_peak,I32*o_choice,I32*o_order,int64_t*stats){
  mt19937_64 g(seed); Egx E{M,ns,off,A,B,tg,nt}; E.stamp.assign(M,0);
  vector<int> base(init,init+M),cur=base,need,nb; int ct=E.eval(cur,&need); if(ct<0)return -1;
  int best=base_total; int raw_best=ct; int nrec=0; int64_t nsched=0,nfail=0,nimp_raw=0,nimp_fail=0; int fail_peak=999;
  unordered_set<U64> seen;
  auto choice_hash=[&](const vector<int>&nd,const vector<int>&ch){U64 h=0;for(int u:nd)h+=mix((U64)u*1000003ULL+ch[u]+7);return h;};
  auto try_sched=[&](const vector<int>&nd,const vector<int>&ch,int total,int iters)->bool{
    if(!seen.insert(choice_hash(nd,ch)).second)return false; nsched++;
    static thread_local vector<int> loc; loc.assign(M,-1); Sched S; S.ns=ns; int n=0; vector<int> glob;
    for(int i=0;i<ns;i++){loc[i]=n++;glob.push_back(i);} for(int u:nd){loc[u]=n++;glob.push_back(u);}
    S.n=n;S.A.assign(n,-1);S.B.assign(n,-1);S.cons.assign(n,{}); vector<double> k(n,-1);
    for(int u:nd){int l=loc[u];S.A[l]=loc[A[ch[u]]];S.B[l]=loc[B[ch[u]]];S.cons[S.A[l]].push_back(l);if(S.B[l]!=S.A[l])S.cons[S.B[l]].push_back(l);k[l]=key[u];}
    // nd is topological. Forward: earliest key from operands; new nodes sit just before their first consumer.
    vector<double> kk(n); for(int i=0;i<ns;i++)kk[i]=-1;
    for(int l=ns;l<n;l++){double mx=max(kk[S.A[l]],kk[S.B[l]]);kk[l]=k[l]>=0?max(k[l],mx+1e-3):mx+1e-3;}
    for(int l=n-1;l>=ns;l--) if(k[l]<0&&!S.cons[l].empty()){double mn=1e18;for(int c:S.cons[l])mn=min(mn,kk[c]);if(mn-1e-3>kk[l])kk[l]=mn-1e-3;}
    vector<int> deg(n,0); for(int l=ns;l<n;l++){deg[l]=(S.A[l]>=ns)+(S.B[l]>=ns&&S.B[l]!=S.A[l]);}
    priority_queue<pair<double,int>,vector<pair<double,int>>,greater<pair<double,int>>> pq;
    for(int l=ns;l<n;l++)if(!deg[l])pq.push({kk[l],l});
    while(!pq.empty()){int l=pq.top().second;pq.pop();S.ord.push_back(l);for(int c:S.cons[l])if(--deg[c]==0)pq.push({kk[c],c});}
    int pk=S.solve(R,iters,g); if(pk>R){nfail++; if(total<best){nimp_fail++;fail_peak=min(fail_peak,pk);} return false;}
    int slot=nrec; if(nrec>=cap){ slot=-1; int w=-1; for(int i=0;i<cap;i++)if(o_total[i]>total&&(w<0||o_total[i]>o_total[w]))w=i; if(w>=0)slot=w; else if(g()%4==0){int i=g()%cap;if(o_total[i]>=total)slot=i;} if(slot<0)return true; } else nrec++;
    o_total[slot]=total;o_peak[slot]=pk; memcpy(o_choice+(int64_t)slot*M,ch.data(),M*4);
    I32*oo=o_order+(int64_t)slot*M; int q=0; for(int l:S.ord)oo[q++]=glob[l]; if(q<M)oo[q]=-1;
    return true; };
  vector<int> feas=base,nfeas=need; int ft=ct; int64_t since=0;
  for(int64_t e=0;e<evals;e++){
    int u=need[g()%need.size()]; int na=off[u+1]-off[u]; if(na<2){since++;continue;}
    int c=off[u]+g()%na; if(c==cur[u])continue;
    int old=cur[u]; cur[u]=c; int t2=E.eval(cur,&nb);
    double T=temp; bool acc= t2>=0&&(t2<=ct||exp((ct-t2)/T)*(double)UINT64_MAX>(double)g());
    if(!acc){cur[u]=old;} else {
      ct=t2;need.swap(nb); if(ct<raw_best)raw_best=ct;
      if(ct<best){nimp_raw++; if(try_sched(need,cur,ct,sched_iters*6)){best=ct;feas=cur;nfeas=need;ft=ct;since=0;}}
      else if(ct<=base_total+slack&&g()%24==0){ if(try_sched(need,cur,ct,sched_iters)&&ct<=best+1){feas=cur;nfeas=need;ft=ct;} }
    }
    if(++since>20000){since=0; if(g()%3==0){cur=base;ct=E.eval(cur,&need);}else{cur=feas;need=nfeas;ct=ft;}}
  }
  stats[0]=raw_best;stats[1]=nsched;stats[2]=nfail;stats[3]=nimp_raw;stats[4]=nimp_fail;stats[5]=fail_peak;
  return nrec;
}

// Feasible plateau walk. A macro is a list of defs; bit 31 marks a root whose current def is replaced.
// Every accepted state is scheduled within R registers. Snapshots go to o_*.
extern "C" int egx_walk(int M,int ns,const I32*DN,const I32*DA,const I32*DB,const I32*init,const I32*tg,int nt,
                        const float*key0,int R,int nm,const I32*moff,const uint32_t*mdef,const uint8_t*mhit,int steps,int slack,int gbest,int Rtie,
                        U64 seed,int it_win,int it_tie,double up_prob,int cap,I32*o_total,I32*o_peak,I32*o_choice,I32*o_order,int64_t*stats){
  mt19937_64 g(seed); Egx E{M,ns,nullptr,DA,DB,tg,nt}; E.stamp.assign(M,0);
  vector<int> cur(init,init+M),need,nb,ch; vector<float> key(key0,key0+M); int ct=E.eval(cur,&need); if(ct<0)return -1;
  int best=ct,nrec=0; vector<char> inneed(M,0); for(int u:need)inneed[u]=1;
  int64_t s_eval=0,s_sched=0,s_fail=0,s_improw=0,s_impfail=0,s_acc=0; int rawbest=ct,failpk=999;
  unordered_set<U64> bad;
  auto apply=[&](int m,vector<int>&c){ c=cur; for(int q=moff[m];q<moff[m+1];q++){int d=mdef[q]&0x7fffffff;int u=DN[d]; if((mdef[q]>>31)||!inneed[u])c[u]=d;} };
  vector<int> ord_g;
  auto sched=[&](const vector<int>&nd,const vector<int>&c,int iters,int&pk,int RR)->bool{
    s_sched++; static thread_local vector<int> loc; loc.resize(M); Sched S;S.ns=ns;int n=0;vector<int> glob;glob.reserve(nd.size()+ns);
    for(int i=0;i<ns;i++){loc[i]=n++;glob.push_back(i);} for(int u:nd){loc[u]=n++;glob.push_back(u);}
    S.n=n;S.A.assign(n,-1);S.B.assign(n,-1);S.cons.assign(n,{});vector<double>k(n,-1),kk(n,-1);
    for(int u:nd){int l=loc[u];S.A[l]=loc[DA[c[u]]];S.B[l]=loc[DB[c[u]]];S.cons[S.A[l]].push_back(l);if(S.B[l]!=S.A[l])S.cons[S.B[l]].push_back(l);k[l]=key[u];}
    for(int l=ns;l<n;l++){double mx=max(kk[S.A[l]],kk[S.B[l]]);kk[l]=k[l]>=0?max(k[l],mx+1e-3):mx+1e-3;}
    for(int l=n-1;l>=ns;l--)if(k[l]<0&&!S.cons[l].empty()){double mn=1e18;for(int x:S.cons[l])mn=min(mn,kk[x]);if(mn-1e-3>kk[l])kk[l]=mn-1e-3;}
    vector<int>deg(n,0);for(int l=ns;l<n;l++)deg[l]=(S.A[l]>=ns)+(S.B[l]>=ns&&S.B[l]!=S.A[l]);
    priority_queue<pair<double,int>,vector<pair<double,int>>,greater<pair<double,int>>>pq;for(int l=ns;l<n;l++)if(!deg[l])pq.push({kk[l],l});
    while(!pq.empty()){int l=pq.top().second;pq.pop();S.ord.push_back(l);for(int x:S.cons[l])if(--deg[x]==0)pq.push({kk[x],x});}
    pk=S.solve(RR,iters,g); if(pk>RR){s_fail++;return false;} ord_g.clear();for(int l:S.ord)ord_g.push_back(glob[l]);return true;};
  int cpk=0;
  auto commit=[&](int t,const vector<int>&c){ for(int u:need)inneed[u]=0; cur=c; need=nb; for(int u:need)inneed[u]=1; ct=t; s_acc++;
    fill(key.begin(),key.end(),-1.f); for(size_t i=0;i<ord_g.size();i++)key[ord_g[i]]=(float)i; };
  auto snap=[&](int total,int pk){ int slot=nrec<cap?nrec++:(int)(g()%cap); if(nrec==cap&&slot==0&&total>best)slot=cap-1;
    o_total[slot]=total;o_peak[slot]=pk;memcpy(o_choice+(int64_t)slot*M,cur.data(),M*4);I32*oo=o_order+(int64_t)slot*M;size_t q=0;for(int u:ord_g)oo[q++]=u;if(q<(size_t)M)oo[q]=-1;};
  auto chash=[&](const vector<int>&nd,const vector<int>&c){U64 h=0;for(int u:nd)h+=mix((U64)u*1000003ULL+c[u]+7);return h;};
  vector<int> hits,ties; for(int m=0;m<nm;m++)(mhit[m]?hits:ties).push_back(m);
  auto wins=[&](const vector<int>&L){ bool any=true; while(any){any=false; vector<pair<int,int>> w;
      for(int m:L){apply(m,ch);int t=E.eval(ch,nullptr);s_eval++;if(t>=0&&t<ct)w.push_back({t,m});}
      sort(w.begin(),w.end()); if(w.size()>24)w.resize(24);
      for(auto&p:w){apply(p.second,ch);int t=E.eval(ch,&nb);U64 h=chash(nb,ch);if(bad.count(h))continue;bool nw=t<gbest; if(nw){s_improw++;rawbest=min(rawbest,t);}int pk;
        bool ok=sched(nb,ch,nw?it_win:it_tie,pk,nw?R:Rtie);
        if(!ok&&nw){bad.insert(h);s_impfail++;failpk=min(failpk,pk);}
        if(ok){commit(t,ch);best=min(best,t);if(nw)gbest=t;cpk=pk;if(nw||t<=gbest+1)snap(t,pk);any=true;break;} } } };
  vector<int> near; auto shortlist=[&]{near.clear();for(int m:hits){apply(m,ch);int t=E.eval(ch,nullptr);s_eval++;if(t>=0&&t<=ct+1)near.push_back(m);}};
  if(nm==0)return nrec; wins(hits); wins(ties); shortlist(); int64_t lastacc=0;
  for(int s=0;s<steps;s++){
    int m; if(!hits.empty()&&g()%5==0)m=hits[g()%hits.size()]; else if(!ties.empty())m=ties[g()%ties.size()]; else m=hits[g()%hits.size()];
    apply(m,ch);int t=E.eval(ch,&nb);s_eval++; if(t<0||t>gbest+slack)continue; if(ch==cur)continue;
    if(t>ct&&(double)g()/(double)UINT64_MAX>pow(up_prob,t-ct))continue;
    int pk; bool nw=t<gbest; if(!sched(nb,ch,nw?it_win:it_tie,pk,nw?R:Rtie))continue; commit(t,ch); cpk=pk;
    if(nw){gbest=t;rawbest=min(rawbest,t);snap(t,pk);} best=min(best,t);
    if(s_acc-lastacc>=24){lastacc=s_acc;shortlist();} wins(near); if(s%16==15)snap(ct,cpk);
  }
  if(s_acc&&cpk)snap(ct,cpk);
  stats[0]=rawbest;stats[1]=s_sched;stats[2]=s_fail;stats[3]=s_improw;stats[4]=s_impfail;stats[5]=failpk;stats[6]=s_acc;stats[7]=s_eval;
  return nrec;
}

extern "C" void egx_eval(int M,int ns,const I32*DN,const I32*DA,const I32*DB,const I32*init,const I32*tg,int nt,
                         int nm,const I32*moff,const uint32_t*mdef,I32*out){
  Egx E{M,ns,nullptr,DA,DB,tg,nt};E.stamp.assign(M,0);vector<int> cur(init,init+M),need;E.eval(cur,&need);
  vector<char> in(M,0);for(int u:need)in[u]=1; vector<pair<int,int>> undo;
  for(int m=0;m<nm;m++){undo.clear();for(int q=moff[m];q<moff[m+1];q++){int d=mdef[q]&0x7fffffff,u=DN[d];if((mdef[q]>>31)||!in[u]){undo.push_back({u,cur[u]});cur[u]=d;}}
    out[m]=E.eval(cur,nullptr);while(!undo.empty()){cur[undo.back().first]=undo.back().second;undo.pop_back();}}
}
