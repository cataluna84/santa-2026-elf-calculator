using U = unsigned long long;
using uint = unsigned;
using byte = unsigned char;
constexpr int N=512, EXTRA=16, B=N+EXTRA, S=32, E=4, L=16, D=24, R=6*N*N;
constexpr int HASH=1<<21, PROBE=128, MAXCODE=4096;
#define DVC __device__ __forceinline__
#define KERNEL(k) extern "C" __global__ void k(Input* p, Graph* g, Work* w, Output* out, int base, int end, int arg)
#define EACH int ix=base+blockIdx.x*blockDim.x+threadIdx.x; if(ix>=end)return

struct Inst { int op,a,b,d; };
struct Input { U limit,start[48],target[N]; int ns,nt,len,regs; Inst raw[MAXCODE]; };
struct Edge { int a,b,op; };
struct Step { U a,b,v; int op; };
struct Offer { Step leg[3]; int size,family; };
struct Batch { Offer item[L]; int count,legs; };
struct Site { int hub,goal,n,removed[D]; byte cut[N]; };
struct Epoch {
    byte rooted[N],need[N];
    int task[D],nt,blocked,missing;
    uint top[4][L],hits[4];
    Batch batch[2];
};
struct Match { int kind,seed,second; };
struct Graph {
    U val[N],key[HASH];
    int old[HASH],seed[HASH],low[HASH],high[HASH];
    Match eq[R];
    Edge original[N];
    int n,s,reg[N],fan[N],nh,hubs[N];
    byte target[N];
    Site site[S];
    Epoch epoch[S][E];
};
struct State {
    int count,extra,missing,cost,payment;
    int order[B];
    Edge recipe[B];
    U fresh[EXTRA];
    byte live[B],need[B],bought[B];
};
struct Trial { State test; int result,reach,retired,legs,score; };
struct Schedule { int stack[B],order[B],uses[B],reg[B]; byte seen[B]; };
struct Work { State owned[2*S]; Trial attempt[2*S][L]; Schedule plan[2*S]; };
#define GEN_FIELDS \
    int anchor,wanted,removed,requested,skipped,probes,one,pair,chain,forked, \
        emit_one,emit_pair,emit_chain,emit_fork,rounds,empty,repairs,repeats
struct Gen { GEN_FIELDS; U fingerprint; };
#define ARM_FIELDS \
    int scored,charged,actual,duplicate,unrooted,no_demand,progress,projected_gain, \
        reached,paid,neutral,debt,chosen,bundles,joint_only,added,restored, \
        targets_before,targets_after,missing,purchases,retained,cost,placements,fit,peak
struct Arm { ARM_FIELDS; Inst code[B]; };
struct Output {
    int error,math,n,s,shared,repeated,sites,legal,seeds,probes,inverse,chains,links,control;
    Gen gen[S];
    Arm arm[2*S];
};
static_assert(sizeof(Graph)<(80ULL<<20) && sizeof(Work)<(16ULL<<20),"allocation");
static_assert(sizeof(Input)==70040 && sizeof(Gen)==80 && sizeof(Arm)==8552,"wire format");
static_assert(sizeof(Output)==549944,"output size");

DVC uint mix(uint x) {
    x=(x^(x>>16))*0x7feb352dU;
    x=(x^(x>>15))*0x846ca68bU;
    return x^(x>>16);
}
DVC int min2(int a,int b) {return a<b?a:b;}
DVC void fail(Output* out,int flag) {atomicOr(&out->error,flag);}
DVC U calc(U a,U b,int op,U lim) {
    if(!a||!b||a>lim||b>lim)return 0;
    switch(op) {
        case 0:return a<=lim-b?a+b:0;
        case 1:return a>b?a-b:0;
        case 2:return b>a?b-a:0;
        case 3:return a<=lim/b?a*b:0;
        case 4:return a%b==0?a/b:0;
        case 5:return b%a==0?b/a:0;
        default:return 0;
    }
}
DVC U inverse(U t,U b,int op,U lim) {
    return calc(t,b,op==0?1:op==1?0:op==3?4:op==4?3:op,lim);
}
DVC int key(Graph* g,Output* o,U x,bool add=false) {
    uint j=mix(uint(x)^mix(uint(x>>32)))&(HASH-1);
    for(int k=0;k<PROBE;++k,j=(j+1)&(HASH-1)) {
        U found=add?atomicCAS(g->key+j,0ULL,x):g->key[j];
        if(found==x||!found)return found||add?int(j):-1;
    }
    fail(o,1);
    return -1;
}
DVC int old(Graph* g,Output* o,U x) {
    int h=key(g,o,x);
    return h<0?-1:g->old[h]-1;
}
DVC int insert(Graph* g,Output* o,U x) {
    int h=key(g,o,x,true);
    if(h<0)return -1;
    if(g->old[h])return g->old[h]-1;
    if(g->n>=N){fail(o,2);return -1;}
    g->val[g->n++]=x;
    g->old[h]=g->n;
    return g->n-1;
}
DVC bool reads(Edge e,int i) {return e.a==i||e.b==i;}
DVC int left(int r,int n) {return r/6/n;}
DVC int right(int r,int n) {return r/6%n;}
DVC Edge decode(int r,int n) {return {left(r,n),right(r,n),r%6};}

KERNEL(unpack) {
    EACH;
    int reg[48];
    for(int i=0;i<48;++i)reg[i]=-1;
    for(int i=0;i<p->ns;++i) {
        int j=insert(g,out,p->start[i]);
        if(j<0)return;
        reg[i]=j;g->reg[j]=i;
    }
    g->s=g->n;
    for(int i=0;i<p->len;++i) {
        Inst in=p->raw[i];
        if(uint(in.a)>=p->regs||uint(in.b)>=p->regs||uint(in.d)>=p->regs){fail(out,4);return;}
        int a=reg[in.a],b=reg[in.b];
        if(a<0||b<0){fail(out,4);return;}
        U v=calc(g->val[a],g->val[b],in.op,p->limit);
        if(!v){fail(out,4);return;}
        int next=g->n,t=insert(g,out,v);
        if(t<0)return;
        reg[in.d]=t;
        if(t==next) {
            g->original[t]={a,b,in.op};
            ++g->fan[a];if(b!=a)++g->fan[b];
        } else ++out->repeated;
    }
    for(int i=0;i<p->nt;++i) {
        int t=old(g,out,p->target[i]);
        if(t<0){fail(out,4);return;}
        g->target[t]=1;
    }
    for(int i=g->s;i<g->n;++i)if(g->fan[i]>=2)g->hubs[g->nh++]=i;
    out->n=g->n;out->s=g->s;out->shared=g->nh;
    U lim=~0ULL;
    out->math=calc(lim,2,3,lim)==0 && !calc(lim,1,0,lim) && !calc(4,4,1,lim)
        && !calc(7,3,4,lim) && calc(3,9,5,lim)==3 && !inverse(13,2,3,lim);
    for(int k=0;k<6;++k) {
        U a=(k==2||k==5)?3:12,b=15-a;
        if(inverse(calc(a,b,k,lim),b,k,lim)!=a)out->math=0;
    }
}

// The incidence index has no reachability, damage, cost or arm information.
// Keep one deterministic numeric witness per value, preferring early operands.
KERNEL(index_values) {
    EACH;
    int n=g->n;
    Edge d=decode(ix,n);
    if(d.a<d.b)return;
    U x=calc(g->val[d.a],g->val[d.b],d.op,p->limit);
    if(!x)return;
    int slot=key(g,out,x,true);
    if(slot>=0) {
        if(!atomicMax(g->seed+slot,R-ix))atomicAdd(&out->seeds,1);
        atomicAdd(&out->legal,1);
    }
}
KERNEL(index_requests) {
    EACH;
    int n=g->n,t=left(ix,n),b=right(ix,n);
    if(t<g->s||t==b)return;
    U x=inverse(g->val[t],g->val[b],ix%6,p->limit);
    if(!x||x==g->val[t])return;
    atomicAdd(&out->probes,1);
    int h=key(g,out,x);
    if(h>=0) {
        int id=g->old[h]-1;
        if(id>=0)g->eq[ix]={1,id,0};
        else {
            g->eq[ix]={2,R-g->seed[h],h};
            atomicMax(g->low+h,R-ix);
            atomicMax(g->high+h,ix+1);
        }
        atomicAdd(&out->inverse,1);
        return;
    }
    // One fixed second inverse probe per absent signature, not a Cartesian join.
    uint m=mix(ix+113U);
    int d=(m>>8)%n,op=m%6;
    U y=inverse(x,g->val[d],op,p->limit);
    if(!y||d==t||y==x)return;
    atomicAdd(&out->chains,1);
    int j=key(g,out,y);
    if(j>=0&&!g->old[j]) {
        g->eq[ix]={3,R-g->seed[j],6*d+op};
        atomicAdd(&out->links,1);
    }
}

DVC void remove_node(Site& u,int x,int s) {
    if(x>=s&&!u.cut[x]&&u.n<u.goal) {
        u.cut[x]=1;
        u.removed[u.n++]=x;
    }
}
KERNEL(damage) {
    EACH;
    if(!g->nh)return;
    Site& u=g->site[ix];
    int band=ix<16?0:ix<26?1:2;
    int lo=band==0?0:band==1?16:26;
    int width=band==0?16:band==1?10:6;
    int j=ix-lo;
    if(j>=g->nh)return;
    int h=g->hubs[((2*j+1)*g->nh)/(2*min2(width,g->nh))];
    u.hub=h;
    u.goal=band==0?4:band==1?12:24;
    remove_node(u,h,g->s);
    for(int k=0;k<u.n&&u.n<u.goal;++k) {
        int t=u.removed[k];
        Edge e=g->original[t];
        bool forward=((ix+k)&1)!=0;
        for(int pass=0;pass<2&&u.n<u.goal;++pass) {
            if(forward==(pass==0)) {
                for(int q=t+1;q<g->n&&u.n<u.goal;++q)
                    if(reads(g->original[q],t))remove_node(u,q,g->s);
            } else {
                remove_node(u,e.a,g->s);remove_node(u,e.b,g->s);
            }
        }
    }
    int pos=0;
    for(int t=g->s;t<g->n;++t)if(u.cut[t])u.removed[pos++]=t;
    Gen& gen=out->gen[ix];
    gen.anchor=h;gen.wanted=u.goal;gen.removed=u.n;
    atomicAdd(&out->sites,1);
}
DVC int prefix(const Site& u,int stage) {return u.n*stage/E;}

// A reference prefix, fixed before either policy runs, makes later offers
// available as the damage is repaired without leaking one policy to the other.
KERNEL(demands) {
    EACH;
    Site& u=g->site[ix/E];
    if(!u.n)return;
    Epoch& e=g->epoch[ix/E][ix%E];
    int count=prefix(u,ix%E),last=count?u.removed[count-1]:-1;
    for(int i=0;i<g->n;++i) {
        bool ok=i<g->s;
        if(!ok&&(!u.cut[i]||i<=last)) {
            Edge r=g->original[i];
            ok=e.rooted[r.a]&&e.rooted[r.b];
        }
        e.rooted[i]=ok;
        if(!ok&&g->target[i]) {e.need[i]=1;++e.missing;}
    }
    for(int i=g->n-1;i>=g->s;--i)if(e.need[i]) {
        Edge r=g->original[i];
        if(!e.rooted[r.a])e.need[r.a]=1;
        if(!e.rooted[r.b])e.need[r.b]=1;
        ++e.blocked;
    }
    for(int group=0;group<3;++group)
        for(int i=g->s;i<g->n&&e.nt<D;++i)if(e.need[i]) {
            int cat=g->target[i]?0:u.cut[i]?1:2;
            if((cat+ix%E)%3==group)e.task[e.nt++]=i;
        }
}
DVC void record(Epoch& e,int fam,int r,int salt) {
    atomicAdd(&e.hits[fam],1U);
    uint v=((mix(uint(r)^mix(salt))&2047U)<<21)|uint(r+1);
    for(int k=0;k<L;++k) {
        uint prev=atomicMax(&e.top[fam][k],v);
        if(!prev||prev==v)return;
        v=prev<v?prev:v;
    }
}
DVC int partner(Graph* g,int r,int h) {
    int a=R-g->low[h],b=g->high[h]-1;
    return left(a,g->n)!=left(r,g->n)?a:b;
}
KERNEL(sample) {
    EACH;
    int n=g->n,q=ix/(6*n),epoch=q/D,j=q%D;
    Epoch& e=g->epoch[epoch/E][epoch%E];
    if(j>=e.nt)return;
    int c=(ix/6)%n;
    if(!e.rooted[c])return;
    int r=6*n*e.task[j]+ix%(6*n);
    Match m=g->eq[r];
    if(!m.kind)return;
    if(m.kind==1) {
        if(e.rooted[m.seed])record(e,0,r,epoch);
        return;
    }
    Edge z=decode(m.seed,n);
    if(!e.rooted[z.a]||!e.rooted[z.b])return;
    if(m.kind==3) {
        if(e.rooted[m.second/6])record(e,2,r,epoch);
        return;
    }
    record(e,1,r,epoch);
    int r2=partner(g,r,m.second);
    if(left(r2,n)!=left(r,n)&&e.need[left(r2,n)]&&e.rooted[right(r2,n)])
        record(e,3,r,epoch);
}
DVC Step finish(Graph* g,U x,int r) {
    return {x,g->val[right(r,g->n)],g->val[left(r,g->n)],r%6};
}
DVC void expand(Input* p,Graph* g,Offer& a,int f,int r) {
    Match m=g->eq[r];
    a.family=f;
    a.size=f==3?3:f+1;
    if(!f) {a.leg[0]=finish(g,g->val[m.seed],r);return;}
    Edge z=decode(m.seed,g->n);
    U x=calc(g->val[z.a],g->val[z.b],z.op,p->limit);
    a.leg[0]={g->val[z.a],g->val[z.b],x,z.op};
    if(f==2) {
        U d=g->val[m.second/6];
        U y=calc(x,d,m.second%6,p->limit);
        a.leg[1]={x,d,y,m.second%6};
        a.leg[2]=finish(g,y,r);
    } else {
        a.leg[1]=finish(g,x,r);
        if(f==3)a.leg[2]=finish(g,x,partner(g,r,m.second));
    }
}
DVC U stamp(U h,U x) {return (h^x)*1099511628211ULL;}
KERNEL(freeze) {
    EACH;
    Site& u=g->site[ix];
    if(!u.n)return;
    Gen& gen=out->gen[ix];
    int seen[128],ns=0;
    U hash=stamp(14695981039346656037ULL,u.hub);
    for(int j=0;j<u.n;++j)hash=stamp(hash,u.removed[j]);
    for(int t=0;t<E;++t) {
        Epoch& e=g->epoch[ix][t];
        gen.requested+=e.nt;gen.skipped+=e.blocked-e.nt;gen.probes+=6*g->n*e.nt;
        gen.one+=e.hits[0];gen.pair+=e.hits[1];gen.chain+=e.hits[2];gen.forked+=e.hits[3];
        int repairs=prefix(u,t+1)-prefix(u,t);
        gen.repairs+=repairs;
        int cur[4]={0,0,0,0};
        for(int round=0;round<2;++round) {
            Batch& b=e.batch[round];
            int room=L-(repairs+round)/2;
            int start=(ix+t+round)%4;
            for(int k=0;k<L&&b.legs<room;++k) {
                int f=-1;
                for(int j=0;j<4;++j) {
                    int i=(start+j)%4;
                    int len=i==3?3:i+1;
                    if(cur[i]<L&&e.top[i][cur[i]]&&b.legs+len<=room) {f=i;break;}
                }
                if(f<0)break;
                int r=int(e.top[f][cur[f]++]&0x1fffffU)-1;
                int code=4*r+f;
                for(int q=0;q<ns;++q)if(seen[q]==code){++gen.repeats;break;}
                seen[ns++]=code;
                Offer& a=b.item[b.count++];
                expand(p,g,a,f,r);
                start=(f+1)%4;
                b.legs+=a.size;
                gen.emit_one+=f==0;gen.emit_pair+=f==1;gen.emit_chain+=f==2;gen.emit_fork+=f==3;
                hash=stamp(stamp(hash,r),f);
                for(int q=0;q<a.size;++q) {
                    Step z=a.leg[q];
                    if(!z.v||calc(z.a,z.b,z.op,p->limit)!=z.v)fail(out,8);
                    hash=stamp(stamp(stamp(stamp(hash,z.a),z.b),z.op),z.v);
                }
            }
            hash=stamp(hash,b.legs);
            ++gen.rounds;gen.empty+=!b.legs;
        }
    }
    gen.fingerprint=hash;
}
DVC void append(State& s,int t,Edge r,bool bought) {
    s.live[t]=1;s.bought[t]=bought;s.recipe[t]=r;s.order[s.count++]=t;
}
DVC void reach(Graph* g,Site& site,State& s) {
    for(int i=g->s;i<g->n;++i)if(!s.live[i]&&!site.cut[i]) {
        Edge r=g->original[i];
        if(s.live[r.a]&&s.live[r.b])append(s,i,r,false);
    }
}
DVC void require_edge(State& s,Edge r) {
    s.need[r.a]=s.need[r.b]=1;
    ++s.cost;
}

// For ranking only, include the cost of all outstanding original obligations.
// Actual admission must root them, and placement never uses this forecast.
DVC void project(Graph* g,State& s) {
    s.cost=s.payment=s.missing=0;
    for(int i=0;i<g->n;++i) {
        s.need[i]=g->target[i];
        s.missing+=g->target[i]&&!s.live[i];
    }
    for(int i=g->n;i<g->n+s.extra;++i)s.need[i]=0;
    for(int i=g->n-1;i>=g->s;--i)
        if(!s.live[i]&&s.need[i])require_edge(s,g->original[i]);
    for(int k=s.count-1;k>=0;--k) {
        int t=s.order[k];
        if(s.need[t]) {
            require_edge(s,s.recipe[t]);
            s.payment+=s.bought[t];
        }
    }
}
DVC void copy_state(Graph* g,State& to,State& from) {
    to.extra=from.extra;to.count=from.count;
    to.cost=from.cost;to.payment=from.payment;to.missing=from.missing;
    for(int i=0;i<from.extra;++i)to.fresh[i]=from.fresh[i];
    for(int i=0;i<from.count;++i)to.order[i]=from.order[i];
    for(int i=0;i<g->n+from.extra;++i) {
        to.live[i]=from.live[i];to.need[i]=from.need[i];to.bought[i]=from.bought[i];
        if(from.live[i])to.recipe[i]=from.recipe[i];
    }
}
DVC int lookup(Graph* g,Output* out,State& s,U value) {
    int id=old(g,out,value);
    if(id>=0)return id;
    for(int j=0;j<s.extra;++j)if(s.fresh[j]==value)return g->n+j;
    return -1;
}
enum Result {DUP=1, UNROOTED=2, USELESS=3, USEFUL=4};
DVC int purchase(Graph* g,Output* out,State& s,Step z) {
    int i=lookup(g,out,s,z.a),j=lookup(g,out,s,z.b);
    if(i<0||j<0||!s.live[i]||!s.live[j])return UNROOTED;
    int t=lookup(g,out,s,z.v);
    if(t>=0&&s.live[t])return DUP;
    if(t<0) {
        if(s.extra>=EXTRA){fail(out,16);return UNROOTED;}
        t=g->n+s.extra;s.fresh[s.extra++]=z.v;
    }
    append(s,t,{i,j,z.op},true);
    return USEFUL;
}

KERNEL(begin_policy) {
    EACH;
    Site& site=g->site[ix/2];
    if(!site.n)return;
    State& a=w->owned[ix];
    for(int i=0;i<g->s;++i)a.live[i]=1;
    reach(g,site,a);
    project(g,a);
    out->arm[ix].targets_before=a.missing;
}
KERNEL(assess) {
    EACH;
    int seat=ix/L,lane=ix%L;
    Site& site=g->site[seat/2];
    if(!site.n)return;
    Batch& batch=g->epoch[seat/2][arg/2].batch[arg%2];
    if(lane>=batch.legs)return;
    int j=0;
    while(lane>=batch.item[j].size)lane-=batch.item[j++].size;
    Offer& a=batch.item[j];
    State& s=w->owned[seat];
    Trial& tr=w->attempt[seat][ix%L];
    State& b=tr.test;
    tr.legs=lane+1;
    tr.score=tr.reach=tr.retired=0;
    copy_state(g,b,s);
    // Greedy examines this single instruction only, never a suffix or prefix.
    for(int k=(seat&1)?0:lane;k<=lane;++k) {
        tr.result=purchase(g,out,b,a.leg[k]);
        if(tr.result!=USEFUL)return;
    }
    reach(g,site,b);
    for(int i=g->s;i<g->n;++i)tr.reach+=s.need[i]&&!s.live[i]&&b.live[i];
    if(!tr.reach) {tr.result=USELESS;return;}
    project(g,b);
    tr.retired=s.cost-b.cost;
    int recovered=s.missing-b.missing;
    if(recovered<0)fail(out,32);
    // Prefer cheaper pruned obligations, then covered targets, then useful reach.
    // At most one temporary write of debt; never return a forecast.
    if(b.cost<=p->len+1)
        tr.score=(B+1+tr.retired)*524288+recovered*1024+tr.reach;
}
DVC void credit(Arm& a,State& s,int origin,int outcome) {
    a.duplicate+=outcome==DUP;
    a.unrooted+=outcome==UNROOTED;
    a.no_demand+=outcome==USELESS;
    if(outcome==USEFUL) {
        ++a.progress;
        a.projected_gain+=s.cost<origin;
        a.reached+=!s.missing;
        a.paid+=!s.missing&&s.cost<origin;
        a.neutral+=!s.missing&&s.cost==origin;
        a.debt+=!s.missing&&s.cost>origin;
    }
}
KERNEL(choose) {
    EACH;
    Site& u=g->site[ix/2];
    if(!u.n)return;
    State& s=w->owned[ix];
    Arm& a=out->arm[ix];
    Batch& batch=g->epoch[ix/2][arg/2].batch[arg%2];
    int best=-1,top=0;
    for(int k=0;k<batch.legs;++k) {
        Trial& tr=w->attempt[ix][k];
        ++a.scored;
        a.charged+=tr.legs;
        a.actual+=(ix&1)?tr.legs:1;
        credit(a,tr.test,p->len,tr.result);
        if(tr.score>top) {best=k;top=tr.score;}
    }
    if(best>=0) {
        Trial& v=w->attempt[ix][best];
        int count=(ix&1)?v.legs:1;
        if(count>1) {
            ++a.bundles;
            a.joint_only+=w->attempt[ix][best-count+1].result==USELESS;
        }
        ++a.chosen;
        a.added+=count;
        copy_state(g,s,v.test);
    }
    if(!(arg&1))return;
    int lo=prefix(u,arg/2),hi=prefix(u,arg/2+1);
    for(int k=lo;k<hi;++k) {
        int t=u.removed[k];
        Edge r=g->original[t];
        ++a.scored;++a.actual;++a.charged;
        int result=s.live[t]?DUP:!s.need[t]?USELESS:
                   !s.live[r.a]||!s.live[r.b]?UNROOTED:USEFUL;
        if(result==USEFUL) {
            append(s,t,r,true);
            ++a.restored;
            reach(g,u,s);
            project(g,s);
        }
        credit(a,s,p->len,result);
    }
}

DVC int plan_order(Graph* g,State& s,Schedule& plan,int kind) {
    int count=0;
    for(int i=0;i<g->n+s.extra;++i) {
        plan.seen[i]=i<g->s;plan.uses[i]=0;
        plan.reg[i]=i<g->s?g->reg[i]:-1;
    }
    // Visit original order with dependency corrections, then two target orders.
    for(int k=g->s;k<g->n;++k) {
        int t=kind==2?g->n-1-(k-g->s):k;
        if(!s.need[t]||plan.seen[t]||(kind&& !g->target[t]))continue;
        int ptr=0;
        plan.stack[ptr++]=t;
        while(ptr>0) {
            int u=plan.stack[ptr-1];
            if(!s.live[u]||!s.need[u]||ptr>=B)return -1;
            Edge r=s.recipe[u];
            int a=kind==2?r.b:r.a,b=kind==2?r.a:r.b;
            if(!plan.seen[a]) {plan.stack[ptr++]=a;continue;}
            if(!plan.seen[b]) {plan.stack[ptr++]=b;continue;}
            plan.seen[u]=1;
            ++plan.uses[a];++plan.uses[b];
            plan.order[count++]=u;
            --ptr;
        }
    }
    return count;
}
DVC int place(Input* p,Graph* g,State& s,Schedule& plan,Arm& a,int n) {
    U slots=(1ULL<<p->regs)-1;
    for(int i=0;i<g->s;++i)if(plan.uses[i])slots&=~(1ULL<<plan.reg[i]);
    int peak=p->regs-__popcll(slots);
    for(int k=0;k<n;++k) {
        int t=plan.order[k];
        Edge r=s.recipe[t];
        int i=plan.reg[r.a],j=plan.reg[r.b];
        if(i<0||j<0)return -1;
        if(!--plan.uses[r.a])slots|=1ULL<<i;
        if(!--plan.uses[r.b])slots|=1ULL<<j;
        if(!slots)return 0;
        int d=__ffsll(slots)-1;
        slots&=~(1ULL<<d);
        int live=p->regs-__popcll(slots);
        peak=peak>live?peak:live;
        a.code[k]={r.op,i,j,d};
        plan.reg[t]=d;
        if(!plan.uses[t])slots|=1ULL<<d;
    }
    return peak;
}
KERNEL(schedule) {
    EACH;
    Site& site=g->site[ix/2];
    if(!site.n)return;
    State& s=w->owned[ix];
    Arm& a=out->arm[ix];
    Schedule& plan=w->plan[ix];
    project(g,s);
    a.targets_after=s.missing;
    a.missing=s.missing;
    a.purchases=s.payment;
    a.retained=s.cost-s.payment;
    a.cost=s.cost;
    if(s.missing||s.cost>=p->len)return;
    for(int k=0;k<3;++k) {
        ++a.placements;
        int n=plan_order(g,s,plan,k);
        if(n!=s.cost) {fail(out,64);return;}
        int peak=place(p,g,s,plan,a,n);
        if(peak<0) {fail(out,128);return;}
        if(peak||!n) {a.fit=1;a.peak=peak;return;}
    }
}

// Independent artificial graph: a cycle cannot self-start. Completing the
// two-step chain really costs two, even when the intermediate is not a target.
KERNEL(sentinels) {
    EACH;
    if(p->ns!=2||p->len!=2||g->n!=4||g->s!=2)return;
    State& b=w->owned[0];
    b.live[0]=b.live[1]=1;
    project(g,b);
    if(b.missing!=1)return;
    int flags=1;
    if(purchase(g,out,b,{52,3,49,1})!=UNROOTED)return;
    if(purchase(g,out,b,{49,3,52,0})!=UNROOTED)return;
    flags|=2;
    if(purchase(g,out,b,{7,7,49,3})!=USEFUL)return;
    project(g,b);
    if(!b.missing||purchase(g,out,b,{49,3,52,0})!=USEFUL)return;
    project(g,b);
    if(b.missing||b.cost!=p->len||b.payment!=2)return;
    flags|=4;
    if(purchase(g,out,b,{49,3,52,0})!=DUP)return;
    out->control=flags|8;
}
