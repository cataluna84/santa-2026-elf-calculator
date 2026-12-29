using U = unsigned long long;
constexpr int N=248, M=6*N*N, H=1<<19;
#define D __device__ __forceinline__
#define ENTRY(name) extern "C" __global__ void name(Input* p, Pool* g, Out* o, Proof* proof, int base, int end, int arg)
#define INDEX int r=base+blockIdx.x*blockDim.x+threadIdx.x; if(r>=end)return

struct Input {
    U lim,v[N];
    int n,s,a[N],b[N],op[N],target[N];
};
struct Pool {
    U key[H], best[4*N];
    int old[H], head[H], next[M];
    int kids[N], readers[N][N], eligible[2*N], requested[4*N], affordable[4*N], restorable[4*N];
};
struct Out {
    U cnt[38];
    int nerr,math;
};
struct Proof {
    U z;
    int h,removed,first,later,kind,degree,size,orientation;
    int steps[N][4];
};
static_assert(sizeof(Pool)<(16ULL<<20),"pool");
static_assert(sizeof(Out)==312 && sizeof(Proof)==4008,"ABI");
D U apply(U a,U b,int op,U lim){
    if(!a||!b||a>lim||b>lim)return 0;
    switch(op){
        case 0:return a<=lim-b?a+b:0;
        case 1:return a>b?a-b:0;
        case 2:return b>a?b-a:0;
        case 3:return a<=lim/b?a*b:0;
        case 4:return a%b==0?a/b:0;
        default:return b%a==0?b/a:0;
    }
}
// Solve apply(q,b,op)=t with no floating point or overflowing intermediate.
D U invert(U t,U b,int op,U lim){
    int inv=op==0?1:op==1?0:op==3?4:op==4?3:op;
    return apply(t,b,inv,lim);
}
D int slot(Pool* g,U x,bool add=false){
    int j=unsigned(((x^(x>>29))*11400714819323198485ULL)>>45);
    for(;;j=(j+1)&(H-1)){
        U found=add?atomicCAS(g->key+j,0ULL,x):g->key[j];
        if(found==x||!found)return (found||add)?j:-1;
    }
}
D void inc(Out* o,int k){atomicAdd(o->cnt+k,1ULL);}
D bool reads(Input* p,int r,int h){return p->a[r]==h||p->b[r]==h;}
D int parent(Input* p,int site){return (site&1)?p->b[site/2]:p->a[site/2];}
D int left(int r,int n){return r/6/n;}
D int right(int r,int n){return r/6%n;}

ENTRY(init){
    INDEX;
    g->old[slot(g,p->v[r],true)]=r+1;
    if(!r){
        U lim=(1ULL<<60)-1;
        o->math=!apply(lim,2,3,lim)&&!apply(lim,1,0,lim)&&!apply(13,3,4,lim)&&
            !apply(5,5,1,lim)&&apply(7,7,4,lim)==1&&!invert(lim,2,4,lim)&&
            !invert(7,3,3,lim)&&!__ffsll(0)&&__ffsll(1ULL<<47)==48;
        for(int k=0;k<6;k++){
            U a=k==2||k==5?3:12,b=15-a;
            if(!apply(a,b,k,lim)||invert(apply(a,b,k,lim),b,k,lim)!=a)o->math=0;
        }
    }
    if(r<p->s)return;
    int degree=0;
    for(int i=r+1;i<p->n;i++)if(reads(p,i,r)){
        g->readers[r][degree++]=i;
        if(p->a[i]==p->b[i])inc(o,1);
    }
    g->kids[r]=degree;
    if(!p->target[r]&&!degree)atomicAdd(&o->nerr,1);
    if(!p->target[r]&&degree>=2)inc(o,0);
}
ENTRY(sites){
    INDEX;
    int h=r/2;
    if(h<p->s||p->target[h]||g->kids[h]<2)return;
    if((r&1)&&p->a[h]==p->b[h]){inc(o,2);return;}
    int v=parent(p,r);
    if(v<p->s){inc(o,3);return;}
    if(p->target[v]){inc(o,4);return;}
    if(g->kids[v]!=1){inc(o,5);return;}
    g->eligible[r]=1;
    inc(o,6);
    atomicAdd(&o->cnt[7],U(g->kids[h]));
}
ENTRY(generators){
    INDEX;
    int n=p->n,a=left(r,n),b=right(r,n);
    if(a<b)return;
    U z=apply(p->v[a],p->v[b],r%6,p->lim);
    if(!z)return;
    int s=slot(g,z,true);
    g->next[r]=atomicExch(g->head+s,r+1);
    inc(o,8);
}
D int generation(Input* p,Pool* g,int h,int del,int s){
    int result=M;
    if(s<0)return result;
    for(int at=g->head[s];at;at=g->next[at-1]){
        int id=at-1,a=left(id,p->n),b=right(id,p->n);
        if(a<h&&a!=del&&b!=del&&id<result)result=id;
    }
    return result;
}
// The two reads are completed before any write. A repeated operand can use the new slot twice.
D int compensate(Input* p,Pool* g,int h,int del,U z,int reader){
    int best=6*N;
    for(int op=0;op<6;op++){
        U c=invert(p->v[reader],z,op,p->lim);
        if(!c)continue;
        int pos=slot(g,c);
        int companion=c==z?h:(pos<0?-1:g->old[pos]-1);
        if(companion<0||companion>=reader||companion==del||(companion==h&&c!=z))continue;
        int recipe=6*companion+op;
        if(recipe<best)best=recipe;
    }
    return best;
}
D void join_edge(Input* p,Pool* g,Out* o,int site,int i,int j){
    int h=site/2,del=parent(p,site);
    if(reads(p,j,i)){inc(o,9);return;}
    inc(o,10);
    for(int op=0;op<6;op++){
        U z=invert(p->v[j],p->v[i],op,p->lim);
        if(!z)continue;
        inc(o,11);
        int s=slot(g,z),kind=z==p->v[h]?0:1;
        if(kind&&s>=0&&g->old[s]){inc(o,12);continue;}
        if(apply(z,p->v[i],op,p->lim)!=p->v[j]){atomicAdd(&o->nerr,1);continue;}
        int k=2*site+kind;
        inc(o,13+kind);
        atomicExch(g->requested+k,1);
        int gen=generation(p,g,h,del,s);
        if(gen<M){
            inc(o,15+kind);
            atomicExch(g->affordable+k,1);
        }
        bool exact=true;
        for(int u=0;u<g->kids[h];u++){
            int x=g->readers[h][u];
            if(x!=j&&compensate(p,g,h,del,z,x)==6*N){exact=false;break;}
        }
        if(!exact)continue;
        inc(o,17+kind);
        atomicExch(g->restorable+k,1);
        if(gen==M)continue;
        inc(o,19+kind);
        U key=(U((i*p->n+j)*6+op)<<32)|U(gen);
        atomicMax(g->best+k,~key);
    }
}
ENTRY(handoffs){
    INDEX;
    int i=r/p->n,j=r%p->n;
    if(i<p->s||j<=i)return;
    for(int a=0;a<2;a++){
        int h=a?p->b[i]:p->a[i];
        if((a&&h==p->a[i])||!reads(p,j,h))continue;
        for(int slot_id=2*h;slot_id<2*h+2;slot_id++)
            if(g->eligible[slot_id])join_edge(p,g,o,slot_id,i,j);
    }
}
struct Job {int a,b,op,d;};
ENTRY(place){
    INDEX;
    int kind=r&1,site=r/2,h=site/2;
    if(!g->eligible[site])return;
    if(g->requested[r])inc(o,21+kind);
    if(g->affordable[r])inc(o,23+kind);
    if(g->restorable[r])inc(o,25+kind);
    if(!g->best[r])return;
    inc(o,27+kind);
    U chosen=~g->best[r];
    int del=parent(p,site),edge=int(chosen>>32),gen=int(unsigned(chosen)),n=p->n;
    int i=left(edge,n),j=right(edge,n),op=edge%6;
    U z=invert(p->v[j],p->v[i],op,p->lim);
    Job jobs[N];
    int count=0;
    for(int v=p->s;v<n;v++){
        if(v==del)continue;
        Job t={p->a[v],p->b[v],p->op[v],v};
        if(v==h)t={left(gen,n),right(gen,n),gen%6,v};
        else if(v==j)t={h,i,op,v};
        else if(reads(p,v,h)){
            int use=compensate(p,g,h,del,z,v);
            if(use>=6*N){atomicAdd(&o->nerr,1);return;}
            t={use/6,h,use%6,v};
        }
        if(t.a==del||t.b==del||t.a>=v||t.b>=v){atomicAdd(&o->nerr,1);return;}
        U a=t.a==h?z:p->v[t.a],b=t.b==h?z:p->v[t.b];
        if(apply(a,b,t.op,p->lim)!=(v==h?z:p->v[v])){atomicAdd(&o->nerr,1);return;}
        jobs[count++]=t;
    }
    if(count!=n-p->s-1||i>=j||reads(p,j,i)){atomicAdd(&o->nerr,1);return;}
    int reg[N],last[N];
    for(int t=0;t<n;t++){reg[t]=-1;last[t]=-1;}
    for(int t=0;t<count;t++)last[jobs[t].a]=last[jobs[t].b]=t;
    U free=(1ULL<<48)-1;
    for(int t=0;t<p->s;t++)if(last[t]>=0){free^=1ULL<<t;reg[t]=t;}
    Proof* cert=proof+r;
    for(int t=0;t<count;t++){
        Job a=jobs[t];
        int u=reg[a.a],v=reg[a.b];
        if(u<0||v<0||last[a.a]<t||last[a.b]<t){atomicAdd(&o->nerr,1);return;}
        if(last[a.a]==t)free|=1ULL<<u;
        if(last[a.b]==t)free|=1ULL<<v;
        if(!free)return;
        int dst=__ffsll(free)-1;
        reg[a.d]=dst;
        cert->steps[t][0]=a.op;cert->steps[t][1]=u;cert->steps[t][2]=v;cert->steps[t][3]=dst;
        if(last[a.d]>=0)free^=1ULL<<dst;
    }
    cert->z=z;cert->h=h;cert->removed=del;cert->first=i;cert->later=j;cert->kind=kind;
    cert->degree=g->kids[h];cert->size=count;cert->orientation=op;
    inc(o,29+kind);
}
