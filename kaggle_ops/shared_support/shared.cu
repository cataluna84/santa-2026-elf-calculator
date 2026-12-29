using U = unsigned long long;
using I = unsigned;
constexpr int N=248, M=6*N*N, H=1<<20, K=128;
#define D __device__ __forceinline__
#define ENTRY(name) extern "C" __global__ void name(Input* p, Pool* g, Out* o, Proof* proof, int base, int end, int param)
#define INDEX int r=base+blockIdx.x*blockDim.x+threadIdx.x; if(r>=end)return
struct Input {
    U lim,v[N];
    int n,s,a[N],b[N],op[N],target[N];
};
struct Mask {
    U z[4];
    D void set(int i){z[i>>6]|=1ULL<<(i&63);}
    D bool has(int i) const {return z[i>>6]>>(i&63)&1;}
    D void subtract(const Mask& m){for(int j=0;j<4;j++)z[j]&=~m.z[j];}
    D int count() const {int c=0; for(int j=0;j<4;j++)c+=__popcll(z[j]); return c;}
};
struct Pool {
    U key[H],seed[M],inv[M],chosen[N*N],win[K*2];
    int old[H],sh[H],ih[H],last[H],snext[M],inext[M],list[M],ra[K],rb[K];
    Mask path[N],drop[N*N];
};
struct Out {
    U cnt[32];
    int nseeds,nreq,nerr,math;
};
struct Proof {
    U x,w,y;
    int a,b,removed,size,kind,xa,xb,xo,wa,wb,wo,yo,ad,ao,bd,bo;
    int steps[N+3][4];
};
static_assert(sizeof(Pool)<(64ULL<<20),"pool");
static_assert(sizeof(Out)==272 && sizeof(Proof)==4104,"ABI");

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
    int j=I(((x^(x>>29))*11400714819323198485ULL)>>44);
    for(;;j=(j+1)&(H-1)){
        U found=add?atomicCAS(g->key+j,0ULL,x):g->key[j];
        if(found==x||!found)return (found||add)?j:-1;
    }
}
D void inc(Out* o,int k){atomicAdd(o->cnt+k,1ULL);}
D int left(int i,int n){return i/6/n;}
D int right(int i,int n){return i/6%n;}
D Mask removed(Input* p,int a,int b){
    Mask keep={},del={};
    for(int i=p->n-1;i>=p->s;i--){
        if(i==a||i==b)continue;
        if(keep.has(i)||p->target[i]){
            keep.set(p->a[i]); keep.set(p->b[i]);
        }else del.set(i);
    }
    return del;
}

ENTRY(init){
    INDEX;
    int j=slot(g,p->v[r],true);
    g->old[j]=1;
    Mask m={};m.set(r);
    for(int i=r;i>=p->s;i--)if(m.has(i)){m.set(p->a[i]);m.set(p->b[i]);}
    g->path[r]=m;
    if(r>=p->s)g->drop[r*p->n+r]=removed(p,r,r);
    if(r==0){
        U max=(1ULL<<60)-1;
        o->math=apply(max,2,3,max)==0 && !apply(max,1,0,max) &&
            !apply(7,3,4,max) && !apply(7,7,1,max) && apply(7,7,4,max)==1 &&
            !invert(max,2,4,max) && !invert(7,3,3,max);
        for(int k=0;k<6;k++){
            U v=apply(k==2||k==5?3:12,k==2||k==5?12:3,k,max);
            if(!v||invert(v,k==2||k==5?12:3,k,max)!=(k==2||k==5?3:12))o->math=0;
        }
        if(removed(p,-1,-1).count())atomicAdd(&o->nerr,1);
    }
}
ENTRY(branches){
    INDEX;
    int n=p->n,i=r/n,j=r%n;
    if(i<p->s||i>=j)return;
    inc(o,0);
    if(g->path[j].has(i)){inc(o,1);return;}
    if(!g->drop[i*n+i].count()||!g->drop[j*n+j].count())return;
    inc(o,2);
    Mask d=removed(p,i,j);
    if(d.count()<4)return;
    g->drop[r]=d;inc(o,3);
}
ENTRY(indexed){
    INDEX;
    int n=p->n,i=left(r,n),j=right(r,n),op=r%6;
    if(i>=j){
        U x=apply(p->v[i],p->v[j],op,p->lim);
        if(x){
            int h=slot(g,x,true);
            if(!g->old[h]){
                g->seed[r]=x;
                g->snext[r]=atomicExch(g->sh+h,r+1);
                g->list[atomicAdd(&o->nseeds,1)]=r;
            }
        }
    }
    if(i>=p->s && j<i){
        U y=invert(p->v[i],p->v[j],op,p->lim);
        if(y){
            int h=slot(g,y,true);
            if(!g->old[h]){
                if(apply(y,p->v[j],op,p->lim)!=p->v[i])atomicAdd(&o->nerr,1);
                g->inv[r]=y;
                g->inext[r]=atomicExch(g->ih+h,r+1);
                atomicMax(g->last+h,i);
                inc(o,4);
            }
        }
    }
}
D Mask charged(Pool* g,int n,int r,int q){
    Mask d=g->drop[left(r,n)*n+left(q,n)];
    d.subtract(g->path[right(r,n)]);d.subtract(g->path[right(q,n)]);
    return d;
}
ENTRY(requests){
    INDEX;
    U y=g->inv[r];
    if(!y)return;
    int n=p->n,a=left(r,n);
    for(int at=g->ih[slot(g,y)];at;at=g->inext[at-1]){
        int q=at-1,b=left(q,n);
        if(b<=a)continue;
        inc(o,5);
        int k=a*n+b;
        if(g->drop[k].count()<4)continue;
        inc(o,6);
        if(charged(g,n,r,q).count()<4)continue;
        inc(o,7);
        atomicMax(g->chosen+k,~((U(r)<<32)|U(q)));
    }
}
ENTRY(select_pairs){
    INDEX;
    for(int k=0;k<p->n*p->n;k++){
        if(!g->chosen[k])continue;
        int j=o->nreq++;
        if(j<K){
            U key=~g->chosen[k];
            g->ra[j]=int(key>>32);g->rb[j]=int(I(key));
        }
    }
}
D Mask pay(Pool* g,int n,int a,int b,int x,int w){
    Mask d=charged(g,n,a,b);
    d.subtract(g->path[left(x,n)]);d.subtract(g->path[right(x,n)]);
    d.subtract(g->path[left(w,n)]);d.subtract(g->path[right(w,n)]);
    return d;
}
ENTRY(join){
    INDEX;
    int n=p->n,ra=g->ra[param],rb=g->rb[param],a=left(ra,n);
    int sx=g->list[r],ix=left(sx,n);
    if(ix>=a)return;
    U x=g->seed[sx],y=g->inv[ra];
    if(x==y)return;
    bool ux=g->last[slot(g,x)]>ix;
    for(int op=0;op<6;op++){
        U w=invert(y,x,op,p->lim);
        if(w<=x||w==y)continue;
        int hw=slot(g,w);
        if(hw<0)continue;
        for(int at=g->sh[hw];at;at=g->snext[at-1]){
            int sw=at-1,iw=left(sw,n);
            if(iw>=a)continue;
            if(apply(w,x,op,p->lim)!=y){atomicAdd(&o->nerr,1);continue;}
            int group=(ux&&g->last[hw]>iw)?0:1;
            inc(o,8+group);
            if(pay(g,n,ra,rb,sx,sw).count()<4)continue;
            inc(o,10+group);
            atomicMax(&g->win[2*param+group],~((U(sx)<<32)|(U(sw)<<3)|op));
        }
    }
}
struct Recipe {int l,r,o,d;};
ENTRY(place){
    INDEX;
    if(!g->win[r])return;
    inc(o,12+(r&1));
    int q=r/2,n=p->n,s=p->s,ra=g->ra[q],rb=g->rb[q];
    U picked=~g->win[r];
    int sx=picked>>32,sw=I(picked)>>3,yo=picked&7;
    int a=left(ra,n),b=left(rb,n);
    Mask del=pay(g,n,ra,rb,sx,sw);
    Recipe jobs[N+3];
    int m=0;
    for(int i=s;i<n;i++){
        if(del.has(i))continue;
        if(i==a){
            jobs[m++]={left(sx,n),right(sx,n),sx%6,n};
            jobs[m++]={left(sw,n),right(sw,n),sw%6,n+1};
            jobs[m++]={n+1,n,yo,n+2};
            jobs[m++]={n+2,right(ra,n),ra%6,i};
        }else if(i==b)jobs[m++]={n+2,right(rb,n),rb%6,i};
        else jobs[m++]={p->a[i],p->b[i],p->op[i],i};
    }
    if(m!=n-s-del.count()+3||m>=n-s){atomicAdd(&o->nerr,1);return;}
    int reg[N+3],last[N+3];
    for(int j=0;j<n+3;j++){reg[j]=-1;last[j]=-1;}
    for(int j=0;j<m;j++)last[jobs[j].l]=last[jobs[j].r]=j;
    U free=(1ULL<<48)-1;
    for(int j=0;j<s;j++)if(last[j]>=0){free^=1ULL<<j;reg[j]=j;}
    Proof* h=proof+r;
    for(int j=0;j<m;j++){
        Recipe t=jobs[j];
        int l=reg[t.l],z=reg[t.r];
        if(l<0||z<0||last[t.l]<j||last[t.r]<j){atomicAdd(&o->nerr,1);return;}
        if(last[t.l]==j)free|=1ULL<<l;
        if(last[t.r]==j)free|=1ULL<<z;
        if(!free)return;
        int d=__ffsll(free)-1;
        reg[t.d]=d;
        h->steps[j][0]=t.o;h->steps[j][1]=l;h->steps[j][2]=z;h->steps[j][3]=d;
        if(last[t.d]>=0)free^=1ULL<<d;
    }
    h->x=g->seed[sx];h->w=g->seed[sw];h->y=g->inv[ra];
    h->a=a;h->b=b;h->removed=del.count();h->size=m;h->kind=r&1;
    h->xa=left(sx,n);h->xb=right(sx,n);h->xo=sx%6;
    h->wa=left(sw,n);h->wb=right(sw,n);h->wo=sw%6;
    h->yo=yo;h->ad=right(ra,n);h->ao=ra%6;h->bd=right(rb,n);h->bo=rb%6;
    inc(o,14+(r&1));
}
