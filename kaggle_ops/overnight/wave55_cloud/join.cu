#include "join.hpp"
#include <cuda_runtime.h>
#include <stdexcept>
#include <string>
#include <algorithm>

static void check(cudaError_t e){
    if(e!=cudaSuccess) throw std::runtime_error(cudaGetErrorString(e));
}

constexpr unsigned bins=4096;
static U *keys=nullptr,*values_d=nullptr,*answer=nullptr;
static unsigned *indices=nullptr,*counts=nullptr;
static unsigned slots=0;
void device_init(int gpu){
    check(cudaSetDevice(gpu));
    check(cudaMalloc(&answer,bins*sizeof(U)));
    check(cudaMalloc(&counts,2*sizeof(unsigned)));
    check(cudaMalloc(&values_d,(1u<<20)*sizeof(U)));
}

__device__ inline U mix(U v){
    v^=v>>30;
    v*=0xbf58476d1ce4e5b9ULL;
    v^=v>>27;
    v*=0x94d049bb133111ebULL;
    return v^(v>>31);
}
__device__ inline U multiply(U a,U b){
    return __umul64hi(a,b)==0 ? a*b : 0;
}
__device__ inline U quotient(U a,U b){
    return a>=b && a%b==0 ? a/b : 0;
}
struct Index {
    U *key;
    unsigned *index,*count;
    U *hits;
    unsigned mask;
    U target,limit;
    __device__ void insert(U value,unsigned id) const {
        if(!value||value>limit) return;
        unsigned slot=mix(value)&mask;
        for(unsigned i=0;i<160;i++,slot=(slot+1)&mask){
            U old=atomicCAS(key+slot,0ULL,value);
            if(!old||old==value){
                atomicMin(index+slot,id);
                return;
            }
        }
        atomicAdd(count,1u);
    }
    __device__ void match(U y,unsigned x,unsigned op,bool swap=false) const {
        if(!y||y>limit) return;
        unsigned slot=mix(y)&mask;
        for(unsigned i=0;i<160;i++,slot=(slot+1)&mask){
            U v=key[slot];
            if(!v) return;
            if(v==y){
                unsigned j=index[slot];
                U code=((U)(swap?j:x)<<33)|((U)(swap?x:j)<<2)|op;
                atomicAdd(count+1,1u);
                atomicMin(hits+(mix(code)&(bins-1)),code);
                return;
            }
        }
    }
    __device__ void probe(U x,unsigned id) const {
        if(!x||x>limit) return;
        U t=target;
        if(t>x) match(t-x,id,0);
        if(x>t) match(x-t,id,1);
        if(t<=limit-x) match(x+t,id,1,true);
        match(quotient(t,x),id,2);
        match(quotient(x,t),id,3);
        match(multiply(t,x),id,3,true);
    }
};

// Low IDs are kept operands then one-write values. Higher IDs encode an
// additional write with a kept operand; atomicMin prefers the shallow recipe.
template<bool build>
__global__ void fill_or_probe(Index h,const U *v,unsigned n,unsigned k,unsigned end){
    unsigned pos=blockIdx.x*blockDim.x+threadIdx.x;
    if(pos>=end) return;
    if(pos<n){
        if(build) h.insert(v[pos],pos); else h.probe(v[pos],pos);
        return;
    }
    unsigned j=pos-n;
    U a=v[k+j/k],b=v[j%k];
    U cand[]={a<=h.limit-b?a+b:0,a>b?a-b:0,b>a?b-a:0,multiply(a,b),quotient(a,b),quotient(b,a)};
    for(unsigned i=0;i<6;i++){
        unsigned id=n+j*6+i;
        if(build) h.insert(cand[i],id); else h.probe(cand[i],id);
    }
}

Query search(const std::vector<U>& values,unsigned k,U t,U limit,int budget){
    unsigned n=values.size();
    if(n>=(1u<<20)||!k||n<k||k>512) throw std::runtime_error("input bounds");
    unsigned build_n=budget>=3?n+(n-k)*k:n;
    unsigned probe_n=budget>=5?build_n:budget>=4?n:k;
    if(budget==3) probe_n=n;
    U max_count=n+6ULL*(build_n-n);
    if(max_count>(1u<<28)) throw std::runtime_error("pool too large");
    unsigned cap=1024;
    while(cap<max_count*2) cap*=2;
    if(cap>slots){
        if(slots){
            check(cudaFree(keys));
            check(cudaFree(indices));
        }
        check(cudaMalloc(&keys,cap*sizeof(U)));
        check(cudaMalloc(&indices,cap*sizeof(unsigned)));
        slots=cap;
    }
    check(cudaMemcpy(values_d,values.data(),n*sizeof(U),cudaMemcpyHostToDevice));
    check(cudaMemset(keys,0,cap*sizeof(U)));
    check(cudaMemset(indices,255,cap*sizeof(unsigned)));
    check(cudaMemset(answer,255,bins*sizeof(U)));
    check(cudaMemset(counts,0,2*sizeof(unsigned)));
    Index h{keys,indices,counts,answer,cap-1,t,limit};
    fill_or_probe<true><<<(build_n+255)/256,256>>>(h,values_d,n,k,build_n);
    check(cudaGetLastError());
    fill_or_probe<false><<<(probe_n+255)/256,256>>>(h,values_d,n,k,probe_n);
    check(cudaGetLastError());
    U data[bins];
    unsigned c[2];
    check(cudaMemcpy(c,counts,sizeof(c),cudaMemcpyDeviceToHost));
    check(cudaMemcpy(data,answer,sizeof(data),cudaMemcpyDeviceToHost));
    if(c[0]) throw std::runtime_error("hash probe overflow");
    Query out;
    out.attempted=c[1];
    for(U v:data) if(v!=~0ULL) out.hits.push_back(Hit{unsigned(v>>33),unsigned((v>>2)&0x7fffffff),unsigned(v&3)});
    out.collision=c[1]-out.hits.size();
    return out;
}
