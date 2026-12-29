using U = unsigned long long;
using W = unsigned;
constexpr int R=48,N=64,H=32768,T=384;
struct Input { U limit,start[R],goal[32]; int regs,ns,nt; };
struct Edge { U a,b,v; int op,cost; };
struct Index { W ticket[H]; Edge e[H]; U count,sig; };
struct State {
    U val[R],mask;
    W tag[R],todo,unmet;
    int price[R],debt,n,peak,shared,credit;
};
struct Trace { W code[4]; int num,parent; };
struct Choice { State s; Trace t; int rank; };
struct Tape {
    State s;
    W back[T],id[1024];
    int node[R+T][3],uses[R+T],slot[R+T],wire[R],end;
    U val[R+T];
};
struct Work {
    State beam[2][N];
    Choice c[32*N];
    Trace hist[320][N];
    Tape tape[8];
};
struct Answer { int len,cross,peak,status; W code[T]; };
enum Counter {
    Slots,Reject,Pressure,TooLong,QR,Direct,Pivot,OtherTarget,
    Activated,Lookups,Duplicate,Retired,Chosen,Finished,Settlement,Remade,
    FinalProbes,MergeLimit,MergePressure,Stuck,Depth,OverCut,Used,Changed
};
struct Result {
    U counters[24],decisions;
    int error,control;
    Answer a[16];
};
static_assert(sizeof(Input)==664 && sizeof(Result)==25040,"wire");
static_assert(sizeof(State)==808 && sizeof(Choice)==840 && sizeof(Trace)==24,"tape");
static_assert(sizeof(Index)<(2<<20) && sizeof(Work)<(8<<20),"space");
#define F __device__ inline
#define K(name) extern "C" __global__ void name(Input* p,Index* g,Work* w,Result* out,W seed,int joint,int round,int base,int end)
#define EACH int i=base+blockIdx.x*blockDim.x+threadIdx.x;if(i>=end)return
F W mix(W x){x^=x>>16;x*=0x7feb352dU;x^=x>>15;x*=0x846ca68bU;return x^(x>>16);}
F W hashv(U x){return mix(W(x)^mix(W(x>>32)));}
F void inc(Result* o,int ix,U n=1){atomicAdd(o->counters+ix,n);}
F void err(Result* o,int bit){atomicOr(&o->error,bit);}
