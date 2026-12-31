using U = unsigned;
using Q = unsigned long long;
struct Input {
    Q lim, starts[48], targets[64];
    int ns, nt, regs, n;
    U code[384];
};
struct Node { int op, a, b; };
struct Choice { U m[18]; int solo, valid; };
using Half = Choice;
struct Order {
    int pos[552], at[552], last[600], loc[600];
    Q live;
};
struct State {
    Q val[384], use[384], users[64], group[384], chosen[2];
    U old[384][12], keep[12], blocked[12], score[384], dup[384], bin[42];
    int def[48], wit[64], pick[6], k, bank[256];
    Node node[552];
    int lvl[552], cid[552], after[552];
    Choice opt[48];
    Half half[1024];
    Order order[4];
};
static_assert(sizeof(State)==168920 && sizeof(Input)==2456);
#define D __device__
#define ENTRY(name) extern "C" __global__ void name(const Input *in, State *s, U *cat, U *out, U seed, int b, int phase, int lo, int hi)
#define LANE int i=lo+blockIdx.x*blockDim.x+threadIdx.x; if(i>=hi) return
#define FAIL(v) {atomicOr(out,(U)(v));return;}
D inline int pick_slot(int code,int r){return (code>>(15-3*r))&7;}
D inline Q bit(int i){return 1ull<<i;}
D inline U flag(int i){return 1u<<(i&31);}
D inline Q value(const Input *in, State *s, int x){
    return x<0 ? in->starts[-1-x] : s->val[x];
}
D inline Q calc(int op,Q x,Q y,Q limit){
    if(!x || !y || x>limit || y>limit) return 0;
    if(op==0) return x<=limit-y?x+y:0;
    if(op==1) return x<=limit/y?x*y:0;
    if(op==2) return x>y?x-y:0;
    return op==3 && x%y==0 ? x/y:0;
}
D inline Node form(int op,int a,int c){
    if(op<2 && a>c) return {op,c,a};
    return {op,a,c};
}
