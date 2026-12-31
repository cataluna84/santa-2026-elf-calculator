F Edge lookup(Index* g,U x,int& probes){
    ++probes;
    Edge e=g->e[hashv(x)&(H-1)];
    return e.v==x?e:Edge{};
}
F int price(U x,Edge e){
    if(e.v)return 64*e.cost;
    int bits=64-__clzll(x);
    return 64+bits*18;
}
F W target(Input* p,U x,W set){
    for(W m=set;m;m&=m-1){
        int j=__ffs(m)-1;
        if(p->goal[j]==x)return 1U<<j;
    }
    return 0;
}
F int slot(State& s,U x,W tag,int joint){
    for(U m=s.mask;m;m&=m-1){
        int j=__ffsll(m)-1;
        if(s.val[j]==x&&(joint||s.tag[j]==tag))return j;
    }
    return -1;
}
F int reserve(int regs,U mask){return __ffsll(((1ULL<<regs)-1)&~mask)-1;}
F int need(Input* p,Index* g,State& s,U x,W tag,int joint,int& probes){
    if(initial(p,x)>=0)tag=0;
    int j=slot(s,x,tag,joint);
    if(j>=0){
        if(tag&~s.tag[j]){++s.shared;s.credit+=s.price[j];}
        s.tag[j]|=tag;
        return j;
    }
    j=reserve(p->regs,s.mask);
    if(j<0)return -1;
    s.val[j]=x;s.tag[j]=tag;s.mask|=1ULL<<j;
    s.price[j]=tag?price(x,lookup(g,x,probes)):0;
    if(tag){
        W bit=target(p,x,s.todo);
        if(bit)s.todo^=bit;
        else s.debt+=s.price[j];
    }
    return j;
}
// Record a reverse write. A disappearing output can lend its slot to a dying input.
F bool put(Input* p,Index* g,State& s,Trace& t,U x,W tag,U a,U b,int op,int joint,int& probes){
    if(t.num>=4||s.n>=T||x==a||x==b||calc(a,b,op,p->limit)!=x)return false;
    int d=slot(s,x,tag,joint);
    if(d>=0) {
        s.mask^=1ULL<<d;
        s.debt-=s.price[d];tag=s.tag[d];
    }else{
        W bit=target(p,x,s.todo);
        if(!bit)return false;
        d=reserve(p->regs,s.mask);
        if(d<0)return false;
        s.todo^=bit;
        s.debt-=price(x,lookup(g,x,probes));
    }
    s.unmet&=~target(p,x,s.unmet);
    int peak=1+__popcll(s.mask);
    if(peak>s.peak)s.peak=peak;
    int i=need(p,g,s,a,tag,joint,probes);
    int j=need(p,g,s,b,tag,joint,probes);
    if(i<0||j<0)return false;
    peak=__popcll(s.mask);
    if(peak>s.peak)s.peak=peak;
    t.code[t.num++]=pack(op,i,j,d);
    ++s.n;
    return true;
}
F int waitnode(State& s){
    int best=-1;
    bool squeeze=__popcll(s.mask)>34;
    for(U m=s.mask;m;m&=m-1){
        int j=__ffsll(m)-1;
        if(s.tag[j]&&(best<0||(squeeze?s.val[j]<s.val[best]:s.val[j]>s.val[best])))best=j;
    }
    return best;
}
F int cost(State& s){
    int high=__popcll(s.mask)-30;
    return (s.debt?1<<20:0)+s.n*64+s.debt+(high>0?high*high:0);
}
