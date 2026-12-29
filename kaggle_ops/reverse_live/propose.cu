K(expand){
    EACH;
    int parent=i/32,k=i%32;
    State& old=w->beam[round&1][parent];
    Choice& v=w->c[i];
    v.rank=-1;
    if(old.n<0)return;
    W h=mix(seed+round*2048+i);
    U x=0;
    W tag=0;
    if(!focus(p,old,h,x,tag)){
        if(!k){
            v.s=old;
            v.rank=cost(old);
            v.t={};
            v.t.parent=parent;
        }
        return;
    }
    int probes=0;
    v.s=old;
    State& s=v.s;
    Trace& t=v.t;
    t={};t.parent=parent;
    Edge e=lookup(g,x,probes);
    // One island forbids growth via ratio and index moves.
    if((parent<8||x<=2)&&e.cost>1&&(e.a>=x||e.b>=x))e={};
    bool valid=false;
    inc(out,Slots);
    if((e.v&&k<6)||x<=2){
        if(e.v)valid=put(p,g,s,t,x,tag,e.a,e.b,e.op,joint,probes);
        else if(x==1)valid=put(p,g,s,t,x,tag,p->start[0],p->start[0],3,joint,probes);
        else valid=put(p,g,s,t,x,tag,1,1,0,joint,probes);
        if(valid)inc(out,Direct);
    }else{
        U pivot=2;
        if(k&&k<12){
            int j=nth(s.mask,mix(h));
            if(j>=0)pivot=s.val[j];
            if(pivot>1&&pivot<x)inc(out,Pivot);
        }else if(k<16&&k){
            int j=nth(s.todo,mix(h));
            if(j>=0)pivot=p->goal[j];
            if(pivot>1&&pivot<x)inc(out,OtherTarget);
        }else if(k<20&&k)pivot=p->start[mix(h)%p->ns];
        else if(k<26&&k)pivot=(1ULL<<(2+mix(h)%11))+(mix(h+1)%3)-1;
        else if(k) {
            int b=64-__clzll(x);
            U root=1ULL<<(b/2);
            pivot=1+(root+(mix(h)%root));
        }
        if(parent>=8&&pivot>x&&pivot%x==0&&pivot/x!=x){
            valid=put(p,g,s,t,x,tag,pivot,pivot/x,3,joint,probes);
        }else{
            if(pivot<=1||pivot>=x)pivot=2+h%(x-2);
            U gap=x-pivot;
            Edge diff=lookup(g,gap,probes);
            if(k&&((k%4==0)||diff.v||initial(p,gap)>=0||slot(s,gap,tag,joint)>=0)){
                valid=put(p,g,s,t,x,tag,pivot,gap,0,joint,probes);
            }else{
                valid=split(p,g,s,t,x,tag,pivot,k&&(h&8),joint,probes);
                if(valid)inc(out,QR);
            }
        }
    }
    inc(out,Lookups,probes);
    if(probes>16||t.num>4)err(out,2);
    if(!valid){
        inc(out,Reject);
        if(s.n>=T)inc(out,TooLong);
        if(__popcll(s.mask)>=p->regs)inc(out,Pressure);
        return;
    }
    if(s.shared>old.shared)inc(out,Activated,s.shared-old.shared);
    int depth=64-__clzll(x);
    v.rank=cost(s)+(depth>12&&k>=20?int(h%12):0);
}
