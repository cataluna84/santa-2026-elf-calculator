F bool split(Input* p,Index* g,State& s,Trace& t,U x,W tag,U d,bool up,int joint,int& probes){
    if(d<=1||d>=x)return false;
    U q=x/d,delta=x%d;
    if(!delta)return put(p,g,s,t,x,tag,q,d,2,joint,probes);
    if(q==1&&!up)return put(p,g,s,t,x,tag,d,delta,0,joint,probes);
    if(up){
        if(q>=p->limit/d)return false;
        ++q;delta=d-delta;
    }
    U product=q*d;
    bool available=initial(p,product)>=0||slot(s,product,tag,joint)>=0;
    return put(p,g,s,t,x,tag,product,delta,up?1:0,joint,probes)
        && (available||put(p,g,s,t,product,tag,q,d,2,joint,probes));
}
F int nth(U mask,W h){
    if(!mask)return -1;
    int k=h%__popcll(mask);
    while(k--)mask&=mask-1;
    return __ffsll(mask)-1;
}
F bool focus(Input* p,State& s,W h,U& x,W& tag){
    int j=waitnode(s);
    if(s.todo&&(j<0||(__popcll(s.mask)<26&&(h&3)!=0))){
        int i=nth(s.todo,mix(h));
        x=p->goal[i];tag=1U<<i;
        return true;
    }
    if(j<0)return false;
    x=s.val[j];tag=s.tag[j];
    return true;
}
