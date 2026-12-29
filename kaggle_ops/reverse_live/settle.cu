K(extract){
    EACH;
    int best=-1,rank=0;
    for(int k=i*8;k<i*8+8;k++){
        State& s=w->beam[0][k];
        if(s.n<0)continue;
        int q=cost(s);
        if(best<0||q<rank){best=k;rank=q;}
    }
    Tape& d=w->tape[i];
    if(best<0){d.s.n=-1;out->a[2*i].status=-1;return;}
    d.s=w->beam[0][best];
    int j=d.s.n;
    for(int r=319;r>=0;--r){
        Trace& t=w->hist[r][best];
        if(t.num>j||t.num<0||t.num>4){err(out,4);return;}
        for(int k=t.num-1;k>=0;--k)d.back[--j]=t.code[k];
        best=t.parent&63;
    }
    if(j)err(out,4);
}
F int value_cost(Input* p,Index* g,State& s,U v,W tag,int joint,int& probes){
    if(!v||initial(p,v)>=0||slot(s,v,tag,joint)>=0)return 0;
    return price(v,lookup(g,v,probes));
}
// The three forecasts do not grant any free writes.
K(settle){
    EACH;
    State& s=w->tape[i].s;
    Answer& a=out->a[i*2];
    if(s.n<0||a.status)return;
    for(int step=0;step<16;++step){
        U x;W tag;
        if(!focus(p,s,0,x,tag)){
            if(s.unmet||s.debt)err(out,8);
            a.status=1;return;
        }
        a.len=s.n;a.peak=s.peak;a.cross=s.shared;
        if(s.n>=T){a.status=-2;inc(out,Stuck);return;}
        int probes=0;
        Edge e=lookup(g,x,probes);
        Trace t{};bool ok=false;
        if(e.v&&(e.cost==1||(e.a<x&&e.b<x))){
            ok=put(p,g,s,t,x,tag,e.a,e.b,e.op,joint,probes);
        }else if(x<3){
            U v=x==1?p->start[0]:1;
            ok=put(p,g,s,t,x,tag,v,v,x==1?3:0,joint,probes);
        }else{
            int best=0x7fffffff;
            U choice=2;
            for(int k=0;k<3;++k){
                U d=k==0?2:k==1?(i%2?16:256):0;
                if(k==2){
                    int j=nth(s.mask,mix(seed+s.n));
                    if(j<0)continue;
                    d=s.val[j];
                }
                if(d<2||d>=x)continue;
                int q=(x%d?128:64)+value_cost(p,g,s,d,tag,joint,probes)
                    +value_cost(p,g,s,x/d,tag,joint,probes)
                    +value_cost(p,g,s,x%d,tag,joint,probes);
                if(q<best){best=q;choice=d;}
            }
            ok=split(p,g,s,t,x,tag,choice,false,joint,probes);
        }
        inc(out,FinalProbes,probes);
        if(probes>16){err(out,8);return;}
        if(!ok){
            a.status=s.n>=T?-2:-3;
            inc(out,Stuck);return;
        }
        for(int k=0;k<t.num;++k)w->tape[i].back[s.n-t.num+k]=t.code[k];
        inc(out,Settlement,t.num);
    }
}
