// Test the same admission cost and reverse writes with two prescribed offers.
// Both are one step away from the starts, but only one can reuse the open six.
K(plant){
    EACH;
    State& init=w->beam[0][0];
    Trace first{};
    int probes=0;
    Tape& t=w->tape[0];
    if(round==3){
        t.s=init;
        out->control=3;
        return;
    }
    if(round==2){
        U sum=5928;
        for(int j=47;j>0;--j){
            U b=p->start[j];
            Trace z{};
            if(!put(p,g,init,z,sum,1,sum-b,b,0,joint,probes)){err(out,128);return;}
            t.back[47-j]=z.code[0];
            sum-=b;
        }
        if(sum!=100||init.peak!=48){err(out,128);return;}
        t.s=init;
        // Try a write with 48 simultaneously live inputs, none dying.
        // Repacking must reject it rather than picking register 48.
        Tape& extra=w->tape[1];
        extra.end=48;
        for(int j=0;j<48;++j){extra.uses[j]=1;extra.slot[j]=j;}
        extra.uses[0]=3;
        extra.slot[48]=-2;
        out->a[3].len=49;
        out->a[3].status=2;
        out->control=48;
        return;
    }
    if(!put(p,g,init,first,30,1,6,5,2,joint,probes)){err(out,128);return;}
    State a=init,b=init;
    Trace u{},v{};
    if(!put(p,g,a,u,8,2,4,4,0,joint,probes)||
       !put(p,g,b,v,8,2,round?7:6,round?1:2,0,joint,probes)){err(out,128);return;}
    bool share=cost(b)<cost(a);
    if(share!=bool(joint&&!round)||(round?cost(a)>=cost(b):(!share&&cost(a)!=cost(b)))){
        err(out,128);return;
    }
    t.s=share?b:a;
    t.back[0]=first.code[0];
    t.back[1]=share?v.code[0]:u.code[0];
    out->control=share?2:1;
}
K(boundary){
    EACH;
    U m=~0ULL;
    if(calc(0,1,0,m)||calc(m,1,0,m)||calc(m,2,2,m)||calc(5,2,3,m)||
       calc(3,3,1,m)||calc(5,4,0,8)||calc(25,5,3,m)!=5){err(out,256);return;}
    State s{};Trace t{};
    int probes=0;
    // A live cut of 48 inputs can reuse its output slot, not create a 49th.
    s.mask=(1ULL<<48)-1;
    for(int j=0;j<48;++j){s.val[j]=j+100;s.tag[j]=1;}
    s.val[0]=8;s.val[1]=6;
    State before=s;
    State tagged=s;
    tagged.tag[1]=2;
    if(put(p,g,tagged,t,8,1,6,2,0,joint,probes)!=bool(joint)){err(out,256);return;}
    t.num=0;
    if(!put(p,g,s,t,8,1,6,2,0,joint,probes)||s.peak!=48){err(out,256);return;}
    t.num=0;
    if(put(p,g,before,t,8,1,3,5,0,joint,probes)){err(out,256);return;}
    s.todo=2;s.val[0]=9;
    if(put(p,g,s,t,8,1,3,5,0,joint,probes)){err(out,256);return;}
    State open{};Trace z{};
    open.todo=open.unmet=2;
    if(!put(p,g,open,z,8,2,6,2,0,joint,probes)||waitnode(open)<0){err(out,256);return;}
    // Reopening the same value cannot certify a cycle as a complete tape.
    if(!put(p,g,open,z,6,2,8,2,1,joint,probes)||waitnode(open)<0){err(out,256);return;}
    out->control=15;
}
