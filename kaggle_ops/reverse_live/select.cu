K(begin){
    EACH;
    State& s=w->beam[0][i];
    s.todo=s.unmet=0;s.mask=0;
    s.n=s.peak=s.shared=s.debt=s.credit=0;
    int probes=0;
    for(int j=0;j<p->nt;++j){
        U x=p->goal[j];
        if(initial(p,x)>=0)continue;
        s.todo|=1U<<j;
        s.debt+=price(x,lookup(g,x,probes));
    }
    s.unmet=s.todo;
}
// Equal register codes alone need not imply equal newly owed operands.
F bool same(Choice& a,Choice& b){
    if(b.rank<0||a.t.num!=b.t.num)return false;
    for(int j=0;j<a.t.num;++j)if(a.t.code[j]!=b.t.code[j])return false;
    State& s=a.s;
    State& t=b.s;
    if(s.mask!=t.mask||s.debt!=t.debt||s.unmet!=t.unmet||s.todo!=t.todo||
       s.peak!=t.peak||s.shared!=t.shared||s.credit!=t.credit)return false;
    for(U m=s.mask;m;m&=m-1){
        int j=__ffsll(m)-1;
        if(s.val[j]!=t.val[j]||s.tag[j]!=t.tag[j])return false;
    }
    return true;
}
// A rotating partition covers every parent-slot pair once per generation.
// Eight independently salted islands prevent a single cheap prefix taking over.
K(select_live){
    int i=base+blockIdx.x,lane=threadIdx.x;
    if(i>=end)return;
    Choice& offer=w->c[i*32+lane];
    bool duplicate=false;
    if(lane&&offer.rank>=0&&offer.t.num){
        for(int j=0;j<lane;++j)if(same(offer,w->c[i*32+j])){duplicate=true;break;}
    }
    // Even rejected offers participate. Ranking uses rotated parents, not this group.
    int duplicates=__popc(__ballot_sync(0xffffffffU,duplicate));
    if(lane)return;
    if(duplicates)inc(out,Duplicate,duplicates);
    int best=-1,score=0,shadow=-1,restored=0;
    W tie=0,shadowTie=0;
    int valid=0;
    for(int k=0;k<32;++k){
        W h=mix(seed+round*32+k);
        int parent=(i&~7)|((i+int(h&7))&7);
        if(!k)parent=i;
        int c=parent*32+k;
        int q=w->c[c].rank;
        if(q<0)continue;
        ++valid;
        W t=mix(seed+round*2048+c);
        if(best<0||q<score||(q==score&&t<tie)){best=c;score=q;tie=t;}
        // Re-rank the same offers without their immediate reuse credits.
        // This is a local diagnostic, not a second independent beam.
        q+=w->c[c].s.credit-w->beam[round&1][parent].credit;
        if(shadow<0||q<restored||(q==restored&&t<shadowTie)){
            shadow=c;restored=q;shadowTie=t;
        }
    }
    State& dst=w->beam[(round+1)&1][i];
    if(best<0){dst.n=-1;inc(out,Retired);return;}
    Choice& win=w->c[best];
    dst=win.s;
    w->hist[round][i]=win.t;
    int use=dst.credit>w->beam[round&1][best/32].credit;
    if(use)inc(out,Used);
    if(shadow!=best)inc(out,Changed);
    w->hist[round][i].parent|=((best%32)<<6)|(use<<11)|((shadow!=best)<<12)|(shadow<<13);
    W a=mix(i+round*N)^mix(best),b=0;
    for(int j=0;j<win.t.num;++j)b=mix(b^win.t.code[j]);
    atomicXor(&out->decisions,(U(a)<<32)|b);
    if(win.t.num){
        inc(out,Chosen);
        inc(out,Depth,win.t.num);
        if(!dst.todo&&waitnode(dst)<0)inc(out,Finished);
    }
    if(valid>1)inc(out,OverCut,valid-1);
}
