F int lookup_value(Tape& t,U v,int next) {
    W j=hashv(v)&1023U;
    for(int k=0;k<16;++k,j=(j+1)&1023U){
        int h=t.id[j];
        if(!h){
            t.id[j]=next+1;
            t.val[next]=v;
            return next;
        }
        if(t.val[h-1]==v)return h-1;
    }
    return -1;
}
// Keep the first occurrence of each value as a possible substitute. The
// unmerged order is always retained, even if merging would spill.
K(unroll){
    EACH;
    Tape& t=w->tape[i];
    Answer& a=out->a[i*2];
    Answer& b=out->a[i*2+1];
    if(a.status!=1){
        if(!a.status)err(out,16);
        return;
    }
    State& s=t.s;
    U used=0;
    int reg[R];
    for(int j=0;j<p->regs;++j) {
        reg[j]=-1;
        t.wire[j]=-1;
        if((s.mask>>j)&1) {
            int id=initial(p,s.val[j]);
            if(id<0||(used>>id&1)){err(out,16);return;}
            reg[j]=id;used|=1ULL<<id;
        }
    }
    for(int j=0;j<p->regs;++j)if(reg[j]<0) {
        reg[j]=__ffsll(~used)-1;
        used|=1ULL<<reg[j];
    }
    a.len=s.n;a.cross=s.shared;a.peak=s.peak;
    for(int j=0;j<a.len;j++) {
        W z=t.back[a.len-1-j];
        a.code[j]=pack(z&3,reg[(z>>2)&63],reg[(z>>8)&63],reg[(z>>14)&63]);
    }
    int n=0;
    for(int j=0;j<p->ns;++j) {
        int h=lookup_value(t,p->start[j],n);
        if(h<0){b.status=-4;inc(out,MergeLimit);return;}
        if(h==n){t.slot[n]=j;++n;}
        t.wire[j]=h;
    }
    t.end=n;
    for(int j=0;j<a.len;++j) {
        W z=a.code[j];
        int u=t.wire[(z>>2)&63],v=t.wire[(z>>8)&63],d=(z>>14)&63;
        if(u<0||v<0){err(out,32);return;}
        U x=calc(t.val[u],t.val[v],z&3,p->limit);
        if(!x){err(out,32);return;}
        int h=lookup_value(t,x,n);
        if(h<0){b.status=-4;inc(out,MergeLimit);return;}
        if(h==n){
            t.node[n][0]=u;t.node[n][1]=v;t.node[n][2]=z&3;
            ++n;
        }else inc(out,Remade);
        t.wire[d]=h;
    }
    for(int j=n-1;j>=t.end;--j){
        bool keep=t.uses[j]>0;
        for(int k=0;k<p->nt;++k)keep|=p->goal[k]==t.val[j];
        if(!keep){t.slot[j]=-1;continue;}
        t.slot[j]=-2;
        ++t.uses[t.node[j][0]];++t.uses[t.node[j][1]];
    }
    b.status=2;b.cross=a.cross;b.len=n;
}
K(repack){
    EACH;
    Tape& t=w->tape[i];
    Answer& b=out->a[i*2+1];
    if(b.status!=2)return;
    U free=(1ULL<<p->regs)-1;
    for(int j=0;j<t.end;++j)if(t.uses[j])free&=~(1ULL<<t.slot[j]);
    int peak=p->regs-__popcll(free);
    int n=b.len;b.len=0;
    for(int j=t.end;j<n;++j){
        if(t.slot[j]==-1)continue;
        int u=t.node[j][0],v=t.node[j][1];
        int x=t.slot[u],y=t.slot[v];
        if(x<0||y<0){err(out,64);return;}
        if(!--t.uses[u])free|=1ULL<<x;
        if(!--t.uses[v])free|=1ULL<<y;
        if(!free){b.status=-5;b.len=0;inc(out,MergePressure);return;}
        int d=__ffsll(free)-1;
        t.slot[j]=d;
        free^=1ULL<<d;
        int width=p->regs-__popcll(free);
        if(width>peak)peak=width;
        b.code[b.len++]=pack(t.node[j][2],x,y,d);
        if(!t.uses[j])free|=1ULL<<d;
    }
    b.status=1;b.peak=peak;
}
