ENTRY(trace){
    LANE;
    if(!phase){
        out[1]=sizeof(State);
        for(int j=0;j<8;j++) out[64+j]=~0u;
        for(int r=0;r<48;r++) s->def[r]=r<in->ns?-1-r:-100;
        for(int j=0;j<in->nt;j++) s->wit[j]=-1;
        return;
    }
    if(phase<50){
        int a=(phase-1)*8;
        for(int j=a;j<in->n && j<a+8;j++){
            U c=in->code[j];
            int op=c>>24, x=(c>>16)&255, y=(c>>8)&255, d=c&255;
            if(op>3 || x>=in->regs || y>=in->regs || d>=in->regs) FAIL(1)
            int p=s->def[x],q=s->def[y];
            if(p==-100 || q==-100) FAIL(2)
            Q z=calc(op,value(in,s,p),value(in,s,q),in->lim);
            if(!z) FAIL(4)
            s->node[j]=form(op,p,q);
            s->val[j]=z;
            for(int w=0;w<12;w++)
                s->old[j][w]=(p<0?0:s->old[p][w])|(q<0?0:s->old[q][w]);
            s->old[j][j/32]|=flag(j);
            for(int k=0;k<in->nt;k++)
                if(s->wit[k]<0 && in->targets[k]==z) s->wit[k]=j;
            s->def[d]=j;
        }
        return;
    }
    if(phase==54){
        if(s->val[0]!=s->val[1] || s->old[2][0]!=7 ||
           s->node[2].a!=0 || s->node[2].b!=1) FAIL(65536)
        out[28]=1;
        return;
    }
    if(phase==52){
        s->use[i]=bit(i%64)|bit((i+1)%64);
        if(i<64) s->users[i]=bit(i);
        return;
    }
    if(phase==53){
        for(int w=0;w<12;w++) s->old[i][w]=~0u;
        s->val[i]=i+1;
        s->use[i]=bit(63);
        return;
    }
    if(phase==50){
        Q mask=0;
        for(int j=0;j<in->nt;j++){
            int w=s->wit[j];
            if(w<0) FAIL(8)
            if(s->old[w][i/32]&flag(i)) mask|=bit(j);
        }
        s->use[i]=mask;
        if(!mask) atomicAdd(out+2,1u);
    } else {
        Q m=0;
        for(int j=0;j<in->n;j++)
            if(s->val[j]==in->targets[i]) m|=s->use[j];
        s->users[i]=m;
    }
}

ENTRY(groups){
    LANE;
    if(out[0] || out[2] || in->nt<6) return;
    if(phase==3){
        // Hold the same six obligations for both price controls. A seventh target
        // pins the original helper without becoming a seventh packet choice.
        if(in->n!=7 || (in->nt!=6 && in->nt!=7)) FAIL(262144)
        s->chosen[0]=63;
        for(int j=0;j<6;j++) s->pick[j]=j;
        out[8]=63;
        return;
    }
    if(phase==0){
        Q g=s->use[i];
        if(__popcll(g)<2 || __popcll(g)>6) return;
        atomicAdd(out+3,1u);
        int a=(seed+17u*i)%in->nt;
        for(int step=0;step<4 && __popcll(g)<6;step++){
            Q need=0;
            for(int j=0;j<in->nt;j++) if(g&bit(j)) need|=s->users[j];
            int k=-1,prio=3;
            for(int j=0;j<in->nt;j++){
                int t=(a+j)%in->nt;
                if(g&bit(t)) continue;
                int rank=(need&bit(t))?0:((s->users[t]&~(g|bit(t)))?2:1);
                if(rank<prio){prio=rank;k=t;}
            }
            if(k<0) FAIL(16)
            g|=bit(k);
        }
        for(int j=0;j<in->nt;j++) if((g&bit(j)) && (s->users[j]&~g)){
            atomicAdd(out+4,1u);return;
        }
        U freed=0,multi=0;
        for(int j=0;j<in->n;j++) if(!(s->use[j]&~g)){
            freed++;
            multi+=__popcll(s->use[j])>=2;
        }
        if(freed<=6){atomicAdd(out+5,1u);return;}
        s->group[i]=g;
        s->score[i]=(multi<<10)+freed;
        return;
    }
    Q g=s->group[i];
    if(!g) return;
    if(phase==1){
        for(int j=0;j<i;j++) if(s->group[j]==g){
            s->dup[i]=1;
            atomicAdd(out+6,1u);
            return;
        }
        atomicAdd(out+7,1u);
        return;
    }
    if(s->dup[i]) return;
    int rank=0;
    for(int j=0;j<in->n;j++) if(s->group[j] && !s->dup[j]){
        if(s->score[j]>s->score[i] || (s->score[j]==s->score[i] && s->group[j]<g))
            rank++;
    }
    if(rank<2) s->chosen[rank]=g;
    if(rank!=b) return;
    out[8]=(U)g;out[9]=(U)(g>>32);
    out[10]=s->score[i]&1023;out[11]=s->score[i]>>10;
    int n=0;
    for(int j=0;j<in->nt;j++) if(g&bit(j)) s->pick[n++]=j;
}
