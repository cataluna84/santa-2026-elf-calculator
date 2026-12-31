D int origin(State *s,int label){
    return label<0?-1:label<384?label:s->after[label];
}
ENTRY(intern){
    LANE;
    int h=i+384,l=(phase+1)/2;
    if(phase==7){
        int j=i<2?0:i;
        s->node[h]=form(0,-1-j%48,-1-((5+j/48+j)%48));
        s->lvl[h]=1;
        return;
    }
    if(phase==8){
        if(s->cid[384]!=384 || s->cid[385]!=384 || s->cid[386]!=386) FAIL(131072)
        out[30]=1;
        return;
    }
    if(s->lvl[h]!=l) return;
    Node n=s->node[h];
    if(phase&1){
        if(n.a>=384) n.a=s->cid[n.a];
        if(n.b>=384) n.b=s->cid[n.b];
        if((n.a>=384 && (!s->lvl[n.a] || s->lvl[n.a]>=l)) ||
           (n.b>=384 && (!s->lvl[n.b] || s->lvl[n.b]>=l))) FAIL(128)
        s->node[h]=form(n.op,n.a,n.b);
        int a=origin(s,n.a), c=origin(s,n.b);
        s->after[h]=a>c?a:c;
    }else{
        int k=h;
        for(int j=384;j<h;j++) if(s->lvl[j]==l){
            Node p=s->node[j];
            if(p.op==n.op && p.a==n.a && p.b==n.b){k=j;break;}
        }
        s->cid[h]=k;
        if(k!=h) atomicAdd(out+21,1u);
    }
}

D void fixture(Choice &o,int phase,int r,int a){
    if(phase==4){
        o.valid=1;
        if(a) o.m[12]=1u;
        else o.m[2*r]=o.m[2*r+1]=~0u;
    }else if(!a){
        o.valid=1;
        o.m[0]=flag(3+r);
        if(r<2) o.m[0]|=phase==3?(r?6u:1u):7u;
    }else if(phase==3){
        if(a==1 && r<2){o.valid=1;o.m[12]=flag(r);}
    }else if(r==0 && a<=6){
        o.valid=1;
        if(a!=1 && a!=5){o.m[0]=3;o.m[12]=flag(a);}
        else o.m[12]=3u<<(a+7);
    }else if(r==1 && a==1){
        o.valid=1;
        o.m[12]=1;
    }
}
ENTRY(options){
    LANE;
    int r=i/8,a=i%8;
    Choice &o=s->opt[i];
    if(phase==6){
        if(!a || !o.valid) return;
        int h=384+4*(7*r+a-1);
        if(s->lvl[h]!=1 || s->lvl[h+1]!=2 || s->lvl[h+2]!=1 || s->lvl[h+3]!=3)
            FAIL(524288)
        atomicAdd(out+58,1u);
        return;
    }
    if(phase==5){
        if(i==5) out[58]=1024+o.solo;
        return;
    }
    if(phase>=2){fixture(o,phase,r,a);return;}
    if(phase==0){
        if(!a){
            int id=s->wit[s->pick[r]];
            if(id<0 || id>=in->n) FAIL(256)
            for(int w=0;w<12;w++) o.m[w]=s->old[id][w];
            o.valid=1;
        }else if(o.valid){
            int start=384+4*(7*r+a-1);
            for(int h=start;h<start+4;h++) if(s->lvl[h]){
                int j=s->cid[h];
                if(j<384 || j>=552) FAIL(512)
                o.m[j/32]|=flag(j);
            }
        }
        return;
    }
    if(!o.valid) return;
    int cost=0;
    for(int w=0;w<18;w++){
        U m=o.m[w]|(w<12?s->keep[w]:0);
        for(int j=0;j<6;j++) if(j!=r) m|=s->opt[j*8].m[w];
        cost+=__popc(m);
    }
    o.solo=in->n-cost;
    if(!a){if(o.solo) FAIL(1024) return;}
    atomicMax(out+39,U(1024+o.solo));
    for(int j=1;j<a;j++) if(s->opt[8*r+j].valid){
        bool same=true;
        for(int w=0;w<12;w++) if(o.m[w]!=s->opt[8*r+j].m[w]) same=false;
        if(same) return;
    }
    atomicAdd(out+52+r,1u);
}
