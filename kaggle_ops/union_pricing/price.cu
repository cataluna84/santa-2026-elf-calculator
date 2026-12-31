D int slot(int code,int r){
    return 8*r+pick_slot(code,r);
}
ENTRY(halves){
    LANE;
    if(i<8) out[64+i]=~0u;
    int side=i/512, code=(i&511)<<(side?0:9);
    Half &h=s->half[i];
    for(int r=3*side;r<3*side+3;r++){
        Choice &o=s->opt[slot(code,r)];
        if(!o.valid) return;
        h.solo+=o.solo;
        for(int w=0;w<18;w++) h.m[w]|=o.m[w];
    }
    h.valid=1;
}
D void shortlist(U *keys,int code,int delta){
    U x=((4096u-delta)<<18)+code;
    for(int k=0;k<4;k++){
        U prior=atomicMin(keys+k,x);
        if(prior==~0u) break;
        x=prior>x?prior:x;
    }
}
ENTRY(price){
    LANE;
    Half &a=s->half[i>>9], &d=s->half[512+(i&511)];
    if(!a.valid || !d.valid) return;
    atomicAdd(out+31,1u);
    U changed=0, positive=0;
    int id[6];
    for(int r=0;r<6;r++){
        id[r]=slot(i,r);
        if(id[r]&7) changed|=flag(r);
        positive+=s->opt[id[r]].solo>0;
    }
    if(!changed){atomicAdd(out+32,1u);return;}
    if(__popc(changed)==1){atomicAdd(out+33,1u);return;}
    int cost=0;
    // Dependences carried by unchanged roots cannot connect two substitutions.
    U edges[6]={};
    bool shared=false;
    for(int w=0;w<18;w++){
        U base=w<12?s->keep[w]:0;
        U m=base|a.m[w]|d.m[w];
        cost+=__popc(m);
        for(int r=0;r<6;r++) if(!(changed&flag(r))) base|=s->opt[r*8].m[w];
        U diff[6]={};
        for(int r=0;r<6;r++) if(changed&flag(r)){
            U z=(s->opt[r*8].m[w]^s->opt[id[r]].m[w])&~base;
            diff[r]=z;
            for(int t=0;t<r;t++) if(z&diff[t]){
                edges[r]|=flag(t);edges[t]|=flag(r);
                if(w>=12 || (z&diff[t]&~m)) shared=true;
            }
        }
    }
    if(phase==1){
        // The fixed-pair control has exactly one two-edit tuple, including when
        // the outside user removes its only connecting dependency.
        out[58]=cost;
        out[59]=1024+a.solo+d.solo;
        out[60]=positive;
        out[61]=s->keep[0];
        out[62]=changed;
        out[63]=i;
    }
    U seen=changed&(-changed);
    for(int k=0;k<5;k++)
        for(int r=0;r<6;r++) if(seen&flag(r)) seen|=edges[r];
    if(seen!=changed){atomicAdd(out+34,1u);return;}
    int delta=in->n-cost;
    atomicMax(out+38,U(1024+delta));
    if(delta<=0){atomicAdd(out+35,1u);return;}
    atomicAdd(out+36,1u);
    if(!positive && shared) atomicAdd(out+37,1u);
    shortlist(out+64,i,a.solo+d.solo);
    shortlist(out+68,i,delta);
}
