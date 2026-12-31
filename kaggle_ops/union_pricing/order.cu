D U active(State *s,int code,int w){
    return s->half[code>>9].m[w]|s->half[512+(code&511)].m[w]|
           (w<12?s->keep[w]:0u);
}
// Old prerequisites sort first. Each level at that boundary sorts before its readers.
D int rankkey(State *s,int i){
    return ((i<384?i:s->after[i])+1)*4096+s->lvl[i]*1024+i;
}
ENTRY(layout){
    LANE;
    int slot=(phase>>1)&3, stage=phase>>3;
    Order &q=s->order[slot];
    U *a=out+80+400*slot;
    if(stage==7){
        if(i<8) s->node[i]=form(0,i?i-1:-1,-2);
        if(!i){
            s->half[0].m[0]=255;
            s->half[0].m[12]=11;
            s->node[384]=form(1,7,-2);
            s->node[385]=form(2,384,7);
            s->node[387]=form(0,385,-2);
            s->lvl[384]=1;s->lvl[385]=2;s->lvl[387]=3;
        }
        return;
    }
    if(stage>=3){
        if(i>=in->n) return;
        int live=stage==4?48:47;
        int src=i<in->n-48?1:(i-(in->n-48))%live;
        s->node[i]={0,stage==5 && i==0?0:-1-src,-1};
        if(stage==6){
            if(i<12) s->half[0].m[i]=i==11?0x7fffffffu:~0u;
            return;
        }
        q.pos[i]=i+1;q.at[i]=i;
        if(!i) a[1]=in->n;
        return;
    }
    if(stage==0){
        U key=out[64+4*(phase&1)+slot];
        if(key==~0u){if(!i) a[0]=3;return;}
        int code=key&262143;
        if(i<18){
            U m=active(s,code,i),seen=0,repeated=0;
            atomicAdd(a+1,(U)__popc(m));
            for(int r=0;r<6;r++){
                int t=pick_slot(code,r);
                if(!t) continue;
                U w=s->opt[r*8+(i<12?0:t)].m[i];
                repeated|=seen&w;
                seen|=w;
            }
            if(i<12) atomicAdd(a+7,(U)__popc(repeated&~m));
            else atomicAdd(a+8,(U)__popc(repeated));
        }
        if(!i){
            a[3]=code;
            a[5]=4096+s->half[code>>9].solo+s->half[512+(code&511)].solo;
            for(int r=0;r<6;r++){
                int t=pick_slot(code,r);
                a[6]+=s->opt[r*8+t].solo>0;
                a[9]+=t!=0;
            }
        }
        if(!(active(s,code,i/32)&flag(i))) return;
        int x=rankkey(s,i),at=0;
        for(int j=0;j<552;j++)
            if((active(s,code,j/32)&flag(j)) && rankkey(s,j)<x) at++;
        if(at>=384) FAIL(2048)
        q.pos[i]=at+1;q.at[at]=i;
    }else if(stage==1){
        int t=q.pos[i];
        if(!t) return;
        Node n=s->node[i];
        for(int k=0;k<2;k++){
            int z=k?n.b:n.a;
            if(z < -in->ns || z>=552 || (z>=0 && (!q.pos[z] || q.pos[z]>=t))) FAIL(4096)
            atomicMax(q.last+48+z,t);
        }
    }else if(!i && !a[0]){
        a[4]=in->n-a[1];
        for(int j=0;j<in->ns;j++) if(q.last[47-j]){
            q.live|=bit(j);q.loc[47-j]=j;
        }
        a[2]=__popcll(q.live);
    }
}

ENTRY(emit){
    LANE;
    Order &q=s->order[i];
    U *a=out+80+400*i;
    if(a[0]) return;
    for(int j=8*phase;j<8*phase+8 && j<a[1];j++){
        int z=q.at[j];
        Node n=s->node[z];
        int x=q.loc[n.a+48],y=q.loc[n.b+48];
        if(!(q.live&bit(x)) || !(q.live&bit(y))) FAIL(8192)
        if(q.last[n.a+48]==j+1) q.live&=~bit(x);
        if(q.last[n.b+48]==j+1) q.live&=~bit(y);
        Q avail=(bit(in->regs)-1)&~q.live;
        if(!avail){a[0]=2;return;}
        int d=__ffsll(avail)-1;
        q.live|=bit(d);q.loc[z+48]=d;
        U width=__popcll(q.live);
        if(width>a[2]) a[2]=width;
        a[16+j]=((U)n.op<<24)|(x<<16)|(y<<8)|d;
        if(!q.last[z+48]) q.live&=~bit(d);
        if(j+1==a[1]){
            if(q.live) FAIL(16384)
            a[0]=1;
        }
    }
}
