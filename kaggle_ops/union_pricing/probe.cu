D U draw(U seed,int b,int ix,int f){
    U z=seed+2654435761u*(ix+1)+2246822519u*(f+1)+3266489917u*b;
    z^=z>>16; z*=2146121005u; z^=z>>15; z*=2221713035u;
    return z^(z>>16);
}
struct Left { Node p[2]; Q x[2]; int id; Q v; };
D void left(const Input *in,State *s,U seed,int b,int ix,Left &p,int phase){
    bool dense=phase==1 || phase==5;
    if(!s->k) return;
    if(ix<256){
        if(ix<s->k){p.id=s->bank[ix];p.v=value(in,s,p.id);}
        return;
    }
    int a=s->bank[phase==5?10+ix%246:dense?0:draw(seed,b,ix,0)%s->k];
    int c=s->bank[dense?1:draw(seed,b,ix,1)%s->k];
    Q x=value(in,s,a), y=value(in,s,c);
    Q v=recipe(dense?2:draw(seed,b,ix,3)%5,x,y,in->lim,p.p[0],a,c);
    if(!v || v==x || v==y) return;
    p.x[0]=v;p.id=384;
    if(ix>=32896){
        int d=s->bank[dense?2:draw(seed,b,ix,2)%s->k];
        Q z=value(in,s,d);
        Q w=recipe(dense?1:draw(seed,b,ix,4)%5,v,z,in->lim,p.p[1],384,d);
        if(!w || w==v || w==z) return;
        p.x[1]=v=w;p.id=385;
    }
    p.v=v;
}
D Q complement(int j,Q t,Q p,Q l){
    if(j<2) return j?calc(2,p,t,l):calc(2,t,p,l);
    if(j==2) return calc(0,t,p,l);
    if(j==3) return calc(3,t,p,l);
    if(j==4) return calc(3,p,t,l);
    return calc(1,t,p,l);
}
D int candidate(const Input *in,State *s,int r,Left &p,U tok,int j,
                Q q,Node qn,U serial,int store){
    int z=s->pick[r];
    Q t=in->targets[z];
    bool rev=j==2 || j==5;
    int op=j==0?0:j<3?2:j==3?1:3;
    Q x=rev?q:p.v, y=rev?p.v:q;
    if(calc(op,x,y,in->lim)!=t || x==t || y==t) return 24;
    Node old=s->node[s->wit[z]];
    Q a=value(in,s,old.a),c=value(in,s,old.b);
    if(op==old.op && ((a==x && c==y) || (op<2 && a==y && c==x))) return 25;
    bool made=tok>=256;
    if(made && (q==value(in,s,qn.a)||q==value(in,s,qn.b))) return 24;
    if(made && (q==p.x[0] || q==p.x[1])) return 26;
    for(int l=0;l<6;l++){
        Q v=in->targets[s->pick[l]];
        if(v==p.x[0] || v==p.x[1] || (made && v==q)) return 27;
    }
    int id=made?386:s->bank[tok];
    Node root=rev?form(op,id,p.id):form(op,p.id,id);
    Node n[4]={p.p[0],p.p[1],qn,root};
    Q v[4]={p.x[0],p.x[1],made?q:0,t};
    U m[12]={}, cost=0;
    for(int e=0;e<4;e++) if(v[e]){
        cost++;
        for(int k=0;k<2;k++){
            int h=k?n[e].b:n[e].a;
            if(h>=0 && h<384)
                for(int w=0;w<12;w++) m[w]|=s->old[h][w];
        }
    }
    U hash=2166136261u;
    for(int w=0;w<12;w++){
        hash=(hash^m[w])*16777619u;
        cost+=__popc(m[w]&~s->keep[w]);
    }
    int ix=7*r+hash%7;
    U key=(cost<<20)|serial;
    if(store<0){
        atomicMin(s->bin+ix,key);
        return 0;
    }
    if(store!=ix || key!=s->bin[ix]) return 28;
    Choice &o=s->opt[8*r+1+hash%7];
    for(int w=0;w<12;w++) o.m[w]=m[w];
    o.valid=1;
    for(int e=0;e<4;e++) if(v[e]){
        int k=384+4*ix+e;
        if(n[e].a>=384) n[e].a+=4*ix;
        if(n[e].b>=384) n[e].b+=4*ix;
        s->node[k]=n[e];
        s->lvl[k]=e==3?3:e==1?2:1;
    }
    return 0;
}
ENTRY(probe){
    LANE;
    if(phase==2 || phase==4){
        // Two exact indirect catalog hits for each feasible complement of 35 and 105.
        const int pool[10]={6,1,7,2,10,60,20,120,49,75};
        s->bank[i]=i;
        s->val[i]=pool[i%10];
        for(int w=0;w<12;w++) s->old[i][w]=~0u;
        if(phase==4){
            s->old[i][11]=i<10?0:~U(i);
            if(i>=10) s->val[i]=6;
            if(i<6){s->pick[i]=i;s->wit[i]=256;}
            if(!i) for(int w=0;w<12;w++) s->old[256][w]=~0u;
        }
        if(!i) s->k=256;
        return;
    }
    int r=phase==3?i:i>>16, ix=phase==3?2:i&65535;
    Left p={};left(in,s,seed,b,ix,p,phase);
    if(!p.v) return;
    atomicAdd(out+17,1u);
    for(int j=0;j<6;j++){
        Q q=complement(j,in->targets[s->pick[r]],p.v,in->lim);
        if(!q) continue;
        atomicAdd(out+18,1u);
        for(int h=0;h<2;h++){
            U tok=cat[2*bucket(q)+h];
            if(tok==~0u || (phase==3 && (j!=3 || tok!=U(6+r)))) continue;
            Node n={};
            if(decode(in,s,tok,n)!=q){atomicAdd(out+19,1u);continue;}
            atomicAdd(out+20,1u);
            int reason=candidate(in,s,r,p,tok,j,q,n,2*(ix*6+j)+h,-1);
            atomicAdd(out+(reason?reason:40+r),1u);
        }
    }
}
ENTRY(expand){
    LANE;
    if(s->bin[i]==~0u) return;
    U code=s->bin[i]&1048575u;
    int r=i/7, ix=code/12, j=(code/2)%6;
    Left p={};left(in,s,seed,b,ix,p,phase);
    if(phase==1) out[58]=s->bin[i];
    Q q=complement(j,in->targets[s->pick[r]],p.v,in->lim);
    U tok=cat[2*bucket(q)+(code&1)];
    Node n={};
    if(tok==~0u || decode(in,s,tok,n)!=q ||
       candidate(in,s,r,p,tok,j,q,n,code,i)) FAIL(64)
    atomicAdd(out+46+r,1u);
}
