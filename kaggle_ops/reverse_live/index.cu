// Tickets settle collisions in fixed order, independently of thread arrival.
constexpr W Q=131072;
F Edge atom(Input* p,W i){
    int u=i%p->ns;i/=p->ns;
    int v=i%p->ns;i/=p->ns;
    U a=p->start[u],b=p->start[v];
    return {a,b,calc(a,b,i%4,p->limit),int(i%4),1};
}
F Edge build(Input* p,W i){
    W n=p->ns*4*p->ns;
    if(i<n)return atom(p,i);
    if(i<n+4)return {p->start[0],p->start[0],1,3,1};
    W j=i-n-4;
    int op=j%4;j/=4;
    Edge a=atom(p,j%n);
    j/=n;
    bool raw=j<p->ns;
    U b=raw?p->start[j]:atom(p,(j-p->ns)%n).v;
    if(j>=p->ns+n){
        // Larger rows use a finite scrambled second sweep with a unit seed.
        W z=mix(i);
        a=atom(p,z%n);
        b=(z&8)?1:atom(p,mix(z)%n).v;
        op=(z>>8)%4;
    }
    U x=calc(a.v,b,op,p->limit);
    if(x==a.v||x==b)x=0;
    return {a.v,b,x,op,raw||a.v==b?2:3};
}
K(forge){
    EACH;
    Edge e=build(p,i);
    if(!e.v)return;
    W ticket=((4-e.cost)<<20)|(Q-i);
    atomicMax(&g->ticket[hashv(e.v)&(H-1)],ticket);
}
K(catalog){
    EACH;
    W z=g->ticket[i];
    if(!z)return;
    Edge e=build(p,Q-(z&0xfffffU));
    if(!e.v||(hashv(e.v)&(H-1))!=i||calc(e.a,e.b,e.op,p->limit)!=e.v){err(out,1);return;}
    g->e[i]=e;
    atomicAdd(&g->count,1ULL);
    atomicXor(&g->sig,(U(mix(i^z))<<32)|mix(hashv(e.v)^hashv(e.a)^mix(hashv(e.b))));
}
