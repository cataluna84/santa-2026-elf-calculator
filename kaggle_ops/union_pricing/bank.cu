// Advance the pre-shift product by one, keeping the same 19-bit bucket as 6.
D Q collision(){
    Q inverse=1;
    for(int k=0;k<6;k++) inverse*=2-11400714819323198485ull*inverse;
    Q y=6+inverse;
    return y^(y>>32);
}
ENTRY(bank){
    LANE;
    if(phase==0){
        if(s->use[i]&~s->chosen[b]) atomicOr(s->keep+i/32,flag(i));
        for(int j=0;j<6;j++) if(s->val[i]==in->targets[s->pick[j]])
            atomicOr(s->blocked+i/32,flag(i));
        return;
    }
    if(phase==1){
        if(i<in->ns){s->bank[i]=-i-1;atomicAdd(&s->k,1);return;}
        int z=i-in->ns;
        s->score[z]=0;
        for(int w=0;w<12;w++) if(s->old[z][w]&s->blocked[w]) return;
        int ix=(z+in->n-((seed+31*b)%in->n))%in->n;
        if(!(s->keep[z/32]&flag(z))) ix+=in->n;
        s->score[z]=1+ix;
        return;
    }
    if(phase==2){
        if(!s->score[i]) return;
        int p=in->ns;
        for(int j=0;j<in->n;j++) p+=s->score[j] && s->score[j]<s->score[i];
        if(p<256){s->bank[p]=i;atomicAdd(&s->k,1);}
        else atomicAdd(out+13,1u);
        return;
    }
    if(phase==4){
        if(i<256){
            s->bank[i]=i;
            // Both products hash to the same bucket; the second is not 6.
            s->val[i]=i<128?1:i==129?collision():6;
            if(!i) s->k=256;
        }
        return;
    }
    out[12]=s->k;
    for(int j=0;j<42;j++) s->bin[j]=~0u;
}
ENTRY(catalog){
    LANE;
    if(phase==2){
        // A full tile of distinct upper-triangle products shares one bucket.
        i=256+5*(256*(i/128)+128+i%128)+1;
    }
    if(phase==4){
        Q l=~0ull;
        if(calc(0,l,1,l) || calc(1,l/2+1,2,l) || calc(2,7,7,l) ||
           calc(2,1,2,l) || calc(3,7,2,l) || calc(3,9,0,l) ||
           calc(0,l-1,1,l)!=l || calc(3,l,1,l)!=l ||
           calc(1,l,1,l)!=l || calc(1,123,2,245)) FAIL(32768)
        out[29]=1;
        return;
    }
    if(phase==3){
        U *slot=cat+2*bucket(6);
        Node n;
        if(slot[0]!=897 || slot[1]!=902 || decode(in,s,slot[0],n)!=6 ||
           decode(in,s,slot[1],n)!=collision()) FAIL(32)
        return;
    }
    if(i<256){if(i>=s->k)return;}
    else {
        int j=(i-256)/5;
        if(j/256>j%256 || j%256>=s->k) return;
    }
    atomicAdd(out+14,1u);
    Node n;
    Q z=decode(in,s,i,n);
    if(!z) return;
    atomicAdd(out+15,1u);
    // Every token is submitted once. Cascading the displaced minimum preserves
    // the two earliest recipes independently of arrival order.
    U *slot=cat+2*bucket(z);
    U prev=atomicMin(slot,(U)i);
    if(prev==~0u || atomicMin(slot+1,prev>(U)i?prev:(U)i)==~0u)
        atomicAdd(out+16,1u);
}
