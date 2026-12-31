D inline U bucket(Q x){
    return (U)(((x^(x>>32))*11400714819323198485ull)>>45);
}
D inline Q recipe(int op, Q a, Q c, Q limit, Node &n, int x, int y){
    bool rev=(op==4 || (op==2 && a<c));
    if(op==4) op=3;
    n=rev?form(op,y,x):form(op,x,y);
    return rev?calc(op,c,a,limit):calc(op,a,c,limit);
}
D inline Q decode(const Input *in,State *s,U token,Node &n){
    if(token<256) return value(in,s,s->bank[token]);
    int t=token-256,a=s->bank[(t/5)/256],c=s->bank[(t/5)%256];
    return recipe(t%5,value(in,s,a),value(in,s,c),in->lim,n,a,c);
}
