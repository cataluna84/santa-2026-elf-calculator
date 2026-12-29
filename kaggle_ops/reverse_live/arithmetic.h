F U calc(U a,U b,int op,U m){
    if(!a||!b||a>m||b>m)return 0;
    if(op==0)return a<=m-b?a+b:0;
    if(op==1)return a>b?a-b:0;
    if(op==2)return a<=m/b?a*b:0;
    if(op==3)return a%b?0:a/b;
    return 0;
}
F int initial(Input* p,U x){
    for(int j=0;j<p->ns;++j)if(p->start[j]==x)return j;
    return -1;
}
F W pack(int op,int a,int b,int d){return op|(a<<2)|(b<<8)|(d<<14);}
