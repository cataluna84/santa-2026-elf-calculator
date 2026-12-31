#include <cassert>
#include <cstdio>
#include "relwalk.hpp"
using namespace relwalk;
// sm puzzle: T_i = q_i*B with B planted; the seed program builds every target from scratch by double-and-add.
int main(){
  const u64 L=1000000000000000ULL; std::vector<u64> st={3,7,11,13}; const u64 B=98765431ULL;
  std::vector<u64> tg; for(u64 q:{5ULL,7ULL,11ULL,14ULL,33ULL,77ULL,91ULL,143ULL,1001ULL,2002ULL}) tg.push_back(q*B);
  std::vector<u64> v; v.push_back(1);
  for(u64 t:tg){ u64 c=1; int hi=63-__builtin_clzll(t); for(int i=hi-1;i>=0;--i){ c*=2; v.push_back(c); if(t>>i&1){++c; v.push_back(c);} } }
  int start=0; const double T0=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
  Walker w(7); assert(w.init(st,tg,v,L)); start=w.size(); assert(w.consistent());
  double el=0; int checks=0;
  while(el<4.0){ for(int k=0;k<20000;k++) w.step(); assert(w.audit()); assert(w.consistent()); ++checks; for(u64 t:tg) assert(w.look(t)>=0); el=std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count()-T0; }
  printf("synthetic sm: start=%d best=%d in %.1fs, it=%llu swaps=%llu hubwins=%llu twos=%llu consistency checks=%d\n",start,w.best,el,(unsigned long long)w.st.it,(unsigned long long)w.st.swaps,(unsigned long long)w.st.hubwins,(unsigned long long)w.st.twos,checks);
  assert(w.best<start);
}
