#include "tokbench_abi.h"
#include <arm_neon.h>
static inline size_t mrg(const uint32_t*a,size_t i,size_t n,const uint32_t*b,size_t j,size_t m,uint32_t*o,size_t k){
  while(i<n&&j<m){uint32_t x=a[i],y=b[j]; if(x==y)o[k++]=x; i+=x<=y; j+=y<=x;} return k;}
static inline size_t blk(const uint32_t*a,size_t n,const uint32_t*b,size_t m,uint32_t*o){
  size_t i=0,j=0,k=0; const uint32x4_t bit={1,2,4,8};
  while(i+4<=n&&j+4<=m){uint32x4_t x=vld1q_u32(a+i),y=vld1q_u32(b+j);
    uint32x4_t e=vorrq_u32(vorrq_u32(vceqq_u32(x,y),vceqq_u32(x,vextq_u32(y,y,1))),vorrq_u32(vceqq_u32(x,vextq_u32(y,y,2)),vceqq_u32(x,vextq_u32(y,y,3))));
    uint32_t mk=vaddvq_u32(vandq_u32(e,bit)); while(mk){o[k++]=a[i+(size_t)__builtin_ctz(mk)];mk&=mk-1;}
    uint32_t p=a[i+3],q=b[j+3]; i+=4*(p<=q); j+=4*(q<=p);}
  return mrg(a,i,n,b,j,m,o,k);}
static inline size_t lb(const uint32_t*b,size_t lo,size_t hi,uint32_t v){while(lo<hi){size_t h=(lo+hi)/2; if(b[h]<v)lo=h+1;else hi=h;}return lo;}
static inline size_t gal(const uint32_t*a,size_t n,const uint32_t*b,size_t m,uint32_t*o,size_t g){
  size_t j=0,k=0; for(size_t i=0;i<n;i++){uint32_t v=a[i]; size_t s=g?g:1,lo=j,hi=j;
    while(hi<m&&b[hi]<v){lo=hi+1;hi+=s;s*=2;} if(hi>m)hi=m; j=lb(b,lo,hi,v); if(j>=m)break; if(b[j]==v)o[k++]=v;} return k;}
/* adaptive + skewed path guesses the next position from the global average gap */
size_t pb_u32_intersect(const uint32_t*a,size_t n,const uint32_t*b,size_t m,uint32_t*o){
  if(n>m){const uint32_t*t=a;a=b;b=t;size_t q=n;n=m;m=q;} if(!n)return 0; if(m/n<16)return blk(a,n,b,m,o);
  double inv=(double)(m-1)/((double)(b[m-1]-b[0])+1.0); size_t j=0,k=0; uint32_t bj=b[0];
  for(size_t i=0;i<n;i++){uint32_t v=a[i]; if(v>bj){ size_t g=j+(size_t)((double)(v-bj)*inv); if(g>=m)g=m-1; size_t lo,hi,s=4;
      if(b[g]<v){lo=g+1;hi=lo;while(hi<m&&b[hi]<v){lo=hi+1;hi+=s;s*=2;}if(hi>m)hi=m;}
      else{hi=g;lo=g;while(lo>j&&b[lo]>=v){hi=lo;lo=(lo-j>s)?lo-s:j;s*=2;} }
      j=lb(b,lo,hi,v); if(j>=m)break; bj=b[j]; }
    if(bj==v)o[k++]=v;} return k;}
