#include "tokbench_abi.h"
#include <arm_neon.h>
#include <string.h>
enum{TS=1,TL=2,O3=4,LG=8,SU=16,O2=32,L1=64,O4=64,TC=128,CA=TS|TL|TC};
static const uint8_t T1[16]={TL,TL,TL,TL,TL,TL,TL,TL,TC,TC,TC,TC,TS|O2,TS,TS|O3|SU,TS|LG|L1|O4};
static const uint8_t T2[16]={CA|O3|O2|O4,CA|O2,CA,CA,CA|LG,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1,CA|LG|L1|SU,CA|LG|L1,CA|LG|L1};
static const uint8_t T3[16]={TS,TS,TS,TS,TS,TS,TS,TS,TL|O2|TC|O3|L1|O4,TL|O2|TC|O3|LG,TL|O2|TC|SU|LG,TL|O2|TC|SU|LG,TS,TS,TS,TS};
static inline uint8x16_t chk(uint8x16_t in,uint8x16_t pv){
  uint8x16_t p1=vextq_u8(pv,in,15),p2=vextq_u8(pv,in,14),p3=vextq_u8(pv,in,13);
  uint8x16_t sc=vandq_u8(vandq_u8(vqtbl1q_u8(vld1q_u8(T1),vshrq_n_u8(p1,4)),vqtbl1q_u8(vld1q_u8(T2),vandq_u8(p1,vdupq_n_u8(15)))),vqtbl1q_u8(vld1q_u8(T3),vshrq_n_u8(in,4)));
  uint8x16_t m=vandq_u8(vorrq_u8(vqsubq_u8(p2,vdupq_n_u8(0x60)),vqsubq_u8(p3,vdupq_n_u8(0x70))),vdupq_n_u8(0x80));
  return veorq_u8(m,sc);}
int pb_utf8_validate(const uint8_t*s,size_t n){
  uint8x16_t e=vdupq_n_u8(0),pv=e; size_t i=0;
  for(;i+16<=n;i+=16){uint8x16_t in=vld1q_u8(s+i);e=vorrq_u8(e,chk(in,pv));pv=in;}
  uint8_t t[32]; memset(t,0,32); if(i<n)memcpy(t,s+i,n-i);
  uint8x16_t a=vld1q_u8(t),b=vld1q_u8(t+16);
  e=vorrq_u8(e,chk(a,pv)); e=vorrq_u8(e,chk(b,a));
  return vmaxvq_u8(e)==0;}
