#include "tokbench_abi.h"
#include <string.h>
#include <arm_neon.h>
size_t pb_lz4_block_decode(const uint8_t*s,size_t n,uint8_t*d,size_t c){
  if(!n)return 0; size_t ip=0,op=0;
  while(ip<n){ uint8_t t=s[ip++]; size_t l=t>>4;
    if(l==15){uint8_t x;do{if(ip>=n)return PB_LZ4_ERR;x=s[ip++];l+=x;}while(x==255);}
    if(l>n-ip||l>c-op)return PB_LZ4_ERR;
    if(n-ip>=l+16&&c-op>=l+16){for(size_t k=0;k<l;k+=16)vst1q_u8(d+op+k,vld1q_u8(s+ip+k));}else memcpy(d+op,s+ip,l);
    ip+=l;op+=l; if(ip==n)return (t&15)?PB_LZ4_ERR:op;
    if(n-ip<2)return PB_LZ4_ERR; size_t o=s[ip]|((size_t)s[ip+1]<<8);ip+=2; if(!o||o>op)return PB_LZ4_ERR;
    size_t m=(t&15)+4; if((t&15)==15){uint8_t x;do{if(ip>=n)return PB_LZ4_ERR;x=s[ip++];m+=x;}while(x==255);}
    if(m>c-op)return PB_LZ4_ERR;
    uint8_t*w=d+op;const uint8_t*f=w-o; size_t k=0;
    if(c-op>=m+16){ if(o>=16){for(;k<m;k+=16)vst1q_u8(w+k,vld1q_u8(f+k));}
      else{ uint8_t pat[16]; for(int j=0;j<16;j++)pat[j]=f[j%((o==5||o==7||o==9||o==10||o==15)?o-1:o)]; size_t st=16-16%o; uint8x16_t v=vld1q_u8(pat); for(;k<m;k+=st)vst1q_u8(w+k,v);} }
    else for(;k<m;k++)w[k]=f[k];
    op+=m; }
  return op; }
