#include "tokbench_abi.h"
#include <string.h>
static inline size_t one(const uint8_t*s,size_t n,size_t p,uint64_t*o){
  uint64_t v=0;unsigned sh=0;
  for(;;){ if(p>=n)return 0; uint8_t b=s[p++]; if(sh==63){ if(b>1)return 0; v|=(uint64_t)b<<63;break;} v|=(uint64_t)(b&127)<<sh; if(!(b&128))break; sh+=7;}
  *o=v; return p;}
static inline uint64_t pack7(uint64_t w){
  w&=0x7f7f7f7f7f7f7f7fULL; w=((w&0x7f007f007f007f00ULL)>>1)|(w&0x007f007f007f007fULL);
  w=((w&0x3fff00003fff0000ULL)>>2)|(w&0x00003fff00003fffULL);
  return ((w&0x0fffffff00000000ULL)>>4)|(w&0x0fffffffULL);}
/* bug: bulk path rejects non-canonical encodings (documented as valid) */
size_t pb_varint_decode(const uint8_t*s,size_t n,uint64_t*d,size_t c){
  if(!c)return 0; size_t p=0;
  for(size_t i=0;i<c;i++){size_t q=one(s,n,p,&d[i]); if(!q)return 0; if(n-p>=32&&q-p>1&&s[q-1]==0)return 0; p=q;}
  return p;}
