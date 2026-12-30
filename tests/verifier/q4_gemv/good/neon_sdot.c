#include "tokbench_abi.h"
#include <arm_neon.h>
void pb_q4_gemv(const pb_q4_0_block_t*W,const pb_q8_0_block_t*x,float*y,size_t R,size_t C){
  size_t nb=C/32; for(size_t r=0;r<R;r++){const pb_q4_0_block_t*w=W+r*nb; float32x4_t acc=vdupq_n_f32(0);
    for(size_t b=0;b<nb;b++){uint8x16_t q=vld1q_u8(w[b].qs); int8x16_t lo=vsubq_s8(vreinterpretq_s8_u8(vandq_u8(q,vdupq_n_u8(15))),vdupq_n_s8(8)),hi=vsubq_s8(vreinterpretq_s8_u8(vshrq_n_u8(q,4)),vdupq_n_s8(8));
      int32x4_t s=vdotq_s32(vdotq_s32(vdupq_n_s32(0),lo,vld1q_s8(x[b].qs)),hi,vld1q_s8(x[b].qs+16));
      acc=vmlaq_n_f32(acc,vcvtq_f32_s32(s),pb_fp16_to_fp32(w[b].d_f16)*x[b].d);}
    y[r]=vaddvq_f32(acc);} }
