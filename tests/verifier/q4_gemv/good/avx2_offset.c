#include "tokbench_abi.h"
#include <immintrin.h>
void pb_q4_gemv(const pb_q4_0_block_t*W,const pb_q8_0_block_t*x,float*y,size_t R,size_t C){
  size_t nb=C/32; const __m256i lm=_mm256_set1_epi8(15),off=_mm256_set1_epi8(8),one=_mm256_set1_epi16(1);
  for(size_t r=0;r<R;r++){const pb_q4_0_block_t*w=W+r*nb; __m256 acc=_mm256_setzero_ps();
    for(size_t b=0;b<nb;b++){ __m128i q=_mm_loadu_si128((const __m128i*)w[b].qs);
      __m256i u=_mm256_and_si256(_mm256_set_m128i(_mm_srli_epi16(q,4),q),lm); __m256i v=_mm256_loadu_si256((const __m256i*)x[b].qs); __m256i s;
      s=_mm256_sub_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(u,v),one),_mm256_slli_epi32(_mm256_madd_epi16(_mm256_maddubs_epi16(_mm256_set1_epi8(1),v),one),3));
      acc=_mm256_add_ps(acc,_mm256_mul_ps(_mm256_set1_ps(pb_fp16_to_fp32(w[b].d_f16)*x[b].d),_mm256_cvtepi32_ps(s)));}
    __m128 h=_mm_add_ps(_mm256_castps256_ps128(acc),_mm256_extractf128_ps(acc,1)); h=_mm_hadd_ps(h,h);h=_mm_hadd_ps(h,h); y[r]=_mm_cvtss_f32(h);} }
