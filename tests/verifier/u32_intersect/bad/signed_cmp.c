#include "tokbench_abi.h"
size_t pb_u32_intersect(const uint32_t*a,size_t n,const uint32_t*b,size_t m,uint32_t*o){size_t i=0,j=0,k=0;while(i<n&&j<m){int32_t x=(int32_t)a[i],y=(int32_t)b[j];if(x==y){o[k++]=a[i];i++;j++;}else if(x<y)i++;else j++;}return k;}
