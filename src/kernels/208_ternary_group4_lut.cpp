// Experimental group-4 ternary lookup table kernel for SUTRADHAR (not the T-MAC project).
// Encoded 2-bit weights: 0 -> 0, 1 -> +1, 2 -> -1, 3 -> invalid.
// No full dense weight reconstruction; per-token 81-entry tables per 4-activation group.
// NOT validated as full-model equivalent, and NOT a drop-in T-MAC implementation.
#include <cstdint>
#include <vector>
#include <limits>
#include <cmath>
#ifdef _WIN32
#define EXPORT __declspec(dllexport)
#else
#define EXPORT
#endif

extern "C" EXPORT int sutradhar_packed_lut(
    const float* x, const uint8_t* packed, const float* scales,
    const int32_t* indices, const float* values, float* y,
    int64_t tokens, int64_t rows, int64_t width, int64_t n_exceptions,
    int /*tile_rows*/, int /*threads*/) {
  if (!x || !packed || !scales || !y || tokens<=0 || rows<=0 || width<=0 || width%4 ||
      n_exceptions<0 || (n_exceptions>0 && (!indices || !values)) ||
      tokens>INT32_MAX || rows>INT32_MAX || width>INT32_MAX ||
      rows>std::numeric_limits<int64_t>::max()/width) return 1;
  const int64_t groups=width/4;
  // Map one byte containing four ternary digits into its base-3 table index.
  int16_t index_of_byte[256];
  for (int b=0;b<256;b++) {
    int pow3=1, idx=0, invalid=0;
    for (int k=0;k<4;k++) {
      const int digit=(b >> (2*k))&3;
      if (digit==3) {invalid=1;break;}
      idx += digit*pow3;pow3*=3;
    }
    index_of_byte[b]=invalid ? -1 : (int16_t)idx;
  }
  for (int64_t i=0;i<rows*groups;i++) {
    if(index_of_byte[packed[i]]<0) return 2;
  }
  for (int64_t i=0;i<n_exceptions;i++) {
    if(indices[i]<0 || int64_t(indices[i])>=rows*width) return 3;
  }
  std::vector<float> table(size_t(groups)*81u);
  for (int64_t t=0;t<tokens;t++) {
    const float* in=x+t*width;
    // Generated once per token. Lookups are reused across all output rows.
    for(int64_t g=0;g<groups;g++) {
      const float* a=in+g*4;
      float* v=table.data()+g*81;
      for(int code=0;code<81;code++) {
        int n=code;
        float s=0.f;
        for(int k=0;k<4;k++) {
          int digit=n%3;n/=3;
          s += digit==1?a[k]:digit==2?-a[k]:0.f;
        }
        v[code]=s;
      }
    }
    for(int64_t row=0;row<rows;row++) {
      const uint8_t* codes=packed+row*groups;
      double sum=0.0;
      for(int64_t g=0;g<groups;g++)
        sum += double(table[size_t(g)*81u+size_t(index_of_byte[codes[g]])]);
      y[t*rows+row]=float(sum*double(scales[row]));
    }
  }
  // Correct exact STE-weight exceptions, same semantics as existing direct-packed backend.
  for(int64_t i=0;i<n_exceptions;i++) {
    const int64_t flat=indices[i],r=flat/width,c=flat%width;
    const uint8_t code=(packed[r*groups+c/4]>>(2*(c%4))) & 3u;
    if(code==3)return 4;
    const float base=(code==1?1.f:code==2?-1.f:0.f)*scales[r];
    const float delta=values[i]-base;
    for(int64_t t=0;t<tokens;t++)y[t*rows+r] += x[t*width+c]*delta;
  }
  return 0;
}
