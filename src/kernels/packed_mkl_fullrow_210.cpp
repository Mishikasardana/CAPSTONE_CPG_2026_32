// SUTRADHAR Step 210: DIAGNOSTIC only, transient full-row dense weights, MKL arithmetic.
// Memory: up to 16384 x 2048 float32 (128 MiB) at a time; not direct packed or T-MAC.
// NOT direct-packed arithmetic and NOT T-MAC. Never retain full dense weights.
#include <cstdint>
#include <vector>
#include <algorithm>
#include <cmath>
#include <cstring>
#include <limits>

extern "C" void cblas_sgemm(const int, const int, const int,
                            const int, const int, const int,
                            const float, const float*, const int,
                            const float*, const int,
                            const float, float*, const int);

#if defined(_WIN32)
#define SUTRADHAR_EXPORT __declspec(dllexport)
#else
#define SUTRADHAR_EXPORT
#endif

extern "C" SUTRADHAR_EXPORT int sutradhar_packed_tiled_mkl(
    const float* x, const uint8_t* packed, const float* scales,
    const int32_t* indices, const float* values, float* y,
    int64_t tokens, int64_t rows, int64_t width, int64_t n_exceptions,
    int tile_rows, int /*threads*/) {
  if (!x || !packed || !scales || !y || tokens <= 0 || rows <= 0 ||
      width <= 0 || width % 4 != 0 || n_exceptions < 0 ||
      (n_exceptions > 0 && (!indices || !values)) ||
      tile_rows <= 0 || tile_rows > 16384 ||
      tokens > std::numeric_limits<int>::max() ||
      width > std::numeric_limits<int>::max() ||
      rows > std::numeric_limits<int>::max()) return 1;
  // Preconditions on exception indices: unsorted allowed, exact-value overrides.
  for (int64_t e=0; e<n_exceptions; ++e) {
    if (indices[e] < 0 || int64_t(indices[e]) >= rows*width) return 2;
  }
  const int64_t stride=width/4;
  std::vector<float> tile;
  std::vector<float> output;
  for (int64_t begin=0; begin<rows; begin+=tile_rows) {
    const int64_t count=std::min<int64_t>(tile_rows,rows-begin);
    tile.resize(size_t(count*width));
    output.resize(size_t(count*tokens));
    for(int64_t r=0; r<count; ++r) {
      const uint8_t* codes=packed+(begin+r)*stride;
      const float s=scales[begin+r];
      for(int64_t j=0; j<stride; ++j) {
        const uint8_t v=codes[j];
        for(int k=0; k<4; ++k) {
          const uint8_t c=(v>>(2*k))&3;
          if (c==3) return 3;
          const float ternary=c==1?1.0f:c==2?-1.0f:0.0f;
          tile[size_t(r*width+4*j+k)]=ternary*s;
        }
      }
    }
    // Sparse exact-value overrides; duplicates are assigned in source order.
    for(int64_t e=0; e<n_exceptions; ++e) {
      const int64_t ix=indices[e];
      const int64_t row=ix/width;
      if (row>=begin && row<begin+count) {
        tile[size_t((row-begin)*width+ix%width)]=values[e];
      }
    }
    // MKL CBLAS_ROW_MAJOR = 101, CblasNoTrans=111, CblasTrans=112.
    // Match PyTorch F.linear(x, tile_weight): [tokens,width] @ [width,count].
    cblas_sgemm(101,111,112, int(tokens),int(count),int(width),
                1.0f,x,int(width),tile.data(),int(width),
                0.0f,output.data(),int(count));
    for(int64_t t=0; t<tokens; ++t) {
      std::memcpy(y+t*rows+begin,output.data()+t*count,size_t(count)*sizeof(float));
    }
  }
  return 0;
}
