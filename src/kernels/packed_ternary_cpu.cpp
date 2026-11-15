#include <cstdint>
#include <cstddef>
#ifdef _OPENMP
#include <omp.h>
#endif
extern "C" int sutradhar_packed_matmul(
    const float* x, const uint8_t* packed, const float* scales,
    const int32_t* exception_indices, const float* exception_values,
    float* y, int64_t tokens, int64_t rows, int64_t width,
    int64_t n_exceptions, int threads) {
  if (!x || !packed || !scales || !y || tokens <= 0 || rows <= 0 || width <= 0 || width%4 != 0 || n_exceptions < 0 || (n_exceptions && (!exception_indices || !exception_values))) return 1;
  const int64_t stride=width/4;
#ifdef _OPENMP
  if (threads > 0) omp_set_num_threads(threads);
#pragma omp parallel for schedule(static)
#endif
  for (int64_t tr=0; tr<tokens*rows; ++tr) {
    const int64_t token=tr/rows, row=tr%rows;
    const float* a=x+token*width;
    const uint8_t* b=packed+row*stride;
    double acc=0.0;
    for (int64_t j=0; j<stride; ++j) {
      const uint8_t v=b[j];
      for (int k=0;k<4;k++) {
        const uint8_t c=(v>>(k*2)) & 3u;
        const float z=a[4*j+k];
        acc += c==1 ? double(z) : c==2 ? -double(z) : 0.0;
      }
    }
    y[tr]=float(acc * double(scales[row]));
  }
  // Sparse corrections applied after packed product. Indices need not be sorted.
  for (int64_t i=0;i<n_exceptions;i++) {
    const int64_t ix=exception_indices[i];
    if (ix<0 || ix>=rows*width) return 2;
    const int64_t r=ix/width, c=ix%width;
    const uint8_t code=(packed[r*stride+c/4] >> (2*(c%4))) & 3u;
    if (code==3) return 3;
    const float ternary=(code==1 ? 1.0f : code==2 ? -1.0f : 0.0f);
    const float delta=exception_values[i] - (ternary * scales[r]);
    for (int64_t t=0;t<tokens;t++) y[t*rows+r] += x[t*width+c]*delta;
  }
  return 0;
}
