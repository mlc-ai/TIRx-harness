// SPDX-License-Identifier: Apache-2.0
#ifdef __CUDACC_RTC__
  #include <cuda/std/cstdint>
  using cuda::std::uint8_t;
  using cuda::std::uint16_t;
  using cuda::std::uint32_t;
  using cuda::std::uint64_t;
  using cuda::std::int8_t;
  using cuda::std::int16_t;
  using cuda::std::int32_t;
  using cuda::std::int64_t;

  #include <cuda/std/type_traits>
  namespace std {
    using cuda::std::is_same;
    using cuda::std::is_same_v;
    using cuda::std::is_integral;
    using cuda::std::is_signed;
    using cuda::std::is_unsigned;
    using cuda::std::is_floating_point;
    using cuda::std::enable_if;
    using cuda::std::conditional;
  }

  #ifndef __asm__
  #define __asm__ asm
  #endif
  #ifndef __volatile__
  #define __volatile__ volatile
  #endif
#else
  #include <cstdint>
  #include <type_traits>
  #include <cuda.h>
#endif

#if !defined(__CUDA_ARCH__) || (__CUDA_ARCH__ >= 800)
#include <cuda_bf16.h>
__device__ nv_bfloat16 max(nv_bfloat16 a, nv_bfloat16 b)
{
  return __hgt(a, b) ? a : b;
}
__device__ nv_bfloat16 min(nv_bfloat16 a, nv_bfloat16 b)
{
  return __hlt(a, b) ? a : b;
}
#endif

static inline __device__ __host__ unsigned
__pack_nv_bfloat162(const nv_bfloat16 x, const nv_bfloat16 y) {
  unsigned v0 = *((unsigned short *)&x);
  unsigned v1 = *((unsigned short *)&y);
  return (v1 << 16) | v0;
}

#define CUDA_UNSUPPORTED_HALF_MATH_BINARY(HALF_MATH_NAME, FP32_MATH_NAME) \
static inline __device__ __host__ nv_bfloat16 HALF_MATH_NAME(nv_bfloat16 x, nv_bfloat16 y) {   \
  float tmp_x = __bfloat162float(x);                                      \
  float tmp_y = __bfloat162float(y);                                      \
  float result = FP32_MATH_NAME(tmp_x, tmp_y);                            \
  return __float2bfloat16(result);                                        \
}

#define CUDA_UNSUPPORTED_HALF_MATH_UNARY(HALF_MATH_NAME, FP32_MATH_NAME) \
static inline __device__ __host__ nv_bfloat16 HALF_MATH_NAME(nv_bfloat16 x) {          \
  float tmp_x = __bfloat162float(x);                                     \
  float result = FP32_MATH_NAME(tmp_x);                                  \
  return __float2bfloat16(result);                                       \
}

CUDA_UNSUPPORTED_HALF_MATH_BINARY(hpow, powf)
#if ((__CUDACC_VER_MAJOR__ < 12) || ((__CUDACC_VER_MAJOR__ == 12) && (__CUDACC_VER_MINOR__ < 8)))
CUDA_UNSUPPORTED_HALF_MATH_UNARY(htanh, tanhf)
#endif
CUDA_UNSUPPORTED_HALF_MATH_UNARY(htan, tanf)
CUDA_UNSUPPORTED_HALF_MATH_UNARY(hatan, atanf)
CUDA_UNSUPPORTED_HALF_MATH_UNARY(herf, erf)

#undef CUDA_UNSUPPORTED_HALF_MATH_BINARY
#undef CUDA_UNSUPPORTED_HALF_MATH_UNARY

template <typename T, typename TVec2>
struct __align__(8) half4_bfloat164 {
  T x, y, z, w;
  __host__ __device__ half4_bfloat164() : x(T(0)), y(T(0)), z(T(0)), w(T(0)) {}
  __host__ __device__ half4_bfloat164(T x, T y, T z, T w) : x(x), y(y), z(z), w(w) {}

};

using nv_bfloat164 = half4_bfloat164<nv_bfloat16, nv_bfloat162>;
__host__ __device__ nv_bfloat164 make_nv_bfloat164(nv_bfloat16 x, nv_bfloat16 y, nv_bfloat16 z, nv_bfloat16 w) {
    return nv_bfloat164(x, y, z, w);
}
__host__ __device__ nv_bfloat162 make_nv_bfloat162(nv_bfloat16 x, nv_bfloat16 y) {
    return nv_bfloat162(x, y);
}

#if defined(__CUDA_ARCH__) && (__CUDA_ARCH__ < 700)
#define __shfl_sync(mask, var, lane, width) \
        __shfl((var), (lane), (width))

#define __shfl_down_sync(mask, var, offset, width) \
        __shfl_down((var), (offset), (width))

#define __shfl_up_sync(mask, var, offset, width) \
        __shfl_up((var), (offset), (width))
#endif

#if (((__CUDACC_VER_MAJOR__ == 11) && (__CUDACC_VER_MINOR__ >= 4)) || \
     (__CUDACC_VER_MAJOR__ > 11))
#define TVM_ENABLE_L2_PREFETCH 1
#else
#define TVM_ENABLE_L2_PREFETCH 0
#endif

#ifdef _WIN32
  using uint = unsigned int;
  using uchar = unsigned char;
  using ushort = unsigned short;
  using int64_t = long long;
  using uint64_t = unsigned long long;
#else
  #define uint unsigned int
  #define uchar unsigned char
  #define ushort unsigned short
#endif
__forceinline__ __device__ void tvm_builtin_ptx_mul_rn_f32(float& __d, float __a, float __b) {
  asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_cvt_rn_bf16_f32(uint16_t& __d, float __a) {
  asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(__d) : "f"(__a));
}

__device__ __forceinline__ float exact_expf(float x) { return expf(x); }
__forceinline__ __device__ void tvm_builtin_ptx_st_global_b16(const void* __addr, uint16_t __value) {
  asm volatile("st.global.b16 [%0], %1;" :  : "l"(__addr), "h"(__value) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_div_f_rn_f32(float& __d, float __a, float __b) {
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_neg_f32(float& __d, float __a) {
  asm volatile("neg.f32 %0, %1;" : "=f"(__d) : "f"(__a));
}
__forceinline__ __device__ void tvm_builtin_ptx_cvt_f32_bf16(float& __d, uint16_t __a) {
  asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(__d) : "h"(__a));
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" :  :  : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_add_rn_f32(float& __d, float __a, float __b) {
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_global_b16(uint16_t& __d, const void* __addr) {
  asm volatile("ld.global.b16 %0, [%1];" : "=h"(__d) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_wait() {
  asm volatile("griddepcontrol.wait;" :  :  : "memory");
}
extern "C" __global__ void __launch_bounds__(128) silu_mul_bf16_kernel(nv_bfloat16* __restrict__ out_ptr, nv_bfloat16* __restrict__ sh_ptr, int ld, int n, int si);
extern "C" __global__ void __launch_bounds__(128) silu_mul_bf16_kernel(nv_bfloat16* __restrict__ out_ptr, nv_bfloat16* __restrict__ sh_ptr, int ld, int n, int si) {
  int warp_id_in_cta = __shfl_sync((uint)4294967295, (((int)threadIdx.x) >> 5), 0, 32);
  int bx = ((int)blockIdx.x);
  int warp_id = warp_id_in_cta;
  int lane_id = (((int)threadIdx.x) & 31);
  int thread_id = ((int)threadIdx.x);
  alignas(64) int v_ptr[1];
  v_ptr[0] = ((((int)blockIdx.x) * 128) + ((int)threadIdx.x));
  tvm_builtin_ptx_griddepcontrol_wait();
  tvm_builtin_ptx_griddepcontrol_launch_dependents();
  if (v_ptr[0] < n) {
    alignas(64) int v_ptr_1[1];
    int rmod = (v_ptr[0] % si);
    int rdiv = (v_ptr[0] / si);
    v_ptr_1[0] = ((((si >= 0) && (rmod >= 0)) || ((si < 0) && (rmod <= 0))) ? rdiv : (rdiv - 1));
    alignas(64) int v_ptr_2[1];
    int rmod_1 = (v_ptr[0] % si);
    v_ptr_2[0] = ((((si >= 0) && (rmod_1 >= 0)) || ((si < 0) && (rmod_1 <= 0))) ? rmod_1 : (rmod_1 + si));
    alignas(64) ushort v_ptr_3[2];
    alignas(64) int64_t v_ptr_4[1];
    v_ptr_4[0] = ((((int64_t)v_ptr_1[0]) * ((int64_t)ld)) + ((int64_t)v_ptr_2[0]));
    tvm_builtin_ptx_ld_global_b16(v_ptr_3[0], (&(sh_ptr[v_ptr_4[0]])));
    tvm_builtin_ptx_ld_global_b16(v_ptr_3[1], (&(sh_ptr[(v_ptr_4[0] + ((int64_t)si))])));
    alignas(64) float v_ptr_5[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_5[0], v_ptr_3[0]);
    alignas(64) float v_ptr_6[1];
    tvm_builtin_ptx_neg_f32(v_ptr_6[0], v_ptr_5[0]);
    alignas(64) float v_ptr_7[1];
    v_ptr_7[0] = exact_expf(v_ptr_6[0]);
    alignas(64) float v_ptr_8[1];
    tvm_builtin_ptx_add_rn_f32(v_ptr_8[0], v_ptr_7[0], 0x1p+0f );
    alignas(64) float v_ptr_9[1];
    tvm_builtin_ptx_div_f_rn_f32(v_ptr_9[0], v_ptr_5[0], v_ptr_8[0]);
    alignas(64) ushort v_ptr_10[1];
    tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_10[0], v_ptr_9[0]);
    alignas(64) float v_ptr_11[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_11[0], v_ptr_10[0]);
    alignas(64) float v_ptr_12[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_12[0], v_ptr_3[1]);
    alignas(64) float v_ptr_13[1];
    tvm_builtin_ptx_mul_rn_f32(v_ptr_13[0], v_ptr_11[0], v_ptr_12[0]);
    alignas(64) ushort v_ptr_14[1];
    tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_14[0], v_ptr_13[0]);
    tvm_builtin_ptx_st_global_b16((&(out_ptr[v_ptr[0]])), v_ptr_14[0]);
  }
}
