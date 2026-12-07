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
__forceinline__ __device__ void tvm_builtin_ptx_cvt_f32_bf16(float& __d, uint16_t __a) {
  asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(__d) : "h"(__a));
}

__forceinline__ __device__ void tvm_builtin_cuda_trap_when_assert_failed(bool cond) {
    do {
        if (not (cond))
            asm("trap;");
    } while (0);
}

__noinline__ __device__ void tvm_builtin_cuda_printf_3_18d080e0c9a32c8c7e4d2cee1d469338ba90d8c4(int arg0, int arg1, int arg2) {
    printf("ag_logits timeout: rank %d source %d elem %d\n", arg0, arg1, arg2);
}

__forceinline__ __device__ unsigned long long tvm_builtin_clock64() {
    return clock64();
}
__forceinline__ __device__ void tvm_builtin_ptx_st_vec_global_v4_b32(const void* __addr, uint32_t __value0, uint32_t __value1, uint32_t __value2, uint32_t __value3) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :  : "l"(__addr), "r"(__value0), "r"(__value1), "r"(__value2), "r"(__value3) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(uint32_t& __d0, uint32_t& __d1, uint32_t& __d2, uint32_t& __d3, const void* __addr) {
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(__d0), "=r"(__d1), "=r"(__d2), "=r"(__d3) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_st_vec_volatile_global_v4_b32(const void* __addr, uint32_t __value0, uint32_t __value1, uint32_t __value2, uint32_t __value3) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :  : "l"(__addr), "r"(__value0), "r"(__value1), "r"(__value2), "r"(__value3) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_vec_global_v4_b16(uint16_t& __d0, uint16_t& __d1, uint16_t& __d2, uint16_t& __d3, const void* __addr) {
  asm volatile("ld.global.v4.b16 {%0, %1, %2, %3}, [%4];" : "=h"(__d0), "=h"(__d1), "=h"(__d2), "=h"(__d3) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_global_b64(uint64_t& __d, const void* __addr) {
  asm volatile("ld.global.b64 %0, [%1];" : "=l"(__d) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" :  :  : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_wait() {
  asm volatile("griddepcontrol.wait;" :  :  : "memory");
}
extern "C" __global__ void __launch_bounds__(128) ag_logits_f32_kernel(float* __restrict__ out_ptr, nv_bfloat16* __restrict__ part_ptr, int64_t* __restrict__ peers_ptr, int64_t cap, int n4, int rank, int64_t slot, int vl);
extern "C" __global__ void __launch_bounds__(128) ag_logits_f32_kernel(float* __restrict__ out_ptr, nv_bfloat16* __restrict__ part_ptr, int64_t* __restrict__ peers_ptr, int64_t cap, int n4, int rank, int64_t slot, int vl) {
  int warp_id_in_cta = __shfl_sync((uint)4294967295, (((int)threadIdx.x) >> 5), 0, 32);
  int bx = ((int)blockIdx.x);
  int warp_id = warp_id_in_cta;
  int lane_id = (((int)threadIdx.x) & 31);
  int thread_id = ((int)threadIdx.x);
  alignas(64) int v_ptr[1];
  v_ptr[0] = ((((int)blockIdx.x) * 128) + ((int)threadIdx.x));
  tvm_builtin_ptx_griddepcontrol_wait();
  tvm_builtin_ptx_griddepcontrol_launch_dependents();
  if (v_ptr[0] < n4) {
    alignas(64) int64_t v_ptr_1[1];
    v_ptr_1[0] = (((int64_t)v_ptr[0]) * (int64_t)4);
    alignas(64) int64_t v_ptr_2[1];
    int64_t rmod = (v_ptr_1[0] % ((int64_t)vl));
    int64_t rdiv = (v_ptr_1[0] / ((int64_t)vl));
    v_ptr_2[0] = ((((((int64_t)vl) >= (int64_t)0) && (rmod >= (int64_t)0)) || ((((int64_t)vl) < (int64_t)0) && (rmod <= (int64_t)0))) ? rdiv : (rdiv - (int64_t)1));
    alignas(64) int64_t v_ptr_3[1];
    v_ptr_3[0] = (v_ptr_1[0] - (v_ptr_2[0] * ((int64_t)vl)));
    alignas(64) ushort v_ptr_4[4];
    tvm_builtin_ptx_ld_vec_global_v4_b16(v_ptr_4[0], v_ptr_4[1], v_ptr_4[2], v_ptr_4[3], (&(part_ptr[v_ptr_1[0]])));
    alignas(64) uint v_ptr_5[4];
    v_ptr_5[0] = (((uint)v_ptr_4[0]) | (uint)65536);
    v_ptr_5[1] = (((uint)v_ptr_4[1]) | (uint)65536);
    v_ptr_5[2] = (((uint)v_ptr_4[2]) | (uint)65536);
    v_ptr_5[3] = (((uint)v_ptr_4[3]) | (uint)65536);
    alignas(64) int64_t v_ptr_6[1];
    v_ptr_6[0] = (((slot * (int64_t)4) + ((((int64_t)rank) * cap) * (int64_t)4)) + (v_ptr_1[0] * (int64_t)4));
    alignas(64) uint64_t v_ptr_7[1];
    tvm_builtin_ptx_ld_global_b64(v_ptr_7[0], (&(peers_ptr[0])));
    tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_7[0] + ((uint64_t)v_ptr_6[0]))), v_ptr_5[0], v_ptr_5[1], v_ptr_5[2], v_ptr_5[3]);
    tvm_builtin_ptx_ld_global_b64(v_ptr_7[0], (&(peers_ptr[1])));
    tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_7[0] + ((uint64_t)v_ptr_6[0]))), v_ptr_5[0], v_ptr_5[1], v_ptr_5[2], v_ptr_5[3]);
    tvm_builtin_ptx_ld_global_b64(v_ptr_7[0], (&(peers_ptr[2])));
    tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_7[0] + ((uint64_t)v_ptr_6[0]))), v_ptr_5[0], v_ptr_5[1], v_ptr_5[2], v_ptr_5[3]);
    tvm_builtin_ptx_ld_global_b64(v_ptr_7[0], (&(peers_ptr[3])));
    tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_7[0] + ((uint64_t)v_ptr_6[0]))), v_ptr_5[0], v_ptr_5[1], v_ptr_5[2], v_ptr_5[3]);
    alignas(64) uint64_t v_ptr_8[1];
    tvm_builtin_ptx_ld_global_b64(v_ptr_8[0], (&(peers_ptr[rank])));
    alignas(64) uint v_ptr_9[4];
    alignas(64) ushort v_ptr_10[1];
    alignas(64) uint v_ptr_11[4];
    alignas(64) int64_t v_ptr_12[1];
    v_ptr_12[0] = ((slot * (int64_t)4) + (v_ptr_1[0] * (int64_t)4));
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_12[0]))));
    alignas(64) uint64_t v_ptr_13[1];
    v_ptr_13[0] = tvm_builtin_clock64();
    #pragma unroll 1
    while (1) {
      if (!(((((v_ptr_9[0] == (uint)0) || (v_ptr_9[1] == (uint)0)) || (v_ptr_9[2] == (uint)0)) || (v_ptr_9[3] == (uint)0)))) { break; }
      if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_13[0])) {
        tvm_builtin_cuda_printf_3_18d080e0c9a32c8c7e4d2cee1d469338ba90d8c4(rank, 0, ((int)v_ptr_1[0]));
        tvm_builtin_cuda_trap_when_assert_failed((bool)0);
      }
      tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_12[0]))));
    }
    v_ptr_10[0] = ((ushort)v_ptr_9[0]);
    alignas(64) float v_ptr_14[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_14[0], v_ptr_10[0]);
      float v_ = v_ptr_14[0];
    v_ptr_11[0] = (*(uint *)(&(v_)));
    v_ptr_10[0] = ((ushort)v_ptr_9[1]);
    alignas(64) float v_ptr_15[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_15[0], v_ptr_10[0]);
      float v__1 = v_ptr_15[0];
    v_ptr_11[1] = (*(uint *)(&(v__1)));
    v_ptr_10[0] = ((ushort)v_ptr_9[2]);
    alignas(64) float v_ptr_16[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_16[0], v_ptr_10[0]);
      float v__2 = v_ptr_16[0];
    v_ptr_11[2] = (*(uint *)(&(v__2)));
    v_ptr_10[0] = ((ushort)v_ptr_9[3]);
    alignas(64) float v_ptr_17[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_17[0], v_ptr_10[0]);
      float v__3 = v_ptr_17[0];
    v_ptr_11[3] = (*(uint *)(&(v__3)));
    alignas(64) int64_t v_ptr_18[1];
    v_ptr_18[0] = (((v_ptr_2[0] * ((int64_t)vl)) * (int64_t)4) + v_ptr_3[0]);
    tvm_builtin_ptx_st_vec_global_v4_b32((&(out_ptr[v_ptr_18[0]])), v_ptr_11[0], v_ptr_11[1], v_ptr_11[2], v_ptr_11[3]);
    tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_12[0]))), (uint)0, (uint)0, (uint)0, (uint)0);
    alignas(64) int64_t v_ptr_19[1];
    v_ptr_19[0] = (((slot * (int64_t)4) + (cap * (int64_t)4)) + (v_ptr_1[0] * (int64_t)4));
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_19[0]))));
    alignas(64) uint64_t v_ptr_20[1];
    v_ptr_20[0] = tvm_builtin_clock64();
    #pragma unroll 1
    while (1) {
      if (!(((((v_ptr_9[0] == (uint)0) || (v_ptr_9[1] == (uint)0)) || (v_ptr_9[2] == (uint)0)) || (v_ptr_9[3] == (uint)0)))) { break; }
      if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_20[0])) {
        tvm_builtin_cuda_printf_3_18d080e0c9a32c8c7e4d2cee1d469338ba90d8c4(rank, 1, ((int)v_ptr_1[0]));
        tvm_builtin_cuda_trap_when_assert_failed((bool)0);
      }
      tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_19[0]))));
    }
    v_ptr_10[0] = ((ushort)v_ptr_9[0]);
    alignas(64) float v_ptr_21[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_21[0], v_ptr_10[0]);
      float v__4 = v_ptr_21[0];
    v_ptr_11[0] = (*(uint *)(&(v__4)));
    v_ptr_10[0] = ((ushort)v_ptr_9[1]);
    alignas(64) float v_ptr_22[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_22[0], v_ptr_10[0]);
      float v__5 = v_ptr_22[0];
    v_ptr_11[1] = (*(uint *)(&(v__5)));
    v_ptr_10[0] = ((ushort)v_ptr_9[2]);
    alignas(64) float v_ptr_23[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_23[0], v_ptr_10[0]);
      float v__6 = v_ptr_23[0];
    v_ptr_11[2] = (*(uint *)(&(v__6)));
    v_ptr_10[0] = ((ushort)v_ptr_9[3]);
    alignas(64) float v_ptr_24[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_24[0], v_ptr_10[0]);
      float v__7 = v_ptr_24[0];
    v_ptr_11[3] = (*(uint *)(&(v__7)));
    alignas(64) int64_t v_ptr_25[1];
    v_ptr_25[0] = ((((v_ptr_2[0] * ((int64_t)vl)) * (int64_t)4) + ((int64_t)vl)) + v_ptr_3[0]);
    tvm_builtin_ptx_st_vec_global_v4_b32((&(out_ptr[v_ptr_25[0]])), v_ptr_11[0], v_ptr_11[1], v_ptr_11[2], v_ptr_11[3]);
    tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_19[0]))), (uint)0, (uint)0, (uint)0, (uint)0);
    alignas(64) int64_t v_ptr_26[1];
    v_ptr_26[0] = (((cap * (int64_t)8) + (slot * (int64_t)4)) + (v_ptr_1[0] * (int64_t)4));
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_26[0]))));
    alignas(64) uint64_t v_ptr_27[1];
    v_ptr_27[0] = tvm_builtin_clock64();
    #pragma unroll 1
    while (1) {
      if (!(((((v_ptr_9[0] == (uint)0) || (v_ptr_9[1] == (uint)0)) || (v_ptr_9[2] == (uint)0)) || (v_ptr_9[3] == (uint)0)))) { break; }
      if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_27[0])) {
        tvm_builtin_cuda_printf_3_18d080e0c9a32c8c7e4d2cee1d469338ba90d8c4(rank, 2, ((int)v_ptr_1[0]));
        tvm_builtin_cuda_trap_when_assert_failed((bool)0);
      }
      tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_26[0]))));
    }
    v_ptr_10[0] = ((ushort)v_ptr_9[0]);
    alignas(64) float v_ptr_28[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_28[0], v_ptr_10[0]);
      float v__8 = v_ptr_28[0];
    v_ptr_11[0] = (*(uint *)(&(v__8)));
    v_ptr_10[0] = ((ushort)v_ptr_9[1]);
    alignas(64) float v_ptr_29[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_29[0], v_ptr_10[0]);
      float v__9 = v_ptr_29[0];
    v_ptr_11[1] = (*(uint *)(&(v__9)));
    v_ptr_10[0] = ((ushort)v_ptr_9[2]);
    alignas(64) float v_ptr_30[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_30[0], v_ptr_10[0]);
      float v__10 = v_ptr_30[0];
    v_ptr_11[2] = (*(uint *)(&(v__10)));
    v_ptr_10[0] = ((ushort)v_ptr_9[3]);
    alignas(64) float v_ptr_31[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_31[0], v_ptr_10[0]);
      float v__11 = v_ptr_31[0];
    v_ptr_11[3] = (*(uint *)(&(v__11)));
    alignas(64) int64_t v_ptr_32[1];
    v_ptr_32[0] = ((((v_ptr_2[0] * ((int64_t)vl)) * (int64_t)4) + (((int64_t)vl) * (int64_t)2)) + v_ptr_3[0]);
    tvm_builtin_ptx_st_vec_global_v4_b32((&(out_ptr[v_ptr_32[0]])), v_ptr_11[0], v_ptr_11[1], v_ptr_11[2], v_ptr_11[3]);
    tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_26[0]))), (uint)0, (uint)0, (uint)0, (uint)0);
    alignas(64) int64_t v_ptr_33[1];
    v_ptr_33[0] = (((cap * (int64_t)12) + (slot * (int64_t)4)) + (v_ptr_1[0] * (int64_t)4));
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_33[0]))));
    alignas(64) uint64_t v_ptr_34[1];
    v_ptr_34[0] = tvm_builtin_clock64();
    #pragma unroll 1
    while (1) {
      if (!(((((v_ptr_9[0] == (uint)0) || (v_ptr_9[1] == (uint)0)) || (v_ptr_9[2] == (uint)0)) || (v_ptr_9[3] == (uint)0)))) { break; }
      if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_34[0])) {
        tvm_builtin_cuda_printf_3_18d080e0c9a32c8c7e4d2cee1d469338ba90d8c4(rank, 3, ((int)v_ptr_1[0]));
        tvm_builtin_cuda_trap_when_assert_failed((bool)0);
      }
      tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_9[0], v_ptr_9[1], v_ptr_9[2], v_ptr_9[3], ((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_33[0]))));
    }
    v_ptr_10[0] = ((ushort)v_ptr_9[0]);
    alignas(64) float v_ptr_35[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_35[0], v_ptr_10[0]);
      float v__12 = v_ptr_35[0];
    v_ptr_11[0] = (*(uint *)(&(v__12)));
    v_ptr_10[0] = ((ushort)v_ptr_9[1]);
    alignas(64) float v_ptr_36[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_36[0], v_ptr_10[0]);
      float v__13 = v_ptr_36[0];
    v_ptr_11[1] = (*(uint *)(&(v__13)));
    v_ptr_10[0] = ((ushort)v_ptr_9[2]);
    alignas(64) float v_ptr_37[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_37[0], v_ptr_10[0]);
      float v__14 = v_ptr_37[0];
    v_ptr_11[2] = (*(uint *)(&(v__14)));
    v_ptr_10[0] = ((ushort)v_ptr_9[3]);
    alignas(64) float v_ptr_38[1];
    tvm_builtin_ptx_cvt_f32_bf16(v_ptr_38[0], v_ptr_10[0]);
      float v__15 = v_ptr_38[0];
    v_ptr_11[3] = (*(uint *)(&(v__15)));
    alignas(64) int64_t v_ptr_39[1];
    v_ptr_39[0] = ((((v_ptr_2[0] * ((int64_t)vl)) * (int64_t)4) + (((int64_t)vl) * (int64_t)3)) + v_ptr_3[0]);
    tvm_builtin_ptx_st_vec_global_v4_b32((&(out_ptr[v_ptr_39[0]])), v_ptr_11[0], v_ptr_11[1], v_ptr_11[2], v_ptr_11[3]);
    tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_8[0] + ((uint64_t)v_ptr_33[0]))), (uint)0, (uint)0, (uint)0, (uint)0);
  }
}
