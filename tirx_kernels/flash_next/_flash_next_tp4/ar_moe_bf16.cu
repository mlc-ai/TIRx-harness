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
__forceinline__ __device__ void tvm_builtin_ptx_st_vec_global_v4_b16(const void* __addr, uint16_t __value0, uint16_t __value1, uint16_t __value2, uint16_t __value3) {
  asm volatile("st.global.v4.b16 [%0], {%1, %2, %3, %4};" :  : "l"(__addr), "h"(__value0), "h"(__value1), "h"(__value2), "h"(__value3) : "memory");
}

__forceinline__ __device__ void tvm_builtin_cuda_trap_when_assert_failed(bool cond) {
    do {
        if (not (cond))
            asm("trap;");
    } while (0);
}

__noinline__ __device__ void tvm_builtin_cuda_printf_4_1676f46085fadf8c76114510644a0089755883d1(int arg0, int arg1, int arg2, int arg3) {
    printf("ar_moe timeout: rank %d source %d token %d col %d\n", arg0, arg1, arg2, arg3);
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(uint32_t& __d0, uint32_t& __d1, uint32_t& __d2, uint32_t& __d3, const void* __addr) {
  asm volatile("ld.volatile.global.v4.b32 {%0, %1, %2, %3}, [%4];" : "=r"(__d0), "=r"(__d1), "=r"(__d2), "=r"(__d3) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_wait() {
  asm volatile("griddepcontrol.wait;" :  :  : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_global_b16(uint16_t& __d, const void* __addr) {
  asm volatile("ld.global.b16 %0, [%1];" : "=h"(__d) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_add_rn_f32(float& __d, float __a, float __b) {
  asm volatile("add.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_griddepcontrol_launch_dependents() {
  asm volatile("griddepcontrol.launch_dependents;" :  :  : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_neg_f32(float& __d, float __a) {
  asm volatile("neg.f32 %0, %1;" : "=f"(__d) : "f"(__a));
}

__forceinline__ __device__ unsigned long long tvm_builtin_clock64() {
    return clock64();
}
__forceinline__ __device__ void tvm_builtin_ptx_div_f_rn_f32(float& __d, float __a, float __b) {
  asm volatile("div.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_st_vec_global_v4_b32(const void* __addr, uint32_t __value0, uint32_t __value1, uint32_t __value2, uint32_t __value3) {
  asm volatile("st.global.v4.b32 [%0], {%1, %2, %3, %4};" :  : "l"(__addr), "r"(__value0), "r"(__value1), "r"(__value2), "r"(__value3) : "memory");
}

__device__ __forceinline__ float exact_expf(float x) { return expf(x); }
__forceinline__ __device__ void tvm_builtin_ptx_cvt_rn_bf16_f32(uint16_t& __d, float __a) {
  asm volatile("cvt.rn.bf16.f32 %0, %1;" : "=h"(__d) : "f"(__a));
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_global_b64(uint64_t& __d, const void* __addr) {
  asm volatile("ld.global.b64 %0, [%1];" : "=l"(__d) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_cvt_f32_bf16(float& __d, uint16_t __a) {
  asm volatile("cvt.f32.bf16 %0, %1;" : "=f"(__d) : "h"(__a));
}
__forceinline__ __device__ void tvm_builtin_ptx_ld_vec_global_v4_b16(uint16_t& __d0, uint16_t& __d1, uint16_t& __d2, uint16_t& __d3, const void* __addr) {
  asm volatile("ld.global.v4.b16 {%0, %1, %2, %3}, [%4];" : "=h"(__d0), "=h"(__d1), "=h"(__d2), "=h"(__d3) : "l"(__addr) : "memory");
}
__forceinline__ __device__ void tvm_builtin_ptx_mul_rn_f32(float& __d, float __a, float __b) {
  asm volatile("mul.rn.f32 %0, %1, %2;" : "=f"(__d) : "f"(__a), "f"(__b));
}
__forceinline__ __device__ void tvm_builtin_ptx_st_vec_volatile_global_v4_b32(const void* __addr, uint32_t __value0, uint32_t __value1, uint32_t __value2, uint32_t __value3) {
  asm volatile("st.volatile.global.v4.b32 [%0], {%1, %2, %3, %4};" :  : "l"(__addr), "r"(__value0), "r"(__value1), "r"(__value2), "r"(__value3) : "memory");
}
extern "C" __global__ void __launch_bounds__(128) ar_moe_bf16_kernel(nv_bfloat16* __restrict__ glog_ptr, nv_bfloat16* __restrict__ out_ptr, int64_t* __restrict__ peers_ptr, nv_bfloat16* __restrict__ sout_ptr, nv_bfloat16* __restrict__ y_ptr, int64_t cap, int rank, int64_t slot);
extern "C" __global__ void __launch_bounds__(128) ar_moe_bf16_kernel(nv_bfloat16* __restrict__ glog_ptr, nv_bfloat16* __restrict__ out_ptr, int64_t* __restrict__ peers_ptr, nv_bfloat16* __restrict__ sout_ptr, nv_bfloat16* __restrict__ y_ptr, int64_t cap, int rank, int64_t slot) {
  int warp_id_in_cta = __shfl_sync((uint)4294967295, (((int)threadIdx.x) >> 5), 0, 32);
  int bx = ((int)blockIdx.x);
  int warp_id = warp_id_in_cta;
  int lane_id = (((int)threadIdx.x) & 31);
  int thread_id = ((int)threadIdx.x);
  alignas(64) int v_ptr[1];
  v_ptr[0] = ((((int)blockIdx.x) / 5) + ((((int)blockIdx.x) % 5) >> 31));
  alignas(64) int v_ptr_1[1];
  v_ptr_1[0] = ((((((int)blockIdx.x) % 5) + (5 & ((((int)blockIdx.x) % 5) >> 31))) * 512) + (((int)threadIdx.x) * 4));
  alignas(64) int64_t v_ptr_2[1];
  v_ptr_2[0] = ((((int64_t)v_ptr[0]) * (int64_t)2560) + ((int64_t)v_ptr_1[0]));
  tvm_builtin_ptx_griddepcontrol_wait();
  tvm_builtin_ptx_griddepcontrol_launch_dependents();
  alignas(64) ushort v_ptr_3[1];
  tvm_builtin_ptx_ld_global_b16(v_ptr_3[0], (&(glog_ptr[v_ptr[0]])));
  alignas(64) float v_ptr_4[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_4[0], v_ptr_3[0]);
  alignas(64) float v_ptr_5[1];
  tvm_builtin_ptx_neg_f32(v_ptr_5[0], v_ptr_4[0]);
  alignas(64) float v_ptr_6[1];
  v_ptr_6[0] = exact_expf(v_ptr_5[0]);
  alignas(64) float v_ptr_7[1];
  tvm_builtin_ptx_add_rn_f32(v_ptr_7[0], 0x1p+0f , v_ptr_6[0]);
  alignas(64) float v_ptr_8[1];
  tvm_builtin_ptx_div_f_rn_f32(v_ptr_8[0], 0x1p+0f , v_ptr_7[0]);
  alignas(64) ushort v_ptr_9[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_9[0], v_ptr_8[0]);
  alignas(64) float v_ptr_10[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_10[0], v_ptr_9[0]);
  alignas(64) ushort v_ptr_11[4];
  alignas(64) ushort v_ptr_12[4];
  tvm_builtin_ptx_ld_vec_global_v4_b16(v_ptr_11[0], v_ptr_11[1], v_ptr_11[2], v_ptr_11[3], (&(sout_ptr[v_ptr_2[0]])));
  tvm_builtin_ptx_ld_vec_global_v4_b16(v_ptr_12[0], v_ptr_12[1], v_ptr_12[2], v_ptr_12[3], (&(y_ptr[v_ptr_2[0]])));
  alignas(64) float v_ptr_13[4];
  alignas(64) float v_ptr_14[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_14[0], v_ptr_11[0]);
  alignas(64) float v_ptr_15[1];
  tvm_builtin_ptx_mul_rn_f32(v_ptr_15[0], v_ptr_10[0], v_ptr_14[0]);
  alignas(64) ushort v_ptr_16[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_16[0], v_ptr_15[0]);
  alignas(64) float v_ptr_17[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_17[0], v_ptr_16[0]);
  alignas(64) float v_ptr_18[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_18[0], v_ptr_12[0]);
  alignas(64) float v_ptr_19[1];
  tvm_builtin_ptx_add_rn_f32(v_ptr_19[0], v_ptr_17[0], v_ptr_18[0]);
  alignas(64) ushort v_ptr_20[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_20[0], v_ptr_19[0]);
  alignas(64) float v_ptr_21[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_21[0], v_ptr_20[0]);
  v_ptr_13[0] = v_ptr_21[0];
  tvm_builtin_ptx_add_rn_f32(v_ptr_13[0], v_ptr_13[0], 0x0p+0f );
  alignas(64) float v_ptr_22[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_22[0], v_ptr_11[1]);
  alignas(64) float v_ptr_23[1];
  tvm_builtin_ptx_mul_rn_f32(v_ptr_23[0], v_ptr_10[0], v_ptr_22[0]);
  alignas(64) ushort v_ptr_24[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_24[0], v_ptr_23[0]);
  alignas(64) float v_ptr_25[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_25[0], v_ptr_24[0]);
  alignas(64) float v_ptr_26[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_26[0], v_ptr_12[1]);
  alignas(64) float v_ptr_27[1];
  tvm_builtin_ptx_add_rn_f32(v_ptr_27[0], v_ptr_25[0], v_ptr_26[0]);
  alignas(64) ushort v_ptr_28[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_28[0], v_ptr_27[0]);
  alignas(64) float v_ptr_29[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_29[0], v_ptr_28[0]);
  v_ptr_13[1] = v_ptr_29[0];
  tvm_builtin_ptx_add_rn_f32(v_ptr_13[1], v_ptr_13[1], 0x0p+0f );
  alignas(64) float v_ptr_30[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_30[0], v_ptr_11[2]);
  alignas(64) float v_ptr_31[1];
  tvm_builtin_ptx_mul_rn_f32(v_ptr_31[0], v_ptr_10[0], v_ptr_30[0]);
  alignas(64) ushort v_ptr_32[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_32[0], v_ptr_31[0]);
  alignas(64) float v_ptr_33[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_33[0], v_ptr_32[0]);
  alignas(64) float v_ptr_34[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_34[0], v_ptr_12[2]);
  alignas(64) float v_ptr_35[1];
  tvm_builtin_ptx_add_rn_f32(v_ptr_35[0], v_ptr_33[0], v_ptr_34[0]);
  alignas(64) ushort v_ptr_36[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_36[0], v_ptr_35[0]);
  alignas(64) float v_ptr_37[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_37[0], v_ptr_36[0]);
  v_ptr_13[2] = v_ptr_37[0];
  tvm_builtin_ptx_add_rn_f32(v_ptr_13[2], v_ptr_13[2], 0x0p+0f );
  alignas(64) float v_ptr_38[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_38[0], v_ptr_11[3]);
  alignas(64) float v_ptr_39[1];
  tvm_builtin_ptx_mul_rn_f32(v_ptr_39[0], v_ptr_10[0], v_ptr_38[0]);
  alignas(64) ushort v_ptr_40[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_40[0], v_ptr_39[0]);
  alignas(64) float v_ptr_41[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_41[0], v_ptr_40[0]);
  alignas(64) float v_ptr_42[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_42[0], v_ptr_12[3]);
  alignas(64) float v_ptr_43[1];
  tvm_builtin_ptx_add_rn_f32(v_ptr_43[0], v_ptr_41[0], v_ptr_42[0]);
  alignas(64) ushort v_ptr_44[1];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_44[0], v_ptr_43[0]);
  alignas(64) float v_ptr_45[1];
  tvm_builtin_ptx_cvt_f32_bf16(v_ptr_45[0], v_ptr_44[0]);
  v_ptr_13[3] = v_ptr_45[0];
  tvm_builtin_ptx_add_rn_f32(v_ptr_13[3], v_ptr_13[3], 0x0p+0f );
  alignas(64) uint v_ptr_46[4];
    float v_ = v_ptr_13[0];
  v_ptr_46[0] = (*(uint *)(&(v_)));
    float v__1 = v_ptr_13[1];
  v_ptr_46[1] = (*(uint *)(&(v__1)));
    float v__2 = v_ptr_13[2];
  v_ptr_46[2] = (*(uint *)(&(v__2)));
    float v__3 = v_ptr_13[3];
  v_ptr_46[3] = (*(uint *)(&(v__3)));
  alignas(64) int64_t v_ptr_47[1];
  v_ptr_47[0] = (((slot * (int64_t)4) + ((((int64_t)rank) * cap) * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  alignas(64) uint64_t v_ptr_48[1];
  tvm_builtin_ptx_ld_global_b64(v_ptr_48[0], (&(peers_ptr[0])));
  tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_48[0] + ((uint64_t)v_ptr_47[0]))), v_ptr_46[0], v_ptr_46[1], v_ptr_46[2], v_ptr_46[3]);
  tvm_builtin_ptx_ld_global_b64(v_ptr_48[0], (&(peers_ptr[1])));
  tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_48[0] + ((uint64_t)v_ptr_47[0]))), v_ptr_46[0], v_ptr_46[1], v_ptr_46[2], v_ptr_46[3]);
  tvm_builtin_ptx_ld_global_b64(v_ptr_48[0], (&(peers_ptr[2])));
  tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_48[0] + ((uint64_t)v_ptr_47[0]))), v_ptr_46[0], v_ptr_46[1], v_ptr_46[2], v_ptr_46[3]);
  tvm_builtin_ptx_ld_global_b64(v_ptr_48[0], (&(peers_ptr[3])));
  tvm_builtin_ptx_st_vec_volatile_global_v4_b32(((void*)(v_ptr_48[0] + ((uint64_t)v_ptr_47[0]))), v_ptr_46[0], v_ptr_46[1], v_ptr_46[2], v_ptr_46[3]);
  alignas(64) uint64_t v_ptr_49[1];
  tvm_builtin_ptx_ld_global_b64(v_ptr_49[0], (&(peers_ptr[rank])));
  alignas(64) uint v_ptr_50[16];
  alignas(64) int64_t v_ptr_51[1];
  v_ptr_51[0] = ((slot * (int64_t)4) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[0], v_ptr_50[1], v_ptr_50[2], v_ptr_50[3], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_51[0]))));
  alignas(64) uint64_t v_ptr_52[1];
  v_ptr_52[0] = tvm_builtin_clock64();
  #pragma unroll 1
  while (1) {
    if (!(((((v_ptr_50[0] == (uint)2147483648) || (v_ptr_50[1] == (uint)2147483648)) || (v_ptr_50[2] == (uint)2147483648)) || (v_ptr_50[3] == (uint)2147483648)))) { break; }
    if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_52[0])) {
      tvm_builtin_cuda_printf_4_1676f46085fadf8c76114510644a0089755883d1(rank, 0, v_ptr[0], v_ptr_1[0]);
      tvm_builtin_cuda_trap_when_assert_failed((bool)0);
    }
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[0], v_ptr_50[1], v_ptr_50[2], v_ptr_50[3], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_51[0]))));
  }
  alignas(64) int64_t v_ptr_53[1];
  v_ptr_53[0] = (((slot * (int64_t)4) + (cap * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[4], v_ptr_50[5], v_ptr_50[6], v_ptr_50[7], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_53[0]))));
  alignas(64) uint64_t v_ptr_54[1];
  v_ptr_54[0] = tvm_builtin_clock64();
  #pragma unroll 1
  while (1) {
    if (!(((((v_ptr_50[4] == (uint)2147483648) || (v_ptr_50[5] == (uint)2147483648)) || (v_ptr_50[6] == (uint)2147483648)) || (v_ptr_50[7] == (uint)2147483648)))) { break; }
    if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_54[0])) {
      tvm_builtin_cuda_printf_4_1676f46085fadf8c76114510644a0089755883d1(rank, 1, v_ptr[0], v_ptr_1[0]);
      tvm_builtin_cuda_trap_when_assert_failed((bool)0);
    }
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[4], v_ptr_50[5], v_ptr_50[6], v_ptr_50[7], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_53[0]))));
  }
  alignas(64) int64_t v_ptr_55[1];
  v_ptr_55[0] = (((cap * (int64_t)8) + (slot * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[8], v_ptr_50[9], v_ptr_50[10], v_ptr_50[11], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_55[0]))));
  alignas(64) uint64_t v_ptr_56[1];
  v_ptr_56[0] = tvm_builtin_clock64();
  #pragma unroll 1
  while (1) {
    if (!(((((v_ptr_50[8] == (uint)2147483648) || (v_ptr_50[9] == (uint)2147483648)) || (v_ptr_50[10] == (uint)2147483648)) || (v_ptr_50[11] == (uint)2147483648)))) { break; }
    if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_56[0])) {
      tvm_builtin_cuda_printf_4_1676f46085fadf8c76114510644a0089755883d1(rank, 2, v_ptr[0], v_ptr_1[0]);
      tvm_builtin_cuda_trap_when_assert_failed((bool)0);
    }
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[8], v_ptr_50[9], v_ptr_50[10], v_ptr_50[11], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_55[0]))));
  }
  alignas(64) int64_t v_ptr_57[1];
  v_ptr_57[0] = (((cap * (int64_t)12) + (slot * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[12], v_ptr_50[13], v_ptr_50[14], v_ptr_50[15], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_57[0]))));
  alignas(64) uint64_t v_ptr_58[1];
  v_ptr_58[0] = tvm_builtin_clock64();
  #pragma unroll 1
  while (1) {
    if (!(((((v_ptr_50[12] == (uint)2147483648) || (v_ptr_50[13] == (uint)2147483648)) || (v_ptr_50[14] == (uint)2147483648)) || (v_ptr_50[15] == (uint)2147483648)))) { break; }
    if ((uint64_t)2147483648ULL <= (tvm_builtin_clock64() - v_ptr_58[0])) {
      tvm_builtin_cuda_printf_4_1676f46085fadf8c76114510644a0089755883d1(rank, 3, v_ptr[0], v_ptr_1[0]);
      tvm_builtin_cuda_trap_when_assert_failed((bool)0);
    }
    tvm_builtin_ptx_ld_vec_volatile_global_v4_b32(v_ptr_50[12], v_ptr_50[13], v_ptr_50[14], v_ptr_50[15], ((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_57[0]))));
  }
  alignas(64) ushort v_ptr_59[4];
  alignas(64) float v_ptr_60[1];
    uint v__4 = v_ptr_50[0];
  v_ptr_60[0] = (*(float *)(&(v__4)));
  alignas(64) float v_ptr_61[1];
    uint v__5 = v_ptr_50[4];
  tvm_builtin_ptx_add_rn_f32(v_ptr_61[0], v_ptr_60[0], (*(float *)(&(v__5))));
  v_ptr_60[0] = v_ptr_61[0];
  alignas(64) float v_ptr_62[1];
    uint v__6 = v_ptr_50[8];
  tvm_builtin_ptx_add_rn_f32(v_ptr_62[0], v_ptr_60[0], (*(float *)(&(v__6))));
  v_ptr_60[0] = v_ptr_62[0];
  alignas(64) float v_ptr_63[1];
    uint v__7 = v_ptr_50[12];
  tvm_builtin_ptx_add_rn_f32(v_ptr_63[0], v_ptr_60[0], (*(float *)(&(v__7))));
  v_ptr_60[0] = v_ptr_63[0];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_59[0], v_ptr_60[0]);
  alignas(64) float v_ptr_64[1];
    uint v__8 = v_ptr_50[1];
  v_ptr_64[0] = (*(float *)(&(v__8)));
  alignas(64) float v_ptr_65[1];
    uint v__9 = v_ptr_50[5];
  tvm_builtin_ptx_add_rn_f32(v_ptr_65[0], v_ptr_64[0], (*(float *)(&(v__9))));
  v_ptr_64[0] = v_ptr_65[0];
  alignas(64) float v_ptr_66[1];
    uint v__10 = v_ptr_50[9];
  tvm_builtin_ptx_add_rn_f32(v_ptr_66[0], v_ptr_64[0], (*(float *)(&(v__10))));
  v_ptr_64[0] = v_ptr_66[0];
  alignas(64) float v_ptr_67[1];
    uint v__11 = v_ptr_50[13];
  tvm_builtin_ptx_add_rn_f32(v_ptr_67[0], v_ptr_64[0], (*(float *)(&(v__11))));
  v_ptr_64[0] = v_ptr_67[0];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_59[1], v_ptr_64[0]);
  alignas(64) float v_ptr_68[1];
    uint v__12 = v_ptr_50[2];
  v_ptr_68[0] = (*(float *)(&(v__12)));
  alignas(64) float v_ptr_69[1];
    uint v__13 = v_ptr_50[6];
  tvm_builtin_ptx_add_rn_f32(v_ptr_69[0], v_ptr_68[0], (*(float *)(&(v__13))));
  v_ptr_68[0] = v_ptr_69[0];
  alignas(64) float v_ptr_70[1];
    uint v__14 = v_ptr_50[10];
  tvm_builtin_ptx_add_rn_f32(v_ptr_70[0], v_ptr_68[0], (*(float *)(&(v__14))));
  v_ptr_68[0] = v_ptr_70[0];
  alignas(64) float v_ptr_71[1];
    uint v__15 = v_ptr_50[14];
  tvm_builtin_ptx_add_rn_f32(v_ptr_71[0], v_ptr_68[0], (*(float *)(&(v__15))));
  v_ptr_68[0] = v_ptr_71[0];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_59[2], v_ptr_68[0]);
  alignas(64) float v_ptr_72[1];
    uint v__16 = v_ptr_50[3];
  v_ptr_72[0] = (*(float *)(&(v__16)));
  alignas(64) float v_ptr_73[1];
    uint v__17 = v_ptr_50[7];
  tvm_builtin_ptx_add_rn_f32(v_ptr_73[0], v_ptr_72[0], (*(float *)(&(v__17))));
  v_ptr_72[0] = v_ptr_73[0];
  alignas(64) float v_ptr_74[1];
    uint v__18 = v_ptr_50[11];
  tvm_builtin_ptx_add_rn_f32(v_ptr_74[0], v_ptr_72[0], (*(float *)(&(v__18))));
  v_ptr_72[0] = v_ptr_74[0];
  alignas(64) float v_ptr_75[1];
    uint v__19 = v_ptr_50[15];
  tvm_builtin_ptx_add_rn_f32(v_ptr_75[0], v_ptr_72[0], (*(float *)(&(v__19))));
  v_ptr_72[0] = v_ptr_75[0];
  tvm_builtin_ptx_cvt_rn_bf16_f32(v_ptr_59[3], v_ptr_72[0]);
  tvm_builtin_ptx_st_vec_global_v4_b16((&(out_ptr[v_ptr_2[0]])), v_ptr_59[0], v_ptr_59[1], v_ptr_59[2], v_ptr_59[3]);
  alignas(64) int64_t v_ptr_76[1];
  v_ptr_76[0] = ((slot * (int64_t)4) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_76[0]))), (uint)2147483648, (uint)2147483648, (uint)2147483648, (uint)2147483648);
  alignas(64) int64_t v_ptr_77[1];
  v_ptr_77[0] = (((slot * (int64_t)4) + (cap * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_77[0]))), (uint)2147483648, (uint)2147483648, (uint)2147483648, (uint)2147483648);
  alignas(64) int64_t v_ptr_78[1];
  v_ptr_78[0] = (((cap * (int64_t)8) + (slot * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_78[0]))), (uint)2147483648, (uint)2147483648, (uint)2147483648, (uint)2147483648);
  alignas(64) int64_t v_ptr_79[1];
  v_ptr_79[0] = (((cap * (int64_t)12) + (slot * (int64_t)4)) + (v_ptr_2[0] * (int64_t)4));
  tvm_builtin_ptx_st_vec_global_v4_b32(((void*)(v_ptr_49[0] + ((uint64_t)v_ptr_79[0]))), (uint)2147483648, (uint)2147483648, (uint)2147483648, (uint)2147483648);
}
