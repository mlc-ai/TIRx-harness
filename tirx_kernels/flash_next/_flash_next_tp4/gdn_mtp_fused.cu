// SPDX-License-Identifier: Apache-2.0
#include <cuda_bf16.h>
#include <stdint.h>

#define KD 128
#define VD 128
#define BV 32
#define NSPLIT 4
#define MAXT 9
#define LOG2E 1.4426950216293334961f

__device__ __forceinline__ float f_mul(float a, float b) {
  float y;
  asm("mul.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float f_add(float a, float b) {
  float y;
  asm("add.rn.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float f_add_rz(float a, float b) {
  float y;
  asm("add.rz.ftz.f32 %0, %1, %2;" : "=f"(y) : "f"(a), "f"(b));
  return y;
}
__device__ __forceinline__ float f_fma(float a, float b, float c) {
  float y;
  asm("fma.rn.ftz.f32 %0, %1, %2, %3;" : "=f"(y) : "f"(a), "f"(b), "f"(c));
  return y;
}
__device__ __forceinline__ float f_ex2(float x) {
  float y;
  asm("ex2.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float f_rsq(float x) {
  float y;
  asm("rsqrt.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float f_rcp(float x) {
  float y;
  asm("rcp.approx.ftz.f32 %0, %1;" : "=f"(y) : "f"(x));
  return y;
}
__device__ __forceinline__ float bf2f(__nv_bfloat16 v) { return __bfloat162float(v); }
__device__ __forceinline__ float warp_bfly(float v) {
#pragma unroll
  for (int off = 16; off >= 1; off >>= 1) v = f_add(v, __shfl_xor_sync(0xffffffffu, v, off));
  return v;
}

__device__ __forceinline__ float log1p_oracle(float e) {
  const uint32_t eb = __float_as_uint(e);
  const float t = f_add_rz(e, 1.0f);
  const int32_t ei = (int32_t)((__float_as_uint(t) - 0x3f400000u) & 0xff800000u);
  const float s = __uint_as_float(0x40800000u - (uint32_t)ei);
  const float m = __uint_as_float(eb - (uint32_t)ei);
  float fe;
  asm("cvt.rn.f32.s32 %0, %1;" : "=f"(fe) : "r"(ei));
  const float c = f_fma(s, 0.25f, -1.0f);
  const float f = f_add(m, c);
  fe = f_mul(fe, 1.1920928955078125e-07f);
  float p = f_fma(f, __uint_as_float(0xbd39bf78u), 0.10546888411045074463f);
  p = f_fma(f, p, -0.13229703903198242188f);
  p = f_fma(f, p, 0.14491446316242218018f);
  p = f_fma(f, p, -0.16641564667224884033f);
  p = f_fma(f, p, 0.19988867640495300293f);
  p = f_fma(f, p, -0.25000196695327758789f);
  p = f_fma(f, p, 0.33333510160446166992f);
  p = f_fma(f, p, -0.5f);
  p = f_mul(f, p);
  p = f_fma(f, p, f);
  float r = f_fma(fe, 0.69314718246459960938f, p);
  const bool p1 = eb >= 0x7f800000u;
  if (p1) {
    if ((int32_t)eb > (int32_t)0xbf800000u) r = f_fma(e, __uint_as_float(0x7f800000u), __uint_as_float(0x7f800000u));
    if (!(e != 0.0f)) r = -0.0f;
  }
  return r;
}

struct __align__(16) Smem {
  float state[BV][KD];
  float q[MAXT][KD];
  float k[MAXT][KD];
  __nv_bfloat16 v[MAXT][BV];
  __nv_bfloat16 o[MAXT][BV];
  float decay[MAXT];
  float beta[MAXT];
};

extern "C" __global__ void __launch_bounds__(256) gdn_mtp_update(
    const __nv_bfloat16* __restrict__ qkv, long long qkv_stride, const __nv_bfloat16* __restrict__ a, long long a_stride,
    const __nv_bfloat16* __restrict__ b, long long b_stride, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const int* __restrict__ state_indices, long long si_stride, int si_cols,
    const int* __restrict__ cu_seqlens, const int* __restrict__ num_accepted, float* __restrict__ state,
    long long slot_stride, __nv_bfloat16* __restrict__ out, float* __restrict__ sumsq, int H, int HV, float scale) {

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  __shared__ Smem sm;
  const int n = blockIdx.x, hv = blockIdx.y, z = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;
  const int bos = cu_seqlens[n];
  const int nt = cu_seqlens[n + 1] - bos;
  if (nt < 1) return;
  const int acc = num_accepted[n];
  int src = 0;
  if (acc >= 1 && acc <= si_cols) src = state_indices[(long long)n * si_stride + acc - 1];
  if (!(src > 0 && (unsigned)nt < 10u)) {

    for (int i = tid; i < nt * BV; i += blockDim.x) {
      const int t = i >> 5, c = i & 31;
      out[((long long)(bos + t) * HV + hv) * VD + z * BV + c] = __float2bfloat16_rn(0.0f);
      if (c == 0) sumsq[((long long)(bos + t) * HV + hv) * NSPLIT + z] = -1.0f;
    }
    return;
  }
  const int hk = hv / (HV / H);

  const float* sp = state + (long long)src * slot_stride + (long long)hv * VD * KD + (long long)z * BV * KD;
  for (int i = tid; i < BV * KD / 4; i += blockDim.x)
    reinterpret_cast<float4*>(&sm.state[0][0])[i] = reinterpret_cast<const float4*>(sp)[i];

  for (int t = w; t < nt; t += 8) {
    const int row = bos + t;
    const __nv_bfloat16* rp = qkv + (long long)row * qkv_stride;
    float q[4], kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j] = bf2f(rp[hk * KD + lane + 32 * j]);
      kk[j] = bf2f(rp[(H + hk) * KD + lane + 32 * j]);
    }
    float sq = f_fma(q[0], q[0], 0.0f), sk = f_fma(kk[0], kk[0], 0.0f);
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      sq = f_fma(q[j], q[j], sq);
      sk = f_fma(kk[j], kk[j], sk);
    }
    sq = warp_bfly(sq);
    sk = warp_bfly(sk);
    const float qf = f_mul(f_rsq(f_add(sq, 9.9999999747524270788e-07f)), scale);
    const float kf = f_rsq(f_add(sk, 9.9999999747524270788e-07f));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sm.q[t][lane + 32 * j] = f_mul(q[j], qf);
      sm.k[t][lane + 32 * j] = f_mul(kk[j], kf);
    }
    sm.v[t][lane] = rp[2 * H * KD + hv * VD + z * BV + lane];
    if (lane == 0) {
      const float expA = f_ex2(f_mul(A_log[hv], LOG2E));
      const float av = bf2f(a[(long long)row * a_stride + hv]);
      const float bv = bf2f(b[(long long)row * b_stride + hv]);
      const float x = f_add(av, dt_bias[hv]);
      const float eb = f_ex2(f_mul(bv, -LOG2E));
      float spl = x;
      if (!(x > 20.0f)) spl = log1p_oracle(f_ex2(f_mul(x, LOG2E)));
      sm.decay[t] = f_ex2(f_mul(f_mul(expA, spl), -LOG2E));
      sm.beta[t] = f_rcp(f_add(eb, 1.0f));
    }
  }
  __syncthreads();

  float h[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v4 = reinterpret_cast<const float4*>(&sm.state[w + 8 * i][0])[lane];
    h[i][0] = v4.x; h[i][1] = v4.y; h[i][2] = v4.z; h[i][3] = v4.w;
  }
  float* gstate_base = state + (long long)hv * VD * KD + (long long)z * BV * KD;
  for (int t = 0; t < nt; ++t) {
    const float d = sm.decay[t], bt = sm.beta[t];
    const float4 k4 = reinterpret_cast<const float4*>(&sm.k[t][0])[lane];
    const float4 q4 = reinterpret_cast<const float4*>(&sm.q[t][0])[lane];
    const float kc[4] = {k4.x, k4.y, k4.z, k4.w};
    const float qc[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float hd[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) hd[c] = f_mul(d, h[i][c]);
      float p = f_fma(kc[0], hd[0], 0.0f);
      p = f_fma(kc[1], hd[1], p);
      p = f_fma(kc[2], hd[2], p);
      p = f_fma(kc[3], hd[3], p);
      p = warp_bfly(p);
      const float u = f_mul(bt, f_add(bf2f(sm.v[t][w + 8 * i]), -p));
#pragma unroll
      for (int c = 0; c < 4; ++c) h[i][c] = f_fma(kc[c], u, hd[c]);
      float o = f_fma(qc[0], h[i][0], 0.0f);
      o = f_fma(qc[1], h[i][1], o);
      o = f_fma(qc[2], h[i][2], o);
      o = f_fma(qc[3], h[i][3], o);
      o = warp_bfly(o);
      if (lane == 0) sm.o[t][w + 8 * i] = __float2bfloat16_rn(o);
    }
    const int dst = state_indices[(long long)n * si_stride + t];
    if (dst >= 1) {
      float* gp = gstate_base + (long long)dst * slot_stride;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        reinterpret_cast<float4*>(gp + (long long)(w + 8 * i) * KD)[lane] = make_float4(h[i][0], h[i][1], h[i][2], h[i][3]);
    }
  }
  __syncthreads();

  for (int t = w; t < nt; t += 8) {
    const __nv_bfloat16 ob = sm.o[t][lane];
    const float of = bf2f(ob);
    float s = f_fma(of, of, 0.0f);
    s = warp_bfly(s);
    out[((long long)(bos + t) * HV + hv) * VD + z * BV + lane] = ob;
    if (lane == 0) sumsq[((long long)(bos + t) * HV + hv) * NSPLIT + z] = s;
  }
}

extern "C" __global__ void __launch_bounds__(256) gdn_mtp_norm(
    __nv_bfloat16* __restrict__ out, const float* __restrict__ sumsq, const __nv_bfloat16* __restrict__ gate,
    long long gate_stride, const __nv_bfloat16* __restrict__ norm_w, int T, int HV, float eps, int sigmoid_gate) {

  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  const long long i = (long long)blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= (long long)T * HV * VD) return;
  const int c = (int)(i % VD);
  const long long rh = i / VD;
  const int hv = (int)(rh % HV);
  const long long row = rh / HV;
  const float* ps = sumsq + rh * NSPLIT;
  const float p0 = ps[0], p1 = ps[1], p2 = ps[2], p3 = ps[3];
  if (p0 < 0.0f || p1 < 0.0f || p2 < 0.0f || p3 < 0.0f) return;
  float s = f_add(0.0f, p0);
  s = f_add(s, p1);
  s = f_add(s, p2);
  s = f_add(s, p3);
  const float rstd = f_rsq(f_fma(s, 0.0078125f, eps));
  const float g = bf2f(gate[row * gate_stride + (long long)hv * VD + c]);
  const float sg = f_rcp(f_add(f_ex2(f_mul(g, -LOG2E)), 1.0f));
  const float act = sigmoid_gate ? sg : f_mul(g, sg);
  const float o = bf2f(out[i]);
  out[i] = __float2bfloat16_rn(f_mul(act, f_mul(bf2f(norm_w[c]), f_mul(rstd, o))));
}

struct __align__(16) SmemF {
  Smem s;
  float ps[MAXT];
};

__device__ __forceinline__ float ld_peer_f32(uint32_t local_addr, uint32_t rank) {
  uint32_t remote;
  asm volatile("mapa.shared::cluster.u32 %0, %1, %2;" : "=r"(remote) : "r"(local_addr), "r"(rank));
  float v;
  asm volatile("ld.shared::cluster.f32 %0, [%1];" : "=f"(v) : "r"(remote) : "memory");
  return v;
}
__device__ __forceinline__ void cluster_sync_all() {
  asm volatile("barrier.cluster.arrive.release.aligned;\n\tbarrier.cluster.wait.acquire.aligned;" ::: "memory");
}

extern "C" __global__ void __cluster_dims__(1, 1, NSPLIT) __launch_bounds__(256) gdn_mtp_fused(
    const __nv_bfloat16* __restrict__ qkv, long long qkv_stride, const __nv_bfloat16* __restrict__ a, long long a_stride,
    const __nv_bfloat16* __restrict__ b, long long b_stride, const float* __restrict__ A_log,
    const float* __restrict__ dt_bias, const int* __restrict__ state_indices, long long si_stride, int si_cols,
    const int* __restrict__ cu_seqlens, const int* __restrict__ num_accepted, float* __restrict__ state,
    long long slot_stride, __nv_bfloat16* __restrict__ out, int H, int HV, float scale,
    const __nv_bfloat16* __restrict__ gate, long long gate_stride, const __nv_bfloat16* __restrict__ norm_w, float eps,
    int sigmoid_gate) {
  __shared__ SmemF smf;
  Smem& sm = smf.s;
  const int n = blockIdx.x, hv = blockIdx.y, z = blockIdx.z;
  const int tid = threadIdx.x, lane = tid & 31, w = tid >> 5;

  const int bos = cu_seqlens[n];
  const int nt = cu_seqlens[n + 1] - bos;
  if (nt < 1) return;
  const int acc = num_accepted[n];
  int src = 0;
  if (acc >= 1 && acc <= si_cols) src = state_indices[(long long)n * si_stride + acc - 1];
  const bool live = src > 0 && (unsigned)nt < 10u;
  if (live) {

    const float* sp = state + (long long)src * slot_stride + (long long)hv * VD * KD + (long long)z * BV * KD;
    for (int i = tid; i < BV * KD / 4; i += blockDim.x)
      reinterpret_cast<float4*>(&sm.state[0][0])[i] = reinterpret_cast<const float4*>(sp)[i];

    if (lane == 0) {
      for (int t = w; t < nt; t += 8) {
        const int row = bos + t;
        const float expA = f_ex2(f_mul(A_log[hv], LOG2E));
        const float av = bf2f(a[(long long)row * a_stride + hv]);
        const float bv = bf2f(b[(long long)row * b_stride + hv]);
        const float x = f_add(av, dt_bias[hv]);
        const float eb = f_ex2(f_mul(bv, -LOG2E));
        float spl = x;
        if (!(x > 20.0f)) spl = log1p_oracle(f_ex2(f_mul(x, LOG2E)));
        sm.decay[t] = f_ex2(f_mul(f_mul(expA, spl), -LOG2E));
        sm.beta[t] = f_rcp(f_add(eb, 1.0f));
      }
    }
  }
  asm volatile("griddepcontrol.wait;" ::: "memory");
  asm volatile("griddepcontrol.launch_dependents;" ::: "memory");
  if (!live) {

    for (int i = tid; i < nt * BV; i += blockDim.x) {
      const int t = i >> 5, c = i & 31;
      out[((long long)(bos + t) * HV + hv) * VD + z * BV + c] = __float2bfloat16_rn(0.0f);
    }
    return;
  }
  const int hk = hv / (HV / H);

  for (int t = w; t < nt; t += 8) {
    const int row = bos + t;
    const __nv_bfloat16* rp = qkv + (long long)row * qkv_stride;
    float q[4], kk[4];
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      q[j] = bf2f(rp[hk * KD + lane + 32 * j]);
      kk[j] = bf2f(rp[(H + hk) * KD + lane + 32 * j]);
    }
    float sq = f_fma(q[0], q[0], 0.0f), sk = f_fma(kk[0], kk[0], 0.0f);
#pragma unroll
    for (int j = 1; j < 4; ++j) {
      sq = f_fma(q[j], q[j], sq);
      sk = f_fma(kk[j], kk[j], sk);
    }
    sq = warp_bfly(sq);
    sk = warp_bfly(sk);
    const float qf = f_mul(f_rsq(f_add(sq, 9.9999999747524270788e-07f)), scale);
    const float kf = f_rsq(f_add(sk, 9.9999999747524270788e-07f));
#pragma unroll
    for (int j = 0; j < 4; ++j) {
      sm.q[t][lane + 32 * j] = f_mul(q[j], qf);
      sm.k[t][lane + 32 * j] = f_mul(kk[j], kf);
    }
    sm.v[t][lane] = rp[2 * H * KD + hv * VD + z * BV + lane];
  }
  __syncthreads();

  float h[4][4];
#pragma unroll
  for (int i = 0; i < 4; ++i) {
    const float4 v4 = reinterpret_cast<const float4*>(&sm.state[w + 8 * i][0])[lane];
    h[i][0] = v4.x; h[i][1] = v4.y; h[i][2] = v4.z; h[i][3] = v4.w;
  }
  float* gstate_base = state + (long long)hv * VD * KD + (long long)z * BV * KD;
  for (int t = 0; t < nt; ++t) {
    const float d = sm.decay[t], bt = sm.beta[t];
    const float4 k4 = reinterpret_cast<const float4*>(&sm.k[t][0])[lane];
    const float4 q4 = reinterpret_cast<const float4*>(&sm.q[t][0])[lane];
    const float kc[4] = {k4.x, k4.y, k4.z, k4.w};
    const float qc[4] = {q4.x, q4.y, q4.z, q4.w};
#pragma unroll
    for (int i = 0; i < 4; ++i) {
      float hd[4];
#pragma unroll
      for (int c = 0; c < 4; ++c) hd[c] = f_mul(d, h[i][c]);
      float p = f_fma(kc[0], hd[0], 0.0f);
      p = f_fma(kc[1], hd[1], p);
      p = f_fma(kc[2], hd[2], p);
      p = f_fma(kc[3], hd[3], p);
      p = warp_bfly(p);
      const float u = f_mul(bt, f_add(bf2f(sm.v[t][w + 8 * i]), -p));
#pragma unroll
      for (int c = 0; c < 4; ++c) h[i][c] = f_fma(kc[c], u, hd[c]);
      float o = f_fma(qc[0], h[i][0], 0.0f);
      o = f_fma(qc[1], h[i][1], o);
      o = f_fma(qc[2], h[i][2], o);
      o = f_fma(qc[3], h[i][3], o);
      o = warp_bfly(o);
      if (lane == 0) sm.o[t][w + 8 * i] = __float2bfloat16_rn(o);
    }
    const int dst = state_indices[(long long)n * si_stride + t];
    if (dst >= 1) {
      float* gp = gstate_base + (long long)dst * slot_stride;
#pragma unroll
      for (int i = 0; i < 4; ++i)
        reinterpret_cast<float4*>(gp + (long long)(w + 8 * i) * KD)[lane] = make_float4(h[i][0], h[i][1], h[i][2], h[i][3]);
    }
  }
  __syncthreads();

  for (int t = w; t < nt; t += 8) {
    const float of = bf2f(sm.o[t][lane]);
    float s = f_fma(of, of, 0.0f);
    s = warp_bfly(s);
    if (lane == 0) smf.ps[t] = s;
  }
  cluster_sync_all();

  const uint32_t ps0 = static_cast<uint32_t>(__cvta_generic_to_shared(&smf.ps[0]));
  for (int t = w; t < nt; t += 8) {
    const int row = bos + t;
    const float p0 = ld_peer_f32(ps0 + 4u * t, 0u);
    const float p1 = ld_peer_f32(ps0 + 4u * t, 1u);
    const float p2 = ld_peer_f32(ps0 + 4u * t, 2u);
    const float p3 = ld_peer_f32(ps0 + 4u * t, 3u);
    float s = f_add(0.0f, p0);
    s = f_add(s, p1);
    s = f_add(s, p2);
    s = f_add(s, p3);
    const float rstd = f_rsq(f_fma(s, 0.0078125f, eps));
    const int c = z * BV + lane;
    const float g = bf2f(gate[(long long)row * gate_stride + (long long)hv * VD + c]);
    const float sg = f_rcp(f_add(f_ex2(f_mul(g, -LOG2E)), 1.0f));
    const float act = sigmoid_gate ? sg : f_mul(g, sg);
    const float o = bf2f(sm.o[t][lane]);
    out[((long long)row * HV + hv) * VD + c] = __float2bfloat16_rn(f_mul(act, f_mul(bf2f(norm_w[c]), f_mul(rstd, o))));
  }
  cluster_sync_all();
}
