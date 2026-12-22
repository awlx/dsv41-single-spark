// SPDX-License-Identifier: Apache-2.0
// Prefill kernels with the arithmetic order of m5_expert64 and m5_gdp_prompt.
// L2 prefetch and staged loads follow Loke-60000/Mistral-5-NemoChonk-Nano-
// Single-DGX-Spark e7433a02, patches 0049, 0059 and 0066 (Apache-2.0).
// The FP4 conversion is from ashhart/TensorFold 36ec8ef8 (Apache-2.0).
#pragma once

namespace s8 {

__device__ __forceinline__ void async16(void* dst, const void* src, bool valid) {
    asm volatile("cp.async.cg.shared.global [%0], [%1], 16, %2;"
                 :: "r"(unsigned(__cvta_generic_to_shared(dst))), "l"(src), "r"(valid ? 16 : 0) : "memory");
}
__device__ __forceinline__ void commit() { asm volatile("cp.async.commit_group;" ::: "memory"); }
__device__ __forceinline__ void wait() { asm volatile("cp.async.wait_group 0;" ::: "memory"); }
__device__ __forceinline__ void prefetch(const void* src, int bytes) {
    asm volatile("cp.async.bulk.prefetch.L2.global [%0], %1;" :: "l"(src), "r"(bytes) : "memory");
}

// Exact for every scale that keeps the product a normal BF16 value.
__device__ __forceinline__ uint32_t scaled(uint32_t byte, uint32_t e) {
    if (e < 15u || e > 252u) return m5_fp4x2_scaled_bf16x2(uint8_t(byte), e8m0_to_f32(uint8_t(e)));
    const __half2 raw = __nv_cvt_fp4x2_to_halfraw2(static_cast<__nv_fp4x2_storage_t>(byte & 255u), __NV_E2M1);
    const uint32_t bits = *reinterpret_cast<const uint32_t*>(&raw);
    const uint32_t mag = (bits & 0x7fff7fffu) >> 3;
    const uint32_t nonzero = ((mag >> 10) | (mag >> 11)) & 0x00010001u;
    return (bits & 0x80008000u) | (mag + ((e - 15u) << 7) * nonzero);
}

// 128 routed rows by 128 outputs, 64 inputs per stage. Weights stay the A
// operand and K stays ascending, as in the 64-row tile.
template<bool first, bool col>
__device__ __forceinline__ void expert128(
    const __nv_bfloat16* in, const int* active, const int* count, const int* offsets,
    const int* sorted, const uint8_t* codes, size_t code_stride,
    const uint8_t* scales, size_t scale_stride, const float* routing, void* out,
    int width, int inner, int topk, float clamp) {
    if (blockIdx.y >= *count) return;
    constexpr int ahead = 4;
    const int expert = active[blockIdx.y], end = offsets[expert+1];
    const int tid = threadIdx.x, warp = tid>>5, lane = tid&31, g = lane>>2, pair = lane&3;
    const int n0 = blockIdx.x*128, stages = inner/64;
    codes += size_t(expert)*code_stride;
    scales += size_t(expert)*scale_stride;
    __shared__ int slots[128], source[128];
    __shared__ float weight[128];
    __shared__ __align__(16) __nv_bfloat16 x[2][128][72];
    __shared__ __align__(16) uint8_t w[2][4096];
    __shared__ __align__(16) uint8_t sc[2][512];

    for (int base=offsets[expert]+128*blockIdx.z; base<end; base+=128*gridDim.z) {
        const int rows = min(end-base,128);
        if (tid < rows) {
            const int slot = sorted[base+tid];
            slots[tid] = slot;
            source[tid] = first ? slot/topk : slot;
            if constexpr (!first) weight[tid] = routing[slot];
        }
        __syncthreads();

        auto hint_w = [&](int stage) {
            if constexpr (col) {
                if (tid < 64 && stage < stages)
                    prefetch(codes + size_t(stage*64+tid)*(width/2) + n0/2, 64);
            }
        };
        auto hint_x = [&](int stage) {
            const int r = tid-128;
            if (r >= 0 && r < rows && stage < stages)
                prefetch(in + size_t(source[r])*inner + stage*64, min(ahead,stages-stage)*128);
        };
        if constexpr (!col) {
            if (tid < 128) prefetch(codes + size_t(n0+tid)*(inner/2), inner/2);
        }
        #pragma unroll
        for (int i=1; i<=ahead; ++i) hint_w(i);
        if constexpr (!first) hint_x(ahead);

        auto load = [&](int stage) {
            const int bank = stage&1;
            #pragma unroll
            for (int i=0; i<128; i+=32) {
                const int r = i+(tid>>3), c = tid&7;
                const bool ok = r < rows;
                async16(&x[bank][r][c*8], in + size_t(ok ? source[r] : 0)*inner + stage*64 + c*8, ok);
            }
            if constexpr (col) {
                const int k = tid>>2, c = tid&3;
                async16(&w[bank][k*64 + (c^((k>>1)&3))*16],
                        codes + size_t(stage*64+k)*(width/2) + n0/2 + c*16, true);
                if (tid < 16)
                    async16(&sc[bank][tid*16], scales + size_t(stage*2+(tid>>3))*width + n0 + (tid&7)*16, true);
            } else {
                const int n = tid>>1, c = tid&1;
                async16(&w[bank][n*32 + (c^((n>>2)&1))*16],
                        codes + size_t(n0+n)*(inner/2) + stage*32 + c*16, true);
                if (tid < 128) {
                    const uint8_t* p = scales + size_t(n0+tid)*(inner/32) + stage*2;
                    *reinterpret_cast<uint16_t*>(&sc[bank][tid*2]) = __ldg(reinterpret_cast<const uint16_t*>(p));
                }
            }
            commit();
        };
        load(0);
        float acc[16][4] = {};
        #pragma unroll 1
        for (int stage=0; stage<stages; ++stage) {
            const int bank = stage&1;
            wait();
            __syncthreads();
            hint_w(stage+ahead+1);
            if constexpr (!first) { if (stage && !(stage%ahead)) hint_x(stage+ahead); }
            if (stage+1 < stages) load(stage+1);
            const int n = warp*16+g;
            uint4 row0[2], row1[2];
            if constexpr (!col) {
                #pragma unroll
                for (int h=0; h<2; ++h) {
                    const int c = (h^((g>>2)&1))*16;
                    row0[h] = *reinterpret_cast<const uint4*>(&w[bank][n*32+c]);
                    row1[h] = *reinterpret_cast<const uint4*>(&w[bank][(n+8)*32+c]);
                }
            }
            #pragma unroll
            for (int s=0; s<4; ++s) {
                uint32_t e0, e1, b0, b1, b2, b3;
                if constexpr (col) {
                    e0 = sc[bank][(s>>1)*128+n];
                    e1 = sc[bank][(s>>1)*128+n+8];
                    uint2 k[4];
                    #pragma unroll
                    for (int i=0; i<4; ++i) {
                        const int at = s*16+2*pair+(i>>1)*8+(i&1);
                        k[i] = *reinterpret_cast<const uint2*>(&w[bank][at*64 + ((warp>>1)^((at>>1)&3))*16 + (warp&1)*8]);
                    }
                    const int shift = g*4;
                    b0 = ((k[0].x>>shift)&15u) | (((k[1].x>>shift)&15u)<<4);
                    b1 = ((k[0].y>>shift)&15u) | (((k[1].y>>shift)&15u)<<4);
                    b2 = ((k[2].x>>shift)&15u) | (((k[3].x>>shift)&15u)<<4);
                    b3 = ((k[2].y>>shift)&15u) | (((k[3].y>>shift)&15u)<<4);
                } else {
                    e0 = sc[bank][n*2+(s>>1)];
                    e1 = sc[bank][(n+8)*2+(s>>1)];
                    const uint4 r0 = row0[s>>1], r1 = row1[s>>1];
                    b0 = ((s&1) ? r0.z : r0.x)>>(8*pair);
                    b1 = ((s&1) ? r1.z : r1.x)>>(8*pair);
                    b2 = ((s&1) ? r0.w : r0.y)>>(8*pair);
                    b3 = ((s&1) ? r1.w : r1.y)>>(8*pair);
                }
                const uint32_t a0=scaled(b0&255u,e0), a1=scaled(b1&255u,e1);
                const uint32_t a2=scaled(b2&255u,e0), a3=scaled(b3&255u,e1);
                #pragma unroll
                for (int t=0; t<16; t+=2) {
                    if (t*8 >= rows) break;
                    const unsigned ptr = __cvta_generic_to_shared(&x[bank][t*8+(lane&7)+(lane>>4)*8][16*s+(lane&8)]);
                    unsigned f0,f1,f2,f3;
                    asm volatile("ldmatrix.sync.aligned.m8n8.x4.shared.b16 {%0,%1,%2,%3}, [%4];"
                                 : "=r"(f0),"=r"(f1),"=r"(f2),"=r"(f3) : "r"(ptr));
                    m5_mma_m16n8k16_bf16(acc[t][0],acc[t][1],acc[t][2],acc[t][3],a0,a1,a2,a3,f0,f1);
                    m5_mma_m16n8k16_bf16(acc[t+1][0],acc[t+1][1],acc[t+1][2],acc[t+1][3],a0,a1,a2,a3,f2,f3);
                }
            }
        }
        // Transpose through the idle input buffer, then store whole vectors.
        constexpr int part = first ? 16 : 8;
        #pragma unroll
        for (int t0=0; t0<16; t0+=part) {
            if (t0*8 >= rows) break;
            __syncthreads();
            #pragma unroll
            for (int t=0; t<part; ++t) {
                #pragma unroll
                for (int j=0; j<4; ++j) {
                    const int r = t*8+pair*2+(j&1), n = warp*16+g+(j>>1)*8;
                    const float v = acc[t0+t][j];
                    if constexpr (first) {
                        const float y = fmaxf(0.f,clamp*tanhf(v/clamp));
                        reinterpret_cast<__nv_bfloat16*>(x)[r*128+n] = f32_to_bf16(y*y);
                    } else {
                        reinterpret_cast<float*>(x)[r*128+n] = t0*8+r < rows ? v*weight[t0*8+r] : 0.f;
                    }
                }
            }
            __syncthreads();
            constexpr int chunks = first ? 16 : 32;
            for (int i=tid; i<part*8*chunks; i+=256) {
                const int r = t0*8+i/chunks, c = i%chunks;
                if (r >= rows) break;
                const uint4 v = reinterpret_cast<const uint4*>(x)[i];
                if constexpr (first)
                    reinterpret_cast<uint4*>(static_cast<__nv_bfloat16*>(out)+size_t(slots[r])*width+n0)[c] = v;
                else
                    reinterpret_cast<uint4*>(static_cast<float*>(out)+size_t(slots[r])*width+n0)[c] = v;
            }
        }
        __syncthreads();
    }
}

// Sum of 32 terms per group in the m5_dot128 tree. Lane i holds terms
// i, i+8, i+16 and i+24, so two levels stay in registers.
__device__ __forceinline__ float dot(float (&p)[4][4]) {
    float total[4];
    #pragma unroll
    for (int g=0; g<4; ++g) {
        const float lo = __fadd_rn(p[g][0],p[g][2]), hi = __fadd_rn(p[g][1],p[g][3]);
        float v = __fadd_rn(lo,hi);
        #pragma unroll
        for (int d=4; d; d>>=1) v = __fadd_rn(v,__shfl_xor_sync(0xffffffffu,v,d));
        total[g] = v;
    }
    return total[0]+total[1]+total[2]+total[3];
}
}

extern "C" __global__ __launch_bounds__(256,2) void s8_fc1(
    const __nv_bfloat16* __restrict__ in, const int* __restrict__ active, const int* __restrict__ count,
    const int* __restrict__ offsets, const int* __restrict__ sorted, const uint8_t* __restrict__ codes, size_t code_stride,
    const uint8_t* __restrict__ scales, size_t scale_stride, __nv_bfloat16* __restrict__ out,
    int width, int inner, int topk, float clamp) {
    s8::expert128<true,false>(in,active,count,offsets,sorted,codes,code_stride,scales,scale_stride,nullptr,out,width,inner,topk,clamp);
}

#define S8_FC2(name, col) \
extern "C" __global__ __launch_bounds__(256,2) void name( \
    const __nv_bfloat16* __restrict__ in, const int* __restrict__ active, const int* __restrict__ count, \
    const int* __restrict__ offsets, const int* __restrict__ sorted, const uint8_t* __restrict__ codes, size_t code_stride, \
    const uint8_t* __restrict__ scales, size_t scale_stride, const float* __restrict__ routing, float* __restrict__ out, \
    int width, int inner) { \
    s8::expert128<false,col>(in,active,count,offsets,sorted,codes,code_stride,scales,scale_stride,routing,out,width,inner,1,0.f); \
}
S8_FC2(s8_fc2, false)
S8_FC2(s8_fc2_col, true)
#undef S8_FC2

// Eight tokens per shared tile. Two blocks per head, 32 value rows each.
extern "C" __global__ __launch_bounds__(256) void s8_gdp_prompt(
    const __nv_bfloat16* __restrict__ q, const __nv_bfloat16* __restrict__ k, const __nv_bfloat16* __restrict__ v,
    const __nv_bfloat16* __restrict__ decay_raw, const __nv_bfloat16* __restrict__ beta_raw,
    const __nv_bfloat16* __restrict__ A_log, const __nv_bfloat16* __restrict__ dt_bias,
    float* __restrict__ state, __nv_bfloat16* __restrict__ out, int rows, int heads, int hh_count,
    int bounded, float lower) {
    constexpr int BT = 8;
    const int tid=threadIdx.x, warp=tid>>5, i=tid&31, h=blockIdx.x;
    const int half=blockIdx.y*32, local=tid>>3, lane=tid&7, col=half+local;
    const float a=-expf(float(A_log[h])), bias=float(dt_bias[h]);
    __shared__ __align__(16) float key[BT][4][4][32];
    __shared__ float value[BT][3][32];
    __shared__ float scalar[BT][4];
    float s[4][4];
    float* live = state+(size_t(h)*64+col)*128;
    #pragma unroll
    for (int g=0; g<4; ++g)
        #pragma unroll
        for (int j=0; j<4; ++j) s[g][j]=live[g*32+j*8+lane];

    // Each warp owns four of the 32 key vectors in a tile.
    __nv_bfloat16 raw[4][4], rv[3];
    auto fetch=[&](int t0) {
        #pragma unroll
        for (int r=0; r<4; ++r) {
            const int at=warp+8*r, t=t0+(at>>2), hh=at&3;
            if (t>=rows) continue;
            const size_t row=size_t(t)*heads+h, ix=hh==3 ? row : row*hh_count+hh;
            const __nv_bfloat16* src=hh==3 ? q : k;
            #pragma unroll
            for (int g=0; g<4; ++g) raw[r][g]=src[ix*128+32*g+i];
        }
        #pragma unroll
        for (int r=0; r<3; ++r) {
            const int at=tid+256*r, t=t0+at/96, hh=(at%96)>>5;
            if (t<rows) rv[r]=v[((size_t(t)*heads+h)*hh_count+hh)*64+half+(at&31)];
        }
    };
    fetch(0);
    for (int t0=0; t0<rows; t0+=BT) {
        #pragma unroll
        for (int r=0; r<4; ++r) {
            const int at=warp+8*r, b=at>>2, hh=at&3, t=t0+b;
            if (t>=rows) continue;
            float vals[4], sums[4];
            #pragma unroll
            for (int g=0; g<4; ++g) {
                vals[g]=float(raw[r][g]);
                sums[g]=vals[g]*vals[g];
            }
            const float inv=rsqrtf(m5_dot128(sums)+1.e-6f);
            #pragma unroll
            for (int g=0; g<4; ++g)
                key[b][hh][g][(i&7)*4+(i>>3)]=vals[g]*inv*(hh==3 ? rsqrtf(128.f) : 1.f);
            if (!i) {
                const size_t row=size_t(t)*heads+h;
                if (hh==3) {
                    float d=a*softplusf_exact(float(decay_raw[row])+bias);
                    scalar[b][3]=expf(bounded && d<lower ? lower : d);
                } else scalar[b][hh]=sigmoidf_exact(float(beta_raw[row*hh_count+hh]));
            }
        }
        #pragma unroll
        for (int r=0; r<3; ++r) {
            const int at=tid+256*r;
            if (t0+at/96<rows) value[at/96][(at%96)>>5][at&31]=float(rv[r]);
        }
        __syncthreads();
        fetch(t0+BT);
        #pragma unroll
        for (int b=0; b<BT; ++b) {
            if (t0+b>=rows) break;
            #pragma unroll
            for (int hh=0; hh<4; ++hh) {
                float p[4][4], z[4][4];
                #pragma unroll
                for (int g=0; g<4; ++g) {
                    const float4 f=*reinterpret_cast<const float4*>(&key[b][hh][g][lane*4]);
                    z[g][0]=f.x; z[g][1]=f.y; z[g][2]=f.z; z[g][3]=f.w;
                    #pragma unroll
                    for (int j=0; j<4; ++j) {
                        if (!hh) s[g][j]*=scalar[b][3];
                        p[g][j]=__fmul_rn(s[g][j],z[g][j]);
                    }
                }
                const float dot=s8::dot(p);
                if (hh==3) {
                    if (!lane) out[(size_t(t0+b)*heads+h)*64+col]=__float2bfloat16(dot);
                } else {
                    const float delta=(value[b][hh][local]-dot)*scalar[b][hh];
                    #pragma unroll
                    for (int g=0; g<4; ++g)
                        #pragma unroll
                        for (int j=0; j<4; ++j) s[g][j]=fmaf(delta,z[g][j],s[g][j]);
                }
            }
        }
        __syncthreads();
    }
    #pragma unroll
    for (int g=0; g<4; ++g)
        #pragma unroll
        for (int j=0; j<4; ++j) live[g*32+j*8+lane]=s[g][j];
}

// The two attention kernels below keep the arithmetic of m5_dsa_attn_tc and
// m5_ix_score_tc. SPDX-License-Identifier: Apache-2.0
// Copyright 2026 David Kinnes. Modified to load one tile ahead and to share
// each key tile between 32 queries.
extern "C" __global__ void __launch_bounds__(128) s8_dsa_attn(
    const __nv_bfloat16* Q, const uint8_t* kv, const int* selected, __nv_bfloat16* out,
    int B, int n_heads, const int* positions, int topk) {
  constexpr float scale = 0.0625f;
  constexpr int BKV = 16;
  constexpr int HD = 256;
  constexpr int NH = 16;

  const int b = blockIdx.x;
  if (b >= B) return;

  const int tid = threadIdx.x;
  const int warp_id = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  const int my_pos = (*positions + b);
  const int seq_len = my_pos + 1;
  const bool use_sel = (selected != nullptr) && (seq_len > topk);
  const int n_attend = (seq_len <= topk) ? seq_len : topk;
  const int start_pos = use_sel ? 0 : ((seq_len <= topk) ? 0 : (seq_len - topk));

  const int* sel_row = use_sel ? (selected + (int64_t)b * topk) : nullptr;

  __shared__ __nv_bfloat16 smQ[NH][HD + 8];
  __shared__ __nv_bfloat16 smK[BKV][HD + 8];
  __shared__ __nv_bfloat16 smVT[HD][BKV + 2];

  const __nv_bfloat16* q_ptr = Q + (int64_t)b * NH * HD;
  for (int idx = tid; idx < (NH * HD) / 8; idx += 128) {
    const int h = idx >> 5;
    const int d = (idx & 31) * 8;
    *reinterpret_cast<uint4*>(&smQ[h][d]) = __ldg(reinterpret_cast<const uint4*>(q_ptr + h * HD + d));
  }
  __syncthreads();

  float m_hi = -1e30f, l_hi = 0.0f;
  float m_lo = -1e30f, l_lo = 0.0f;
  float acc[8][4];
#pragma unroll
  for (int n = 0; n < 8; ++n) acc[n][0] = acc[n][1] = acc[n][2] = acc[n][3] = 0.0f;

  const int d_base = warp_id * 64;

  uint2 next_k[4], next_v[4];
  float next_ks[4], next_vs[4];
  auto fetch = [&](int t0) {
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int at = t0 + warp_id * 4 + r;
      if (at >= n_attend) continue;
      const int pos = use_sel ? __ldg(sel_row + at) : (start_pos + at);
      const uint8_t* row = kv + size_t(pos)*528;
      const float* scales = reinterpret_cast<const float*>(row+512);
      next_ks[r] = __ldg(scales + (lane>>4));
      next_vs[r] = __ldg(scales + 2 + (lane>>4));
      next_k[r] = __ldg(reinterpret_cast<const uint2*>(row+lane*8));
      next_v[r] = __ldg(reinterpret_cast<const uint2*>(row+256+lane*8));
    }
  };
  fetch(0);
  for (int t0 = 0; t0 < n_attend; t0 += BKV) {
    const int nt = (n_attend - t0 < BKV) ? (n_attend - t0) : BKV;
#pragma unroll
    for (int r = 0; r < 4; ++r) {
      const int ti = warp_id * 4 + r;
      const int d = lane * 8;
      uint4 k_bf16 = {}, v_bf16 = {};
      if (ti < nt) {
        const float ks = next_ks[r], vs = next_vs[r];
        const uint2 k8 = next_k[r], v8 = next_v[r];
        const uint8_t* kb = reinterpret_cast<const uint8_t*>(&k8);
        const uint8_t* vb = reinterpret_cast<const uint8_t*>(&v8);
        __nv_bfloat16* ko = reinterpret_cast<__nv_bfloat16*>(&k_bf16);
        __nv_bfloat16* vo = reinterpret_cast<__nv_bfloat16*>(&v_bf16);
#pragma unroll
        for (int j = 0; j < 8; ++j) {
          __nv_fp8_e4m3 fk, fv;
          fk.__x = kb[j];
          fv.__x = vb[j];
          ko[j] = __float2bfloat16((float)fk * ks);
          vo[j] = __float2bfloat16((float)fv * vs);
        }
      }
      *reinterpret_cast<uint4*>(&smK[ti][d]) = k_bf16;
      const __nv_bfloat16* vo = reinterpret_cast<const __nv_bfloat16*>(&v_bf16);
#pragma unroll
      for (int j = 0; j < 8; ++j)
        smVT[d + j][ti] = vo[j];
    }
    fetch(t0 + BKV);
    __syncthreads();

    __shared__ uint4 prob[32];
    __shared__ float4 correction[32];
    if (!warp_id) {
    float s00 = 0.0f, s01 = 0.0f, s02 = 0.0f, s03 = 0.0f;
    float s10 = 0.0f, s11 = 0.0f, s12 = 0.0f, s13 = 0.0f;
#pragma unroll
    for (int k = 0; k < HD; k += 16) {
      uint32_t a0 = *reinterpret_cast<const uint32_t*>(&smQ[gid][k + tid4 * 2]);
      uint32_t a1 = *reinterpret_cast<const uint32_t*>(&smQ[gid + 8][k + tid4 * 2]);
      uint32_t a2 = *reinterpret_cast<const uint32_t*>(&smQ[gid][k + 8 + tid4 * 2]);
      uint32_t a3 = *reinterpret_cast<const uint32_t*>(&smQ[gid + 8][k + 8 + tid4 * 2]);
      {
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[gid][k + tid4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[gid][k + 8 + tid4 * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s00), "+f"(s01), "+f"(s02), "+f"(s03)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      {
        uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smK[gid + 8][k + tid4 * 2]);
        uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smK[gid + 8][k + 8 + tid4 * 2]);
        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(s10), "+f"(s11), "+f"(s12), "+f"(s13)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
    }

    const int c0 = tid4 * 2;
    const int c1 = c0 + 1;
    const int c2 = 8 + tid4 * 2;
    const int c3 = c2 + 1;
    s00 = (c0 < nt) ? s00 * scale : -1e30f;
    s01 = (c1 < nt) ? s01 * scale : -1e30f;
    s10 = (c2 < nt) ? s10 * scale : -1e30f;
    s11 = (c3 < nt) ? s11 * scale : -1e30f;
    s02 = (c0 < nt) ? s02 * scale : -1e30f;
    s03 = (c1 < nt) ? s03 * scale : -1e30f;
    s12 = (c2 < nt) ? s12 * scale : -1e30f;
    s13 = (c3 < nt) ? s13 * scale : -1e30f;

    float rmax_hi = fmaxf(fmaxf(s00, s01), fmaxf(s10, s11));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 1));
    rmax_hi = fmaxf(rmax_hi, __shfl_xor_sync(0xffffffff, rmax_hi, 2));
    float rmax_lo = fmaxf(fmaxf(s02, s03), fmaxf(s12, s13));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 1));
    rmax_lo = fmaxf(rmax_lo, __shfl_xor_sync(0xffffffff, rmax_lo, 2));

    float new_m_hi = fmaxf(m_hi, rmax_hi);
    float new_m_lo = fmaxf(m_lo, rmax_lo);
    float corr_hi = expf(m_hi - new_m_hi);
    float corr_lo = expf(m_lo - new_m_lo);
    m_hi = new_m_hi;
    m_lo = new_m_lo;

    float p00 = (c0 < nt) ? expf(s00 - m_hi) : 0.0f;
    float p01 = (c1 < nt) ? expf(s01 - m_hi) : 0.0f;
    float p10 = (c2 < nt) ? expf(s10 - m_hi) : 0.0f;
    float p11 = (c3 < nt) ? expf(s11 - m_hi) : 0.0f;
    float p02 = (c0 < nt) ? expf(s02 - m_lo) : 0.0f;
    float p03 = (c1 < nt) ? expf(s03 - m_lo) : 0.0f;
    float p12 = (c2 < nt) ? expf(s12 - m_lo) : 0.0f;
    float p13 = (c3 < nt) ? expf(s13 - m_lo) : 0.0f;

    float rsum_hi = p00 + p01 + p10 + p11;
    rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 1);
    rsum_hi += __shfl_xor_sync(0xffffffff, rsum_hi, 2);
    float rsum_lo = p02 + p03 + p12 + p13;
    rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 1);
    rsum_lo += __shfl_xor_sync(0xffffffff, rsum_lo, 2);

    l_hi = l_hi * corr_hi + rsum_hi;
    l_lo = l_lo * corr_lo + rsum_lo;

    uint32_t pa0 = ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(p01)) << 16) | __bfloat16_as_ushort(__float2bfloat16(p00));
    uint32_t pa1 = ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(p03)) << 16) | __bfloat16_as_ushort(__float2bfloat16(p02));
    uint32_t pa2 = ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(p11)) << 16) | __bfloat16_as_ushort(__float2bfloat16(p10));
    uint32_t pa3 = ((uint32_t)__bfloat16_as_ushort(__float2bfloat16(p13)) << 16) | __bfloat16_as_ushort(__float2bfloat16(p12));


      prob[lane]=make_uint4(pa0,pa1,pa2,pa3);
      correction[lane]=make_float4(corr_hi,corr_lo,l_hi,l_lo);
    }
    __syncthreads();
    const uint4 probs=prob[lane];
    const float4 corrections=correction[lane];
    const uint32_t pa0=probs.x, pa1=probs.y, pa2=probs.z, pa3=probs.w;
    const float corr_hi=corrections.x, corr_lo=corrections.y;
    l_hi=corrections.z;
    l_lo=corrections.w;
#pragma unroll
    for (int n = 0; n < 8; ++n) {
      acc[n][0] *= corr_hi;
      acc[n][1] *= corr_hi;
      acc[n][2] *= corr_lo;
      acc[n][3] *= corr_lo;
    }

#pragma unroll
    for (int n = 0; n < 8; ++n) {
      const int d_row = d_base + n * 8 + gid;
      uint32_t b0 = *reinterpret_cast<const uint32_t*>(&smVT[d_row][tid4 * 2]);
      uint32_t b1 = *reinterpret_cast<const uint32_t*>(&smVT[d_row][8 + tid4 * 2]);
      asm volatile(
          "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
          "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
          : "+f"(acc[n][0]), "+f"(acc[n][1]), "+f"(acc[n][2]), "+f"(acc[n][3])
          : "r"(pa0), "r"(pa1), "r"(pa2), "r"(pa3), "r"(b0), "r"(b1));
    }
    __syncthreads();
  }

  const float inv_hi = (l_hi > 0.0f) ? (1.0f / l_hi) : 0.0f;
  const float inv_lo = (l_lo > 0.0f) ? (1.0f / l_lo) : 0.0f;
  __nv_bfloat16* o_ptr = out + (int64_t)b * NH * HD;
#pragma unroll
  for (int n = 0; n < 8; ++n) {
    const int d0 = d_base + n * 8 + tid4 * 2;
    o_ptr[gid * HD + d0]           = __float2bfloat16(acc[n][0] * inv_hi);
    o_ptr[gid * HD + d0 + 1]       = __float2bfloat16(acc[n][1] * inv_hi);
    o_ptr[(gid + 8) * HD + d0]     = __float2bfloat16(acc[n][2] * inv_lo);
    o_ptr[(gid + 8) * HD + d0 + 1] = __float2bfloat16(acc[n][3] * inv_lo);
  }
}

extern "C" __global__ void __launch_bounds__(256) s8_ix_score(
    const __nv_bfloat16* query, const __nv_bfloat16* weights, const uint8_t* cache,
    const int* positions, int max_seq, int offset, int count, unsigned* scores) {
  constexpr int BQ = 32;
  constexpr int BK = 32;
  constexpr int D = 128;

  const int q_block = blockIdx.y * BQ;
  const int tid = threadIdx.x;
  const int warp = tid >> 5;
  const int lane = tid & 31;
  const int gid = lane >> 2;
  const int tid4 = lane & 3;

  int max_end = 0;

  for (int i = 0; i < BQ; ++i) {
    int qi = q_block + i;
    if (qi < count) {
      int e = (*positions + offset + qi) + 1;
      if (e > max_end) max_end = e;
    }
  }
  if (max_end <= 2048) return;

  __shared__ __nv_bfloat16 smQ[BQ * 4][D + 8];
  __shared__ __nv_bfloat16 smK[BK][D + 8];

  for (int idx = tid; idx < (BQ * 4 * D) / 8; idx += 256) {
    int r = idx >> 4;
    int d = (idx & 15) * 8;
    int qi = q_block + (r >> 2);
    uint4 v = {};
    if (qi < count) {
      int b = offset + qi;
      v = __ldg(reinterpret_cast<const uint4*>(query + ((int64_t)b * 4 + (r & 3)) * D + d));
    }
    *reinterpret_cast<uint4*>(&smQ[r][d]) = v;
  }

  const int my_q_local = q_block + warp * 4;
  const int q_lo = my_q_local + (gid >> 2);
  const int q_hi = my_q_local + 2 + (gid >> 2);
  const int h_idx = gid & 3;
  const float w_lo = (q_lo < count) ? float(weights[(offset + q_lo) * 4 + h_idx]) : 0.0f;
  const float w_hi = (q_hi < count) ? float(weights[(offset + q_hi) * 4 + h_idx]) : 0.0f;
  const int end_lo = (q_lo < count) ? ((*positions + offset + q_lo) + 1) : 0;
  const int end_hi = (q_hi < count) ? ((*positions + offset + q_hi) + 1) : 0;
  const bool need_lo = (end_lo > 2048);
  const bool need_hi = (end_hi > 2048);

  __syncthreads();


  const int row0 = warp * 16 + gid;
  const int row1 = warp * 16 + gid + 8;

  unsigned frag[8][4];
#pragma unroll
  for (int k=0;k<D;k+=16) {
        frag[k/16][0] = *reinterpret_cast<const uint32_t*>(&smQ[row0][k + tid4 * 2]);
        frag[k/16][1] = *reinterpret_cast<const uint32_t*>(&smQ[row1][k + tid4 * 2]);
        frag[k/16][2] = *reinterpret_cast<const uint32_t*>(&smQ[row0][k + 8 + tid4 * 2]);
        frag[k/16][3] = *reinterpret_cast<const uint32_t*>(&smQ[row1][k + 8 + tid4 * 2]);
  }
  for (int p0 = blockIdx.x * BK; p0 < max_end; p0 += gridDim.x * BK) {
    const int np = (max_end - p0 < BK) ? (max_end - p0) : BK;
    for (int idx = tid; idx < (BK * D) / 8; idx += 256) {
      int r = idx >> 4;
      int d = (idx & 15) * 8;
      uint4 v = {};
      if (r < np) {
        const auto* key = cache + size_t(p0+r)*132;
        const float scale = *reinterpret_cast<const float*>(key+128);
        const auto* words = reinterpret_cast<const unsigned*>(key+d);
        auto* dst = reinterpret_cast<__nv_bfloat162*>(&v);
        #pragma unroll
        for (int i=0; i<2; ++i) {
          const unsigned w=__ldg(words+i);
          #pragma unroll
          for (int j=0;j<2;j++) {
            const __half2 packed=__nv_cvt_fp8x2_to_halfraw2(
                static_cast<__nv_fp8x2_storage_t>(w>>(16*j)), __NV_E4M3);
            const float2 f=__half22float2(packed);
            dst[2*i+j]=__floats2bfloat162_rn(f.x*scale,f.y*scale);
          }
        }
      }
      *reinterpret_cast<uint4*>(&smK[r][d]) = v;
    }
    __syncthreads();

#pragma unroll
    for (int nt = 0; nt < 4; ++nt) {
      const int k_off = nt * 8;
      if (k_off >= np) break;
      float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
#pragma unroll
      for (int k = 0; k < D; k += 16) {
        const uint32_t a0 = frag[k/16][0];
        const uint32_t a1 = frag[k/16][1];
        const uint32_t a2 = frag[k/16][2];
        const uint32_t a3 = frag[k/16][3];
        uint32_t b0, b1;
        const unsigned addr=__cvta_generic_to_shared(&smK[k_off+(lane&7)][k+((lane&8)?8:0)]);
        asm volatile("ldmatrix.sync.aligned.m8n8.x2.shared.b16 {%0,%1}, [%2];"
                     : "=r"(b0), "=r"(b1) : "r"(addr));

        asm volatile(
            "mma.sync.aligned.m16n8k16.row.col.f32.bf16.bf16.f32 "
            "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};\n"
            : "+f"(d0), "+f"(d1), "+f"(d2), "+f"(d3)
            : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(b0), "r"(b1));
      }
      float s0 = fmaxf(0.0f, d0) * w_lo;
      float s1 = fmaxf(0.0f, d1) * w_lo;
      float s2 = fmaxf(0.0f, d2) * w_hi;
      float s3 = fmaxf(0.0f, d3) * w_hi;
      s0 += __shfl_xor_sync(0xffffffff, s0, 4); s0 += __shfl_xor_sync(0xffffffff, s0, 8);
      s1 += __shfl_xor_sync(0xffffffff, s1, 4); s1 += __shfl_xor_sync(0xffffffff, s1, 8);
      s2 += __shfl_xor_sync(0xffffffff, s2, 4); s2 += __shfl_xor_sync(0xffffffff, s2, 8);
      s3 += __shfl_xor_sync(0xffffffff, s3, 4); s3 += __shfl_xor_sync(0xffffffff, s3, 8);

      if (h_idx == 0) {
        int c0 = p0 + k_off + tid4 * 2;
        int c1 = c0 + 1;
        if (need_lo) {
          if (c0 < end_lo) {
            unsigned u = __float_as_uint(s0 == 0.f ? 0.f : s0);
            scores[(int64_t)q_lo * max_seq + c0] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
          }
          if (c1 < end_lo) {
            unsigned u = __float_as_uint(s1 == 0.f ? 0.f : s1);
            scores[(int64_t)q_lo * max_seq + c1] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
          }
        }
        if (need_hi) {
          if (c0 < end_hi) {
            unsigned u = __float_as_uint(s2 == 0.f ? 0.f : s2);
            scores[(int64_t)q_hi * max_seq + c0] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
          }
          if (c1 < end_hi) {
            unsigned u = __float_as_uint(s3 == 0.f ? 0.f : s3);
            scores[(int64_t)q_hi * max_seq + c1] = u ^ ((u >> 31) ? ~0u : 0x80000000u);
          }
        }
      }
    }
    __syncthreads();
  }
}
