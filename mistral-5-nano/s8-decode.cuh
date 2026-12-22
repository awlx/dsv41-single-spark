// SPDX-License-Identifier: Apache-2.0
// Packed decode layouts from gunjoh001/mistral5-nano-dgx-spark-lossless
// e97f9bbc (Apache-2.0). Modified: renamed, and the head bound is computed
// from the stored codes so that the production loader stays unchanged.
#pragma once
namespace s8 {
constexpr int mx_tile_rows = 128;
template <int ROWS, bool SCALE>
__device__ __forceinline__ size_t mx_row(int n, int K) {
    if constexpr (!ROWS) return (size_t)n * (SCALE ? K >> 5 : K);
    const int first = n & -ROWS;
    return (size_t)first * (K + (K >> 5)) + (n - first) * (SCALE ? 16 : 512);
}

template <int ROWS, bool SCALE>
__device__ __forceinline__ int mx_step(int c16) {
    if constexpr (!ROWS) return SCALE ? c16 >> 1 : c16;
    constexpr int stride = ROWS * (SCALE ? 528 : 33);
    return (c16 >> 5) * stride + (SCALE ? (c16 & 31) >> 1 : c16 & 31);
}

template <bool OUT_F32, int PLANE = 0>
__device__ __forceinline__ void mxfp8_gemv_m4_row(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q_row,
    const uint8_t* __restrict__ W_s_row,
    void* __restrict__ Y,
    int out_n, int out_stride, int K, int lane
) {
    int K16 = K >> 4;
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q_row);
    const uint4* x8_0 = reinterpret_cast<const uint4*>(X);
    const uint4* x8_1 = reinterpret_cast<const uint4*>(X + (size_t)1 * K);
    const uint4* x8_2 = reinterpret_cast<const uint4*>(X + (size_t)2 * K);
    const uint4* x8_3 = reinterpret_cast<const uint4*>(X + (size_t)3 * K);
    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    auto proc_c16 = [&](int c16, uint4 qv, float scale) __attribute__((always_inline)) {
        uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float l0 = 0.0f, l1 = 0.0f, l2 = 0.0f, l3 = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 x0 = __ldg(x8_0 + (c16 << 1) + half);
            uint4 x1 = __ldg(x8_1 + (c16 << 1) + half);
            uint4 x2 = __ldg(x8_2 + (c16 << 1) + half);
            uint4 x3 = __ldg(x8_3 + (c16 << 1) + half);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&x0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&x1);
            const __nv_bfloat162* p2 = reinterpret_cast<const __nv_bfloat162*>(&x2);
            const __nv_bfloat162* p3 = reinterpret_cast<const __nv_bfloat162*>(&x3);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t word = qw[half * 2 + (i >> 1)];
                __nv_fp8x2_e4m3 f2;
                f2.__x = (uint16_t)((word >> ((i & 1) * 16)) & 0xFFFFu);
                float2 w2 = (float2)f2;
                float2 v0 = __bfloat1622float2(p0[i]);
                float2 v1 = __bfloat1622float2(p1[i]);
                float2 v2 = __bfloat1622float2(p2[i]);
                float2 v3 = __bfloat1622float2(p3[i]);
                l0 = fmaf(v0.x, w2.x, l0); l0 = fmaf(v0.y, w2.y, l0);
                l1 = fmaf(v1.x, w2.x, l1); l1 = fmaf(v1.y, w2.y, l1);
                l2 = fmaf(v2.x, w2.x, l2); l2 = fmaf(v2.y, w2.y, l2);
                l3 = fmaf(v3.x, w2.x, l3); l3 = fmaf(v3.y, w2.y, l3);
            }
        }
        a0 = fmaf(l0, scale, a0);
        a1 = fmaf(l1, scale, a1);
        a2 = fmaf(l2, scale, a2);
        a3 = fmaf(l3, scale, a3);
    };
    int c16 = lane;
    if (c16 < K16) {
        uint4 q_cur = __ldcs(wq16 + mx_step<PLANE, false>(c16));
        float s_cur = e8m0_to_f32(__ldcs(W_s_row + mx_step<PLANE, true>(c16)));
        for (; c16 + 32 < K16; c16 += 32) {
            uint4 q_nxt = __ldcs(wq16 + mx_step<PLANE, false>(c16 + 32));
            float s_nxt = e8m0_to_f32(__ldcs(W_s_row + mx_step<PLANE, true>(c16 + 32)));
            proc_c16(c16, q_cur, s_cur);
            q_cur = q_nxt; s_cur = s_nxt;
        }
        proc_c16(c16, q_cur, s_cur);
    }
    float outs[4] = { warp_sum(a0), warp_sum(a1), warp_sum(a2), warp_sum(a3) };
    if (lane == 0) {
        #pragma unroll
        for (int m = 0; m < 4; ++m) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * out_stride + out_n] = outs[m];
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * out_stride + out_n] = f32_to_bf16(outs[m]);
        }
    }
}

template <bool OUT_F32, int MC, int PLANE = 0>
__device__ __forceinline__ void mxfp8_gemv_mc_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    void* __restrict__ Y,
    int N, int K, int first_row = 0
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int n = blockIdx.x * (blockDim.x >> 5) + warp_id - first_row;
    if (n >= N) return;
    if constexpr (MC == 4) {
        mxfp8_gemv_m4_row<OUT_F32, PLANE>(X, W_q + mx_row<PLANE, false>(n, K), W_s + mx_row<PLANE, true>(n, K), Y, n, N, K, lane);
        return;
    }
    int K16 = K >> 4;
    const uint4* wq16 = reinterpret_cast<const uint4*>(W_q + mx_row<PLANE, false>(n, K));
    const uint8_t* ws_row = W_s + mx_row<PLANE, true>(n, K);
    const uint4* xptrs[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) xptrs[m] = reinterpret_cast<const uint4*>(X + (size_t)m * K);
    float acc[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) acc[m] = 0.0f;
    auto proc_mc = [&](int c16, uint4 qv, float scale) __attribute__((always_inline)) {
        uint32_t qw[4] = { qv.x, qv.y, qv.z, qv.w };
        float loc[MC];
        #pragma unroll
        for (int m = 0; m < MC; ++m) loc[m] = 0.0f;
        #pragma unroll
        for (int half = 0; half < 2; ++half) {
            uint4 xv[MC];
            #pragma unroll
            for (int m = 0; m < MC; ++m) xv[m] = __ldg(xptrs[m] + (c16 << 1) + half);
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t word = qw[half * 2 + (i >> 1)];
                __nv_fp8x2_e4m3 f2;
                f2.__x = (uint16_t)((word >> ((i & 1) * 16)) & 0xFFFFu);
                float2 w2 = (float2)f2;
                #pragma unroll
                for (int m = 0; m < MC; ++m) {
                    const __nv_bfloat162* xp = reinterpret_cast<const __nv_bfloat162*>(&xv[m]);
                    float2 v2 = __bfloat1622float2(xp[i]);
                    loc[m] = fmaf(v2.x, w2.x, loc[m]);
                    loc[m] = fmaf(v2.y, w2.y, loc[m]);
                }
            }
        }
        #pragma unroll
        for (int m = 0; m < MC; ++m) acc[m] = fmaf(loc[m], scale, acc[m]);
    };
    int c16 = lane;
    if (c16 < K16) {
        uint4 q_cur = __ldcs(wq16 + mx_step<PLANE, false>(c16));
        float s_cur = e8m0_to_f32(__ldcs(ws_row + mx_step<PLANE, true>(c16)));
        for (; c16 + 32 < K16; c16 += 32) {
            uint4 q_nxt = __ldcs(wq16 + mx_step<PLANE, false>(c16 + 32));
            float s_nxt = e8m0_to_f32(__ldcs(ws_row + mx_step<PLANE, true>(c16 + 32)));
            proc_mc(c16, q_cur, s_cur);
            q_cur = q_nxt; s_cur = s_nxt;
        }
        proc_mc(c16, q_cur, s_cur);
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = warp_sum(acc[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n] = f32_to_bf16(s);
        }
    }
}

template <bool OUT_F32, int MC, int PLANE = 0>
__device__ __forceinline__ void mxfp8_gemv_r2_impl(
    const __nv_bfloat16* __restrict__ X,
    const uint8_t* __restrict__ W_q,
    const uint8_t* __restrict__ W_s,
    void* __restrict__ Y,
    int N, int K
) {
    int warp_id = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    int g = blockIdx.x * (blockDim.x >> 5) + warp_id;
    int n0 = 2 * g;
    int n1 = n0 + 1;
    if (n1 >= N) return;
    int K16 = K >> 4;
    const uint4* wq0 = reinterpret_cast<const uint4*>(W_q + mx_row<PLANE, false>(n0, K));
    const uint4* wq1 = reinterpret_cast<const uint4*>(W_q + mx_row<PLANE, false>(n1, K));
    const uint8_t* ws0 = W_s + mx_row<PLANE, true>(n0, K);
    const uint8_t* ws1 = W_s + mx_row<PLANE, true>(n1, K);
    float acc0[MC], acc1[MC];
    #pragma unroll
    for (int m = 0; m < MC; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }
    const uint4* xbase = reinterpret_cast<const uint4*>(X);
    int K8 = K >> 3;
    auto proc = [&](int c16, uint4 qv0, float sc0, uint4 qv1, float sc1) __attribute__((always_inline)) {
        float wf0[16], wf1[16];
        {
            uint32_t qw[4] = { qv0.x, qv0.y, qv0.z, qv0.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t u = qw[i];
                __nv_fp8x2_e4m3 a, b;
                a.__x = (uint16_t)(u & 0xFFFFu);
                b.__x = (uint16_t)(u >> 16);
                float2 d0 = (float2)a, d1 = (float2)b;
                wf0[i * 4 + 0] = d0.x; wf0[i * 4 + 1] = d0.y;
                wf0[i * 4 + 2] = d1.x; wf0[i * 4 + 3] = d1.y;
            }
        }
        {
            uint32_t qw[4] = { qv1.x, qv1.y, qv1.z, qv1.w };
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                uint32_t u = qw[i];
                __nv_fp8x2_e4m3 a, b;
                a.__x = (uint16_t)(u & 0xFFFFu);
                b.__x = (uint16_t)(u >> 16);
                float2 d0 = (float2)a, d1 = (float2)b;
                wf1[i * 4 + 0] = d0.x; wf1[i * 4 + 1] = d0.y;
                wf1[i * 4 + 2] = d1.x; wf1[i * 4 + 3] = d1.y;
            }
        }
        const uint4* xrow = xbase;
        #pragma unroll
        for (int m = 0; m < MC; ++m) {
            uint4 xv0 = __ldg(xrow + (c16 << 1));
            uint4 xv1 = __ldg(xrow + (c16 << 1) + 1);
            const __nv_bfloat162* p0 = reinterpret_cast<const __nv_bfloat162*>(&xv0);
            const __nv_bfloat162* p1 = reinterpret_cast<const __nv_bfloat162*>(&xv1);
            float l0 = 0.0f, l1 = 0.0f;
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v = __bfloat1622float2(p0[i]);
                l0 = fmaf(v.x, wf0[2 * i], l0); l0 = fmaf(v.y, wf0[2 * i + 1], l0);
                l1 = fmaf(v.x, wf1[2 * i], l1); l1 = fmaf(v.y, wf1[2 * i + 1], l1);
            }
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                float2 v = __bfloat1622float2(p1[i]);
                l0 = fmaf(v.x, wf0[8 + 2 * i], l0); l0 = fmaf(v.y, wf0[8 + 2 * i + 1], l0);
                l1 = fmaf(v.x, wf1[8 + 2 * i], l1); l1 = fmaf(v.y, wf1[8 + 2 * i + 1], l1);
            }
            acc0[m] = fmaf(l0, sc0, acc0[m]);
            acc1[m] = fmaf(l1, sc1, acc1[m]);
            xrow += K8;
        }
    };
    int c16 = lane;
    if (c16 < K16) {
        uint4 q0 = __ldcs(wq0 + mx_step<PLANE, false>(c16)); float s0 = e8m0_to_f32(__ldcs(ws0 + mx_step<PLANE, true>(c16)));
        uint4 q1 = __ldcs(wq1 + mx_step<PLANE, false>(c16)); float s1 = e8m0_to_f32(__ldcs(ws1 + mx_step<PLANE, true>(c16)));
        for (; c16 + 32 < K16; c16 += 32) {
            uint4 nq0 = __ldcs(wq0 + mx_step<PLANE, false>(c16 + 32)); float ns0 = e8m0_to_f32(__ldcs(ws0 + mx_step<PLANE, true>(c16 + 32)));
            uint4 nq1 = __ldcs(wq1 + mx_step<PLANE, false>(c16 + 32)); float ns1 = e8m0_to_f32(__ldcs(ws1 + mx_step<PLANE, true>(c16 + 32)));
            proc(c16, q0, s0, q1, s1);
            q0 = nq0; s0 = ns0; q1 = nq1; s1 = ns1;
        }
        proc(c16, q0, s0, q1, s1);
    }
    #pragma unroll
    for (int m = 0; m < MC; ++m) {
        float s = warp_sum(acc0[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n0] = s;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n0] = f32_to_bf16(s);
        }
        float t = warp_sum(acc1[m]);
        if (lane == 0) {
            if constexpr (OUT_F32) reinterpret_cast<float*>(Y)[(size_t)m * N + n1] = t;
            else reinterpret_cast<__nv_bfloat16*>(Y)[(size_t)m * N + n1] = f32_to_bf16(t);
        }
    }
}

__device__ __forceinline__ uint32_t lm_nf4_s8x4(uint32_t q) {
    const uint32_t lo = __byte_perm(0xcebda881u, 0x00f4e9dcu, q);
    const uint32_t hi = __byte_perm(0x2b1f140au, 0x7f5c4738u, q);
    return __byte_perm(lo, hi, 0x3210u | ((q & 0x8888u) >> 1));
}

__device__ __forceinline__ void lm_pack_s8(
    const __nv_bfloat16* row, uint32_t* scratch, float* x_norms, int m, int M
) {
    int t = threadIdx.x;
    float a = 0.f;
    for (int k = t; k < 3072; k += 256) a = fmaxf(a, fabsf(bf16_to_f32(row[k])));
    #pragma unroll
    for (int d = 16; d; d >>= 1) a = fmaxf(a, __shfl_down_sync(0xffffffffu, a, d));
    __shared__ float maxima[8];
    __shared__ float inv;
    if ((t & 31) == 0) maxima[t >> 5] = a;
    __syncthreads();
    if (t == 0) {
        #pragma unroll
        for (int i = 1; i < 8; ++i) a = fmaxf(a, maxima[i]);
        // Extreme rows bypass pruning by giving every candidate an infinite radius.
        if (a < 1.e-16f || a > 1.e16f) {
            x_norms[m] = __int_as_float(0x7f800000);
            a = 0.f;
        }
        inv = a ? 32512.f / a : 0.f;
        scratch[m] = __float_as_uint(a / (32512.f * 127.f));
    }
    __syncthreads();
    for (int k4 = t; k4 < 3072 / 4; k4 += 256) {
        uint32_t high = 0, low = 0;
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int q = __float2int_rn(bf16_to_f32(row[k4 * 4 + i]) * inv);
            const int h = (q + 128) >> 8;
            high |= ((uint32_t)h & 255u) << (8*i);
            low  |= ((uint32_t)q & 255u) << (8*i);
        }
        const int base = 16 + (2 * (k4 / 16) * M + m) * 16 + (k4 % 16);
        scratch[base] = high;
        scratch[base + M * 16] = low;
    }
}

__device__ __forceinline__ void lm_imma(int4& d, uint32_t a, uint32_t b, uint32_t x, uint32_t y) {
    const uint32_t a0 = lm_nf4_s8x4(a), a1 = lm_nf4_s8x4(b);
    const uint32_t a2 = lm_nf4_s8x4(a >> 16), a3 = lm_nf4_s8x4(b >> 16);
    asm volatile("mma.sync.aligned.m16n8k32.row.col.s32.s8.s8.s32 "
                 "{%0,%1,%2,%3}, {%4,%5,%6,%7}, {%8,%9}, {%0,%1,%2,%3};"
                 : "+r"(d.x), "+r"(d.y), "+r"(d.z), "+r"(d.w)
                 : "r"(a0), "r"(a1), "r"(a2), "r"(a3), "r"(x), "r"(y));
}

template<int MaxRows>
__device__ __forceinline__ void lm_nf4_screen(
    const uint32_t* __restrict__ scratch, const uint2* __restrict__ qlo,
    const __half* __restrict__ scales, float* __restrict__ logits,
    float* __restrict__ lb, int V, int M
) {
    const int warp = threadIdx.x / 32, lane = threadIdx.x % 32;
    const int t = lane % 4, r = lane / 4;
    const int first = blockIdx.x * 64;
    const int v = first + warp * 16 + r;
    const uint4* tile_q = reinterpret_cast<const uint4*>(qlo) + (v - r) * 102;
    const uint4* xp = reinterpret_cast<const uint4*>(scratch + 16);
    float4 acc[MaxRows/8] = {};
    // Load contiguous 16-weight slices per lane. Both A and B use the
    // same permutation across k32 tiles, so the integer dot is unchanged.
    // One 128-byte scale block covers rows r and r+8 for four groups.
    // Each group of four token lanes loads the same four scale pairs.
    #pragma unroll 1
    for (int first_g = 0; first_g < 48; first_g += 4) {
        const uint4* p = tile_q + (first_g / 4) * 136;
        const uint4 packed = __ldcs(p + 128 + r);
        #pragma unroll
        for (int offset = 0; offset < 4; ++offset) {
            const int g = first_g + offset;
            const uint4 wv = __ldcs(p + offset * 32 + lane);
            const uint2 wa = make_uint2(wv.x, wv.y);
            const uint2 wb = make_uint2(wv.z, wv.w);
            const uint32_t bits = offset == 0 ? packed.x : offset == 1 ? packed.y : offset == 2 ? packed.z : packed.w;
            const float sa = __half2float(__ushort_as_half(bits & 65535));
            const float sb = __half2float(__ushort_as_half(bits >> 16));
            #pragma unroll
            for (int j = 0; j < MaxRows/8; ++j) {
                // Pad the last MMA fragment by repeating a valid column.
                // These extra columns are discarded before writing logits.
                const int col = min(j * 8 + r, M - 1);
                const uint4* x = xp + g * 8 * M + col * 4 + t;
                const uint4 h = __ldg(x), l = __ldg(x + M * 4);
                int4 d = {};
                lm_imma(d, wa.x, wb.x, h.x, h.y);
                lm_imma(d, wa.y, wb.y, h.z, h.w);
                // 64 * 127 * 32512 < 2^31, including both intermediate sums.
                d.x *= 256; d.y *= 256; d.z *= 256; d.w *= 256;
                lm_imma(d, wa.x, wb.x, l.x, l.y);
                lm_imma(d, wa.y, wb.y, l.z, l.w);
                acc[j].x = fmaf((float)d.x, sa, acc[j].x);
                acc[j].y = fmaf((float)d.y, sa, acc[j].y);
                acc[j].z = fmaf((float)d.z, sb, acc[j].z);
                acc[j].w = fmaf((float)d.w, sb, acc[j].w);
            }
        }
    }
    // Transpose for coalesced stores. One packed maximum per 64 rows
    // supplies the real row that stage 1.5 scores for a safe lower bound.
    __shared__ float tile[MaxRows][68];
    #pragma unroll
    for (int j = 0; j < MaxRows/8; ++j) {
        const int m = j * 8 + 2*t;
        tile[m][warp*16+r] = acc[j].x;
        tile[m+1][warp*16+r] = acc[j].y;
        tile[m][warp*16+r+8] = acc[j].z;
        tile[m+1][warp*16+r+8] = acc[j].w;
    }
    __syncthreads();
    for (int m = warp; m < M; m += 4) {
        float s = __uint_as_float(scratch[m]);
        float a = tile[m][lane] * s, b = tile[m][lane+32] * s;
        const int col = first + lane;
        logits[(size_t)m*V + col] = a;
        logits[(size_t)m*V + col + 32] = b;
        unsigned long long best = ((unsigned long long)float_to_ordered_u32(fmaxf(a,b)) << 32)
                                | (uint32_t)(col + (b > a ? 32 : 0));
        #pragma unroll
        for (int d = 16; d; d >>= 1) {
            auto other = __shfl_down_sync(0xffffffffu, best, d);
            if (other > best) best = other;
        }
        if (lane == 0) atomicMax(reinterpret_cast<unsigned long long*>(lb + 16) + m, best);
    }
}

}

extern "C" __global__ void s8_pack_planes(
    const uint4* __restrict__ q, const uint4* __restrict__ s,
    uint4* __restrict__ packed, int K
) {
    const int first = blockIdx.x * s8::mx_tile_rows;
    const int steps = K / 512;
    const int k = blockIdx.y;
    uint4* dst = packed + (blockIdx.x * steps + k) * (s8::mx_tile_rows * 33);
    for (int i = threadIdx.x; i < s8::mx_tile_rows * 32; i += blockDim.x) {
        const int row = first + i / 32;
        dst[i] = q[(row * steps + k) * 32 + (i & 31)];
    }
    if (threadIdx.x < s8::mx_tile_rows)
        dst[s8::mx_tile_rows * 32 + threadIdx.x] = s[(first + threadIdx.x) * steps + k];
}

#define MX_PLANE(NAME, M, R) \
extern "C" __global__ __launch_bounds__(256, (R == 2 && M >= 8) ? 2 : 1) \
void s8_plane_##NAME(const __nv_bfloat16* __restrict__ x, const uint8_t* __restrict__ packed, \
                         __nv_bfloat16* __restrict__ y, int n, int k) { \
    const uint8_t* scales = packed + s8::mx_tile_rows * 512; \
    if constexpr (R == 2) s8::mxfp8_gemv_r2_impl<false, M, s8::mx_tile_rows>(x, packed, scales, y, n, k); \
    else s8::mxfp8_gemv_mc_impl<false, M, s8::mx_tile_rows>(x, packed, scales, y, n, k); \
}
MX_PLANE(m4, 4, 1)
MX_PLANE(m5, 5, 1)
MX_PLANE(m8, 8, 2)
MX_PLANE(m16, 16, 2)
MX_PLANE(r2_m4, 4, 2)
#undef MX_PLANE

extern "C" __global__ void s8_lm_tile(
    const uint4* __restrict__ row_major, uint4* __restrict__ tiled,
    const __half* __restrict__ scales
) {
    const int g = blockIdx.y * 8 + threadIdx.x / 32;
    const int lane = threadIdx.x % 32;
    const int row = blockIdx.x * 16 + lane / 2;
    // Store each screen lane's two uint2 fragments (wa at old uint2 l,
    // wb at old uint2 l+32) adjacent so the screen issues one uint4 load
    // per group instead of two uint2 loads.
    const uint4 src = __ldg(row_major + (row * 48 + g) * 2 + lane % 2);
    const uint2 a = make_uint2(src.x, src.y);
    const uint2 b = make_uint2(src.z, src.w);
    // Four groups use 128 uint4 weights followed by eight uint4 scale pairs.
    const int base = (blockIdx.x * 12 + g / 4) * 136;
    uint2* dst2 = reinterpret_cast<uint2*>(tiled + base + (g % 4) * 32);
    __half2* pairs = reinterpret_cast<__half2*>(tiled + base + 128) + (g % 4);
    if (lane < 8) {
        const int offset = (blockIdx.x * 16 + lane) * 48 + g;
        pairs[lane * 4] = __halves2half2(scales[offset], scales[offset + 8 * 48]);
    }
    const int old0 = lane * 2;
    auto newpos = [](int idx) -> int {
        return (idx < 32) ? (2 * idx) : (2 * (idx - 32) + 1);
    };
    dst2[newpos(old0)] = a;
    dst2[newpos(old0 + 1)] = b;
}

#define DEF_LM_NF4_S8(M) \
extern "C" __global__ void s8_lm_screen_m##M(const uint32_t* scratch, const uint2* qlo, \
    const __half* scales, float* logits, float* lb, int V, int rows) { \
    s8::lm_nf4_screen<M>(scratch, qlo, scales, logits, lb, V, rows); \
}
DEF_LM_NF4_S8(8)
DEF_LM_NF4_S8(16)
#undef DEF_LM_NF4_S8

// Run after m5_vec_l2_norms_bf16. Rows outside the safe range get an
// infinite norm, so the filter keeps every candidate for them.
extern "C" __global__ void s8_lm_pack(const __nv_bfloat16* x, uint32_t* packed, float* norms, int rows) {
    const int m = blockIdx.x;
    if (m < rows) s8::lm_pack_s8(x + size_t(m)*3072, packed, norms, m, rows);
}

// Radius for the byte LUT that the integer screen uses.
extern "C" __global__ void s8_lm_error(
    const __nv_bfloat16* __restrict__ weights, const uint8_t* __restrict__ codes,
    const __half* __restrict__ scales, float* __restrict__ out, int rows, int width) {
    const int v = blockIdx.x*(blockDim.x>>5)+(threadIdx.x>>5), lane = threadIdx.x&31;
    if (v >= rows) return;
    double err = 0., norm = 0.;
    for (int g=0; g<width/32; ++g) {
        const double x = bf16_to_f32(weights[size_t(v)*width+g*32+lane]);
        const uint32_t pair = codes[size_t(v)*(width/2)+g*16+(lane>>1)];
        const uint32_t code = lane&1 ? pair>>4 : pair&15u;
        const double sc = __half2float(scales[size_t(v)*(width/64)+(g>>1)]);
        const double d = x - double(int8_t(s8::lm_nf4_s8x4(code)))*sc/127.;
        err += d*d;
        norm += x*x;
    }
    #pragma unroll
    for (int d=16; d; d>>=1) {
        err += __shfl_down_sync(0xffffffffu,err,d);
        norm += __shfl_down_sync(0xffffffffu,norm,d);
    }
    if (!lane) {
        const double r = sqrt(err);
        // Covers input rounding, conversion and FP32 accumulation.
        out[v] = float(r + 0.0012*(sqrt(norm)+r) + 1.e-5);
    }
}
