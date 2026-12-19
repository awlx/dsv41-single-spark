#pragma once
#include <cuda_runtime.h>
#include <cub/block/block_radix_sort.cuh>

namespace nano_sample {
constexpr int vocab = 262144;
struct Rule {
    unsigned long long base;
    double temperature, top_p, min_log;
    int k;
    int pad;
};
struct Batch { Rule rows[8]; };

// Stable sorting preserves the smaller token ID on equal scores.
template<int stage>
__global__ void reduce(const float* logits, const int* src, int* dst) {
    constexpr int width = stage == 2 ? 1 : 4;
    using Sort = cub::BlockRadixSort<float,256,width,int>;
    __shared__ typename Sort::TempStorage temp;
    int row = blockIdx.y;
    int ids[width];
    float scores[width];
    for (int i=0;i<width;++i) {
        int index = blockIdx.x*1024 + threadIdx.x*width+i;
        ids[i] = stage == 0 ? index : src[row*(stage == 1 ? 8192 : 256)+index];
        scores[i] = logits[row*vocab+ids[i]];
    }
    Sort(temp).SortDescending(scores, ids);
    if (threadIdx.x*width < 32)
        for (int i=0;i<width;++i)
            dst[(row*gridDim.x+blockIdx.x)*32+threadIdx.x*width+i] = ids[i];
}

__device__ double uniform(unsigned long long x) {
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return double((x ^ (x >> 31)) >> 11) * 0x1p-53 + 0x1p-54;
}

__global__ void draw(const float* logits, const int* ids, Batch batch, int* out) {
    const int row = blockIdx.x;
    const Rule rule = batch.rows[row];
    ids += row*32;
    logits += row*vocab;
    double scaled[32], p[32], sums[8] = {};
    for (int j=0;j<rule.k;++j) {
        scaled[j] = double(logits[ids[j]]) / fmax(rule.temperature, 1e-6);
        if (!isfinite(scaled[j])) { out[row] = -1; return; }
        p[j] = exp(scaled[j]-scaled[0]);
        if (j < (rule.k & ~7)) sums[j&7] += p[j];
    }
    double total = ((sums[0]+sums[1])+(sums[2]+sums[3]))+((sums[4]+sums[5])+(sums[6]+sums[7]));
    for (int j=rule.k&~7;j<rule.k;++j) total += p[j];
    double cum = 0, best = -INFINITY;
    int winner = ids[0];
    for (int j=0;j<rule.k;++j) {
        if (scaled[j] < scaled[0]+rule.min_log) break;
        double score = scaled[j]-log(-log(uniform(rule.base ^ ids[j])));
        if (score > best) { best=score; winner=ids[j]; }
        cum += p[j]/total;
        if (rule.top_p > 0 && rule.top_p < 1 && cum >= rule.top_p) break;
    }
    out[row] = winner;
}
}

extern "C" int nano_sample_rows(float* logits, const nano_sample::Rule* rules,
                                 int* out, int n, cudaStream_t stream) {
    using namespace nano_sample;
    if (n < 1 || n > 8) return cudaErrorInvalidValue;
    Batch batch{};
    for (int i=0;i<n;++i) {
        if (rules[i].k < 1 || rules[i].k > 32) return cudaErrorInvalidValue;
        batch.rows[i] = rules[i];
    }
    // Reuse the unused half of the target's 16-row score buffer.
    int* a = reinterpret_cast<int*>(logits+8*vocab);
    int* b = a+8192*n;
    reduce<0><<<dim3(256,n),256,0,stream>>>(logits,nullptr,a);
    reduce<1><<<dim3(8,n),256,0,stream>>>(logits,a,b);
    reduce<2><<<dim3(1,n),256,0,stream>>>(logits,b,a);
    draw<<<n,1,0,stream>>>(logits,a,batch,out);
    return cudaGetLastError();
}
