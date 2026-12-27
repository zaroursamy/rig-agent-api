#include <metal_stdlib>
using namespace metal;

inline float logistic(float x) { return 1.f / (1.f + exp(-x)); }

// One SIMD group owns a value column. Store [head, value, key] so
// consecutive lanes read consecutive float4s. No state writes between tokens.
kernel void delta(device const float4 *qkv [[buffer(0)]],
                  device const float *ba [[buffer(1)]],
                  device const float *bias [[buffer(2)]],
                  device const float *a [[buffer(3)]],
                  device const float4 *prev [[buffer(4)]],
                  device float4 *next [[buffer(5)]],
                  device float *rows [[buffer(6)]],
                  constant uint &count [[buffer(7)]],
                  uint tid [[thread_position_in_grid]],
                  ushort lane [[thread_index_in_simdgroup]]) {
    uint col = tid / 32, h = col / 128;
    float4 state = prev[tid];
    for (uint i = 0; i < count; ++i) {
        uint off = i * 2048 + (h % 16) * 32 + lane;
        float4 q = qkv[off], k = qkv[off + 512];
        q *= rsqrt(simd_sum(dot(q,q)) + 1e-6f) * rsqrt(128.f);
        k *= rsqrt(simd_sum(dot(k,k)) + 1e-6f);
        float alpha = ba[i * 64 + 32 + h] + bias[h];
        state *= exp((max(alpha, 0.f) + log(1.f + exp(-abs(alpha)))) * a[h]);
        float v = qkv[i * 2048 + 1024 + col / 4][col % 4];
        float diff = (v - simd_sum(dot(state,k))) * logistic(ba[i * 64 + h]);
        state += k * diff;
        float y = simd_sum(dot(state,q));
        if (lane == 0) rows[i * 4096 + col] = y;
    }
    next[tid] = state;
}

// One SIMD group per head, with a sigmoid (not SiLU) on the Z projection.
kernel void norm_gate(device const float4 *rows [[buffer(0)]],
                      device const float4 *w [[buffer(1)]],
                      device const float4 *qkvz [[buffer(2)]],
                      device float4 *out [[buffer(3)]],
                      uint i [[thread_position_in_grid]]) {
    float4 x = rows[i];
    float4 z = qkvz[(i / 1024) * 3072 + 2048 + i % 1024];
    out[i] = x * rsqrt(simd_sum(dot(x,x)) / 128.f + 1e-6f)
             * w[i % 32] / (1.f + exp(-z));
}

kernel void swiglu(device const float *gate [[buffer(0)]],
                   device const float *up [[buffer(1)]],
                   device float *out [[buffer(2)]],
                   uint i [[thread_position_in_grid]]) {
    out[i] = gate[i] * logistic(gate[i]) * up[i];
}

// Each of the four streams has its own RMS weights.
kernel void stream_norm(device const float *x [[buffer(0)]],
                        device const float *w [[buffer(1)]],
                        device float *out [[buffer(2)]],
                        uint row [[threadgroup_position_in_grid]],
                        uint t [[thread_index_in_threadgroup]]) {
    threadgroup float partial[8];
    float sum = 0;
    for (uint j = t; j < 2048; j += 256) {
        float v = x[row * 2048 + j];
        sum += v*v;
    }
    sum = simd_sum(sum);
    if (t % 32 == 0) partial[t / 32] = sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float scale = rsqrt(simd_sum(t % 32 < 8 ? partial[t % 32] : 0.f) / 2048.f + 1e-6f);
    for (uint j = t; j < 2048; j += 256)
        out[row * 2048 + j] = x[row * 2048 + j] * scale * w[(row % 4) * 2048 + j];
}
