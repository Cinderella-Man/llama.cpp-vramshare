// Compressed all-reduce over CUDA P2P (GGML_CUDA_ALLREDUCE=q8), see allreduce-q8.cuh.
//
// Per call, on every device's stream: q8_push (the stretches other cards own, compressed into their staging, then a
// flag per owner), q8_reduce (this card's stretch: wait for every card's flag, add, compress the sum once, keep its
// decoded value here and send it compressed to every other card, then a flag per card), q8_gather (wait for every
// owner's flag, decode their stretches). A warp handles 128 values (4 per lane); a scale block is 8 lanes.
//
// Ordering: a card writes into an owner's staging only after its previous call's gather, which waited for every
// owner's flag of that call, which each owner raises after it finished reading its staging; so one staging buffer per
// source is enough. The same holds for the decoded sums an owner sends. Flags carry the call number, read from a
// counter in each device's memory that q8_gather's last block advances.

#include "allreduce-q8.cuh"

#include <cuda_fp16.h>
#include <string>
#include <vector>

#define Q8_MAXDEV GGML_CUDA_MAX_DEVICES
#define Q8_NT 256
#define Q8_BLOCKS 128
#define Q8_RING_BLOCKS 64  // at most one block per SM: the ring kernel's blocks wait across devices

struct q8_peers {
    int8_t *   stg[Q8_MAXDEV];   // device d's staging: [n sources][cap] int8
    __half *   sstg[Q8_MAXDEV];  // its scales: [n sources][cap / 32]
    int8_t *   sum[Q8_MAXDEV];   // device d's compressed sums from the owners: [cap]
    __half *   ssum[Q8_MAXDEV];  // their scales: [cap / 32]
    unsigned * rs[Q8_MAXDEV];    // device d's flags from each source: [n]
    unsigned * ag[Q8_MAXDEV];    // device d's flags from each owner: [n]
};

// Ring variant (GGML_CUDA_AR_Q8_RING=1, the default): one direction 0 -> 1 -> ... -> 0, the pattern under which the
// CPU's P2P fabric moves the most (19 GB/s against 14 for every direction at once on an X570 with three RTX 3090s).
struct q8_ring_peers {
    int8_t *   slot[Q8_MAXDEV];   // device d's receive slots: [2 parities][2 (n - 1) steps][rcap] int8
    __half *   sslot[Q8_MAXDEV];  // their scales: [2][2 (n - 1)][rcap / 32]
    unsigned * flag[Q8_MAXDEV];   // device d's step flags, written by its left neighbour: [2 (n - 1)]
};

struct ggml_cuda_ar_q8 {
    int                  n = 0;
    std::vector<int>     devices;
    int64_t              cap = 0;  // elements the staging holds
    q8_peers             p = {};
    unsigned *           ctr[Q8_MAXDEV] = {};  // per device: [0] calls done, [1..3] last-block counters, [4..20) ring's
    int                  mode = 0;     // 0 owner (one kernel, packed), 1 ring, 2 owner3 (three kernels)
    bool                 ring = false;
    int                  bits = 8;  // GGML_CUDA_AR_Q8_BITS: 8 or 4 (ring only)
    int                  rot = 1;   // GGML_CUDA_AR_Q8_ROTATE: rotate each 32-value block before coding (owner; default)
    int64_t              rcap = 0;  // values per ring slot (one chunk)
    q8_ring_peers        r = {};
};

static __device__ __forceinline__ unsigned q8_ld_acquire(const unsigned * p) {
    unsigned v;
    asm volatile("ld.acquire.sys.global.u32 %0, [%1];\n" : "=r"(v) : "l"(p) : "memory");
    return v;
}
static __device__ __forceinline__ void q8_st_release(unsigned * p, unsigned v) {
    asm volatile("st.release.sys.global.u32 [%0], %1;\n" ::"l"(p), "r"(v) : "memory");
}
static __device__ __forceinline__ int64_t q8_own_begin(int d, int64_t nu, int n) {
    return (int64_t) d * nu / n;
}
static __device__ __forceinline__ int q8_owner(int64_t u, int64_t nu, int n) {
    int d = n - 1;
    while (d > 0 && u < q8_own_begin(d, nu, n)) {
        d--;
    }
    return d;
}

// Compress 4 values (this lane's) of a 32-value block spread over 8 lanes.
static __device__ __forceinline__ void q8_encode(const float v[4], char4 & q, __half & sc) {
    float a = fmaxf(fmaxf(fabsf(v[0]), fabsf(v[1])), fmaxf(fabsf(v[2]), fabsf(v[3])));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 1));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 2));
    a = fmaxf(a, __shfl_xor_sync(0xffffffffu, a, 4));
    sc = __float2half(a / 127.0f);
    const float s = __half2float(sc), inv = s > 0.0f ? 1.0f / s : 0.0f;
    q.x = (signed char) max(-127, min(127, __float2int_rn(v[0] * inv)));
    q.y = (signed char) max(-127, min(127, __float2int_rn(v[1] * inv)));
    q.z = (signed char) max(-127, min(127, __float2int_rn(v[2] * inv)));
    q.w = (signed char) max(-127, min(127, __float2int_rn(v[3] * inv)));
}
static __device__ __forceinline__ void q8_decode(const int8_t * q, const __half * sc, float v[4]) {
    const char4 c = __ldcg((const char4 *) q);
    const float s = __half2float(__ldcg(sc));
    v[0] = c.x * s;
    v[1] = c.y * s;
    v[2] = c.z * s;
    v[3] = c.w * s;
}

// The last block of a grid runs `last`. Ordering as NCCL's own P2P protocol does it, extended across blocks: the
// block barrier after every thread's writes, then thread 0 fences at system scope (cumulative over the block's
// writes) before its atomic, and the last block's thread 0 fences again after its atomic before `last` raises a flag.
// (The first version fenced in every thread before the barrier and not after: a rank could read its staging before
// the data had landed.)
template <typename F>
static __device__ __forceinline__ void q8_last_block(unsigned * counter, F last) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence_system();
        const unsigned prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {
            __threadfence_system();
            *counter = 0;
            last();
        }
    }
    __syncthreads();
}

static __global__ void __launch_bounds__(Q8_NT) q8_push(const float * x, q8_peers P, int me, int n, int64_t nu,
                                                        int64_t cap, unsigned * ctr) {
    const unsigned e    = *(volatile unsigned *) ctr + 1;
    const int      lane = threadIdx.x & 31;
    const int64_t  w0 = (int64_t) blockIdx.x * (Q8_NT / 32) + (threadIdx.x >> 5), nw = (int64_t) gridDim.x * (Q8_NT / 32);
    for (int64_t u = w0; u < nu; u += nw) {
        const int o = q8_owner(u, nu, n);
        if (o == me) {
            continue;
        }
        const float4 f = *(const float4 *) (x + u * 128 + lane * 4);
        const float  v[4] = {f.x, f.y, f.z, f.w};
        char4  q;
        __half sc;
        q8_encode(v, q, sc);
        *(char4 *) (P.stg[o] + (size_t) me * cap + u * 128 + lane * 4) = q;
        if ((lane & 7) == 0) {
            P.sstg[o][(size_t) me * (cap / 32) + u * 4 + lane / 8] = sc;
        }
    }
    q8_last_block(ctr + 1, [&]() {
        for (int o = 0; o < n; o++) {
            if (o != me) {
                q8_st_release(P.rs[o] + me, e);
            }
        }
    });
}

static __global__ void __launch_bounds__(Q8_NT) q8_reduce(float * x, q8_peers P, int me, int n, int64_t nu,
                                                          int64_t cap, unsigned * ctr) {
    const unsigned e = *(volatile unsigned *) ctr + 1;
    if ((int) threadIdx.x < n && (int) threadIdx.x != me) {
        while (q8_ld_acquire(P.rs[me] + threadIdx.x) < e) {
        }
    }
    __syncthreads();
    const int     lane = threadIdx.x & 31;
    const int64_t ub = q8_own_begin(me, nu, n), ue = q8_own_begin(me + 1, nu, n);
    const int64_t w0 = (int64_t) blockIdx.x * (Q8_NT / 32) + (threadIdx.x >> 5), nw = (int64_t) gridDim.x * (Q8_NT / 32);
    for (int64_t u = ub + w0; u < ue; u += nw) {
        float4 f = *(const float4 *) (x + u * 128 + lane * 4);
        float  s[4] = {f.x, f.y, f.z, f.w};
        for (int src = 0; src < n; src++) {
            if (src == me) {
                continue;
            }
            float v[4];
            q8_decode(P.stg[me] + (size_t) src * cap + u * 128 + lane * 4,
                      P.sstg[me] + (size_t) src * (cap / 32) + u * 4 + lane / 8, v);
            s[0] += v[0];
            s[1] += v[1];
            s[2] += v[2];
            s[3] += v[3];
        }
        char4  q;
        __half sc;
        q8_encode(s, q, sc);
        const float sd = __half2float(sc);
        f = make_float4(q.x * sd, q.y * sd, q.z * sd, q.w * sd);  // the owner keeps what the others will decode
        *(float4 *) (x + u * 128 + lane * 4) = f;
        for (int o = 0; o < n; o++) {
            if (o == me) {
                continue;
            }
            *(char4 *) (P.sum[o] + u * 128 + lane * 4) = q;
            if ((lane & 7) == 0) {
                P.ssum[o][u * 4 + lane / 8] = sc;
            }
        }
    }
    q8_last_block(ctr + 2, [&]() {
        for (int o = 0; o < n; o++) {
            if (o != me) {
                q8_st_release(P.ag[o] + me, e);
            }
        }
    });
}

static __global__ void __launch_bounds__(Q8_NT) q8_gather(float * x, q8_peers P, int me, int n, int64_t nu,
                                                          unsigned * ctr) {
    const unsigned e = *(volatile unsigned *) ctr + 1;
    if ((int) threadIdx.x < n && (int) threadIdx.x != me) {
        while (q8_ld_acquire(P.ag[me] + threadIdx.x) < e) {
        }
    }
    __syncthreads();
    const int     lane = threadIdx.x & 31;
    const int64_t w0 = (int64_t) blockIdx.x * (Q8_NT / 32) + (threadIdx.x >> 5), nw = (int64_t) gridDim.x * (Q8_NT / 32);
    for (int64_t u = w0; u < nu; u += nw) {
        if (q8_owner(u, nu, n) == me) {
            continue;
        }
        float v[4];
        q8_decode(P.sum[me] + u * 128 + lane * 4, P.ssum[me] + u * 4 + lane / 8, v);
        *(float4 *) (x + u * 128 + lane * 4) = make_float4(v[0], v[1], v[2], v[3]);
    }
    q8_last_block(ctr + 3, [&]() { *(volatile unsigned *) ctr = e; });
}

// Ring: n chunks; reduce-scatter in n - 1 steps (step s: send chunk (me - s) mod n to the right, the received partial
// of it added from step 1 on, re-compressed), then this rank's chunk (me + 1) mod n is complete: compress it once,
// keep the decoded sum, send it on; all-gather in n - 1 steps, the compressed sums forwarded as they are. Slot
// (parity, k) on the receiving rank: k = s for the reduce-scatter steps, n - 1 + t for the all-gather steps. Every
// block waits only for the left neighbour; at most one block per SM (all resident).
//
// Units of 1024 values: lane l of a warp owns one scale block of 32 (the 16 values at 16 l and the 16 at 512 + 16 l),
// so each of a warp's two 16-byte stores writes 512 contiguous bytes and its 32 scales one contiguous 64-byte run
// (128-value units with separate 8-byte scale writes moved about 13.5 GB/s across an X570's P2P fabric).
#define Q8_RU 1024

static __device__ __forceinline__ int64_t q8_chunk(int c, int64_t nu, int n) { return (int64_t) c * nu / n; }

static __device__ __forceinline__ void q8_load16(const float * p, float v[16]) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        const float4 f = ((const float4 *) p)[k];
        v[4 * k] = f.x; v[4 * k + 1] = f.y; v[4 * k + 2] = f.z; v[4 * k + 3] = f.w;
    }
}
static __device__ __forceinline__ void q8_store16(float * p, const float v[16]) {
#pragma unroll
    for (int k = 0; k < 4; k++) {
        ((float4 *) p)[k] = make_float4(v[4 * k], v[4 * k + 1], v[4 * k + 2], v[4 * k + 3]);
    }
}
static __device__ __forceinline__ void q8_enc32(const float v[32], uint4 & q0, uint4 & q1, __half & sc) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        m = fmaxf(m, fabsf(v[i]));
    }
    sc = __float2half(m / 127.0f);
    const float s = __half2float(sc), inv = s > 0.0f ? 1.0f / s : 0.0f;
    signed char q[32];
#pragma unroll
    for (int i = 0; i < 32; i++) {
        q[i] = (signed char) max(-127, min(127, __float2int_rn(v[i] * inv)));
    }
    q0 = *(const uint4 *) q;
    q1 = *(const uint4 *) (q + 16);
}
static __device__ __forceinline__ void q8_dec32(uint4 q0, uint4 q1, __half sch, float v[32]) {
    const float         s = __half2float(sch);
    const signed char * a = (const signed char *) &q0;
    const signed char * b = (const signed char *) &q1;
#pragma unroll
    for (int i = 0; i < 16; i++) {
        v[i]      = a[i] * s;
        v[16 + i] = b[i] * s;
    }
}

// 4-bit variant (GGML_CUDA_AR_Q8_BITS=4): 32 values in 16 bytes (symmetric, -7..7, one scale absmax / 7).
static __device__ __forceinline__ void q4_enc32(const float v[32], uint4 & q0, __half & sc) {
    float m = 0.0f;
#pragma unroll
    for (int i = 0; i < 32; i++) {
        m = fmaxf(m, fabsf(v[i]));
    }
    sc = __float2half(m / 7.0f);
    const float s = __half2float(sc), inv = s > 0.0f ? 1.0f / s : 0.0f;
    unsigned w[4] = {0, 0, 0, 0};
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const int q = max(-7, min(7, __float2int_rn(v[i] * inv)));
        w[i / 8] |= ((unsigned) q & 0xFu) << (4 * (i % 8));
    }
    q0 = make_uint4(w[0], w[1], w[2], w[3]);
}
static __device__ __forceinline__ void q4_dec32(uint4 q0, __half sch, float v[32]) {
    const float    s    = __half2float(sch);
    const unsigned w[4] = {q0.x, q0.y, q0.z, q0.w};
#pragma unroll
    for (int i = 0; i < 32; i++) {
        const int q = ((int) (w[i / 8] << (28 - 4 * (i % 8)))) >> 28;  // sign-extend the nibble
        v[i] = q * s;
    }
}

template <int BITS>
static __global__ void __launch_bounds__(Q8_NT) q8_ring(float * x, q8_ring_peers R, int me, int n, int64_t nu,
                                                        int64_t rcap, unsigned * ctr) {
    const unsigned e     = *(volatile unsigned *) ctr + 1;
    const int      par   = e & 1;
    const int      right = (me + 1) % n;
    const int      lane  = threadIdx.x & 31;
    const int      o0 = 16 * lane, o1 = 512 + 16 * lane;
    const int64_t  w0 = (int64_t) blockIdx.x * (Q8_NT / 32) + (threadIdx.x >> 5), nw = (int64_t) gridDim.x * (Q8_NT / 32);
    const int      steps = 2 * (n - 1);
    auto q_at = [&](int d, int k) { return R.slot[d] + ((int64_t) (par * steps + k)) * rcap; };
    auto s_at = [&](int d, int k) { return R.sslot[d] + ((int64_t) (par * steps + k)) * (rcap / 32); };
    auto wait = [&](int k) {
        if (threadIdx.x == 0) {
            while (q8_ld_acquire(R.flag[me] + k) < e) {
            }
        }
        __syncthreads();
    };
    auto signal = [&](int k) {  // after every block's writes of step k: raise the right neighbour's flag k
        q8_last_block(ctr + 4 + k, [&]() { q8_st_release(R.flag[right] + k, e); });
    };
    constexpr int UB = Q8_RU * BITS / 8;  // bytes per unit
    auto ld = [&](int k, int64_t r, uint4 & q0, uint4 & q1, __half & sc) {  // unit r (relative to its chunk), slot k
        const int8_t * q = q_at(me, k) + r * UB;
        q0 = __ldcg((const uint4 *) (q + o0));
        if (BITS == 8) {
            q1 = __ldcg((const uint4 *) (q + o1));
        }
        sc = __ldcg(s_at(me, k) + r * 32 + lane);
    };
    auto dec = [&](uint4 q0, uint4 q1, __half sc, float v[32]) {
        if (BITS == 8) {
            q8_dec32(q0, q1, sc, v);
        } else {
            q4_dec32(q0, sc, v);
        }
    };
    auto enc = [&](const float v[32], uint4 & q0, uint4 & q1, __half & sc) {
        if (BITS == 8) {
            q8_enc32(v, q0, q1, sc);
        } else {
            q4_enc32(v, q0, sc);
        }
    };
    auto get = [&](int k, int64_t r, float v[32]) {
        uint4 q0, q1;
        __half sc;
        ld(k, r, q0, q1, sc);
        dec(q0, q1, sc, v);
    };
    auto put = [&](int k, int64_t r, uint4 q0, uint4 q1, __half sc) {  // into the right neighbour's slot k
        int8_t * q = q_at(right, k) + r * UB;
        *(uint4 *) (q + o0) = q0;
        if (BITS == 8) {
            *(uint4 *) (q + o1) = q1;
        }
        s_at(right, k)[r * 32 + lane] = sc;
    };
    // reduce-scatter
    for (int s = 0; s < n - 1; s++) {
        const int     c  = ((me - s) % n + n) % n;
        const int64_t cb = q8_chunk(c, nu, n), ce = q8_chunk(c + 1, nu, n);
        if (s > 0) {
            wait(s - 1);
        }
        for (int64_t u = cb + w0; u < ce; u += nw) {
            float v[32];
            q8_load16(x + u * Q8_RU + o0, v);
            q8_load16(x + u * Q8_RU + o1, v + 16);
            if (s > 0) {
                float w[32];
                get(s - 1, u - cb, w);
#pragma unroll
                for (int i = 0; i < 32; i++) {
                    v[i] += w[i];
                }
            }
            uint4  q0, q1;
            __half sc;
            enc(v, q0, q1, sc);
            put(s, u - cb, q0, q1, sc);
        }
        signal(s);
    }
    // this rank's chunk: the last partial in, the sum compressed once
    {
        const int     c  = (me + 1) % n;
        const int64_t cb = q8_chunk(c, nu, n), ce = q8_chunk(c + 1, nu, n);
        wait(n - 2);
        for (int64_t u = cb + w0; u < ce; u += nw) {
            float v[32], w[32];
            q8_load16(x + u * Q8_RU + o0, v);
            q8_load16(x + u * Q8_RU + o1, v + 16);
            get(n - 2, u - cb, w);
#pragma unroll
            for (int i = 0; i < 32; i++) {
                v[i] += w[i];
            }
            uint4  q0, q1;
            __half sc;
            enc(v, q0, q1, sc);
            dec(q0, q1, sc, v);  // the owner keeps what the others will decode
            q8_store16(x + u * Q8_RU + o0, v);
            q8_store16(x + u * Q8_RU + o1, v + 16);
            put(n - 1, u - cb, q0, q1, sc);
        }
        signal(n - 1);
    }
    // all-gather: step t brings chunk (me - t) mod n, forwarded unless it is the last
    for (int t = 0; t < n - 1; t++) {
        const int     c  = ((me - t) % n + n) % n;
        const int64_t cb = q8_chunk(c, nu, n), ce = q8_chunk(c + 1, nu, n);
        const int     k  = n - 1 + t;
        wait(k);
        for (int64_t u = cb + w0; u < ce; u += nw) {
            uint4  q0, q1 = make_uint4(0, 0, 0, 0);
            __half sch;
            ld(k, u - cb, q0, q1, sch);
            float v[32];
            dec(q0, q1, sch, v);
            q8_store16(x + u * Q8_RU + o0, v);
            q8_store16(x + u * Q8_RU + o1, v + 16);
            if (t < n - 2) {
                put(k + 1, u - cb, q0, q1, sch);
            }
        }
        if (t < n - 2) {
            signal(k + 1);
        }
    }
    q8_last_block(ctr + 3, [&]() { *(volatile unsigned *) ctr = e; });
}

// Owner pattern in one kernel, packed (GGML_CUDA_AR_Q8_MODE=owner, the default): as the NCCL fork's compressed
// all-reduce. Each device owns one contiguous stretch (units of 1024 values); push: the stretches others own,
// compressed into their staging; reduce: after every source's flag, the own stretch, the own part exact, the sum
// compressed once, kept decoded here and sent compressed to every other device; gather: after every owner's flag,
// their stretches decoded. Traffic in every direction at once spreads over all links: on three RTX 3090s with one
// behind the X570 chipset 3.3 ms a call for the ring (bound by its slowest link) against about 2.8 for this.
static __device__ __forceinline__ int64_t q8_ob(int d, int64_t nu, int n) { return (int64_t) d * nu / n; }
// The rotation (owner kernel, GGML_CUDA_AR_Q8_ROTATE=1, the default), as in the NCCL fork: a lane's 32 values get
// fixed signs, then the 32-point Walsh-Hadamard transform, orthonormal. Sums commute with it: the owner adds rotated
// values and every card rotates back after decoding, on the coded integers (exact) with one multiply per value, so all
// cards stay bit-identical. An outlier no longer sets its block's scale (the NCCL fork measured the error 2.6x and the
// KL divergence 42 % lower, at no cost in time).
#define Q8_SIGNS 0x6a09e667u
static __device__ __forceinline__ void q8_wht32(float v[32]) {
#pragma unroll
    for (int h = 1; h < 32; h <<= 1) {
#pragma unroll
        for (int i = 0; i < 32; i++) {
            if ((i & h) == 0) {
                const float a = v[i], b = v[i + h];
                v[i]     = a + b;
                v[i + h] = a - b;
            }
        }
    }
}
static __device__ __forceinline__ void q8_rotate(float v[32]) {
#pragma unroll
    for (int i = 0; i < 32; i++) {
        if ((Q8_SIGNS >> i) & 1) {
            v[i] = -v[i];
        }
    }
    q8_wht32(v);
#pragma unroll
    for (int i = 0; i < 32; i++) {
        v[i] *= 0.17677669529663687f;
    }
}
template <bool ROT> static __device__ __forceinline__ void q8_dec_out(uint4 q0, uint4 q1, __half sch, float v[32]) {
    if constexpr (!ROT) {
        q8_dec32(q0, q1, sch, v);
    } else {
        const signed char * a = (const signed char *) &q0;
        const signed char * b = (const signed char *) &q1;
#pragma unroll
        for (int i = 0; i < 16; i++) {
            v[i]      = a[i];
            v[16 + i] = b[i];
        }
        q8_wht32(v);
        const float c = __half2float(sch) * 0.17677669529663687f;
#pragma unroll
        for (int i = 0; i < 32; i++) {
            v[i] *= ((Q8_SIGNS >> i) & 1) ? -c : c;
        }
    }
}

static __device__ __forceinline__ int q8_owner_u(int64_t u, int64_t nu, int n) {
    int d = n - 1;
    while (d > 0 && u < q8_ob(d, nu, n)) {
        d--;
    }
    return d;
}

// Each block works through one contiguous stretch of the units (its warps side by side), as the NCCL fork's order 1:
// three RTX 3090s 11 % faster there than units dealt to warps across the grid.
template <bool ROT>
static __global__ void __launch_bounds__(Q8_NT) q8_owner1(float * x, q8_peers P, int me, int n, int64_t nu, int64_t cap,
                                                          unsigned * ctr) {
    const unsigned e    = *(volatile unsigned *) ctr + 1;
    const int      lane = threadIdx.x & 31;
    const int      o0 = 16 * lane, o1 = 512 + 16 * lane;
    const int64_t  mb = q8_ob(me, nu, n), mn = q8_ob(me + 1, nu, n) - mb;  // this card's stretch
    auto span = [&](int64_t cnt, int64_t & j0, int64_t & j1) {
        const int64_t per = (cnt + gridDim.x - 1) / gridDim.x, b0 = (int64_t) blockIdx.x * per;
        j0 = b0 + (threadIdx.x >> 5);
        j1 = b0 + per < cnt ? b0 + per : cnt;
    };
    const int64_t js = Q8_NT / 32;
    int64_t       j0, j1;
    // push: the units other cards own
    span(nu - mn, j0, j1);
    for (int64_t j = j0; j < j1; j += js) {
        const int64_t u = j < mb ? j : j + mn;
        const int     o = q8_owner_u(u, nu, n);
        float v[32];
        q8_load16(x + u * Q8_RU + o0, v);
        q8_load16(x + u * Q8_RU + o1, v + 16);
        if constexpr (ROT) {
            q8_rotate(v);
        }
        uint4  q0, q1;
        __half sc;
        q8_enc32(v, q0, q1, sc);
        int8_t * q = P.stg[o] + (size_t) me * cap + u * Q8_RU;
        *(uint4 *) (q + o0) = q0;
        *(uint4 *) (q + o1) = q1;
        P.sstg[o][(size_t) me * (cap / 32) + u * 32 + lane] = sc;
    }
    q8_last_block(ctr + 1, [&]() {
        for (int o = 0; o < n; o++) {
            if (o != me) {
                q8_st_release(P.rs[o] + me, e);
            }
        }
    });
    // reduce
    if ((int) threadIdx.x < n && (int) threadIdx.x != me) {
        while (q8_ld_acquire(P.rs[me] + threadIdx.x) < e) {
        }
    }
    __syncthreads();
    span(mn, j0, j1);
    for (int64_t j = j0; j < j1; j += js) {
        const int64_t u = mb + j;
        float s[32];
        q8_load16(x + u * Q8_RU + o0, s);
        q8_load16(x + u * Q8_RU + o1, s + 16);
        if constexpr (ROT) {
            q8_rotate(s);
        }
        for (int src = 0; src < n; src++) {
            if (src == me) {
                continue;
            }
            const int8_t * q = P.stg[me] + (size_t) src * cap + u * Q8_RU;
            float          v[32];
            q8_dec32(__ldcg((const uint4 *) (q + o0)), __ldcg((const uint4 *) (q + o1)),
                     __ldcg(P.sstg[me] + (size_t) src * (cap / 32) + u * 32 + lane), v);
#pragma unroll
            for (int i = 0; i < 32; i++) {
                s[i] += v[i];
            }
        }
        uint4  q0, q1;
        __half sc;
        q8_enc32(s, q0, q1, sc);
        q8_dec_out<ROT>(q0, q1, sc, s);  // what the others will decode
        q8_store16(x + u * Q8_RU + o0, s);
        q8_store16(x + u * Q8_RU + o1, s + 16);
        for (int o = 0; o < n; o++) {
            if (o == me) {
                continue;
            }
            int8_t * q = P.sum[o] + u * Q8_RU;
            *(uint4 *) (q + o0) = q0;
            *(uint4 *) (q + o1) = q1;
            P.ssum[o][u * 32 + lane] = sc;
        }
    }
    q8_last_block(ctr + 2, [&]() {
        for (int o = 0; o < n; o++) {
            if (o != me) {
                q8_st_release(P.ag[o] + me, e);
            }
        }
    });
    // gather
    if ((int) threadIdx.x < n && (int) threadIdx.x != me) {
        while (q8_ld_acquire(P.ag[me] + threadIdx.x) < e) {
        }
    }
    __syncthreads();
    span(nu - mn, j0, j1);
    for (int64_t j = j0; j < j1; j += js) {
        const int64_t  u = j < mb ? j : j + mn;
        const int8_t * q = P.sum[me] + u * Q8_RU;
        float          v[32];
        q8_dec_out<ROT>(__ldcg((const uint4 *) (q + o0)), __ldcg((const uint4 *) (q + o1)),
                        __ldcg(P.ssum[me] + u * 32 + lane), v);
        q8_store16(x + u * Q8_RU + o0, v);
        q8_store16(x + u * Q8_RU + o1, v + 16);
    }
    q8_last_block(ctr + 3, [&]() { *(volatile unsigned *) ctr = e; });
}

static void q8_free_buffers(ggml_cuda_ar_q8 * ar) {
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        CUDA_CHECK(cudaFree(ar->p.stg[d]));
        CUDA_CHECK(cudaFree(ar->p.sstg[d]));
        CUDA_CHECK(cudaFree(ar->p.sum[d]));
        CUDA_CHECK(cudaFree(ar->p.ssum[d]));
        ar->p.stg[d]  = nullptr;
        ar->p.sstg[d] = nullptr;
        ar->p.sum[d]  = nullptr;
        ar->p.ssum[d] = nullptr;
        CUDA_CHECK(cudaFree(ar->r.slot[d]));
        CUDA_CHECK(cudaFree(ar->r.sslot[d]));
        ar->r.slot[d]  = nullptr;
        ar->r.sslot[d] = nullptr;
    }
    ar->cap  = 0;
    ar->rcap = 0;
}

static bool q8_grow(ggml_cuda_ar_q8 * ar, int64_t ne) {
    if (ne <= ar->cap) {
        return true;
    }
    for (int d = 0; d < ar->n; d++) {  // the buffers may be in use by an earlier call
        ggml_cuda_set_device(ar->devices[d]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    q8_free_buffers(ar);
    const int64_t cap  = (ne + (1 << 20) - 1) / (1 << 20) * (1 << 20);
    const int64_t rcap = (cap / Q8_RU / ar->n + 2) * Q8_RU;
    const int64_t nslot = 2 * 2 * (ar->n - 1);
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        if (cudaMalloc(&ar->r.slot[d], (size_t) nslot * rcap) != cudaSuccess ||
            cudaMalloc(&ar->r.sslot[d], (size_t) nslot * (rcap / 32) * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ar->p.stg[d], (size_t) ar->n * cap) != cudaSuccess ||
            cudaMalloc(&ar->p.sstg[d], (size_t) ar->n * (cap / 32) * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ar->p.sum[d], (size_t) cap) != cudaSuccess ||
            cudaMalloc(&ar->p.ssum[d], (size_t) (cap / 32) * sizeof(__half)) != cudaSuccess) {
            (void) cudaGetLastError();
            q8_free_buffers(ar);
            return false;
        }
    }
    ar->cap  = cap;
    ar->rcap = rcap;
    GGML_LOG_INFO("q8 AllReduce: staging for %lld values per call (%.1f MiB per device)\n", (long long) cap,
                  (ar->n + 1) * cap * (1.0 + 2.0 / 32) / 1048576.0);
    return true;
}

ggml_cuda_ar_q8 * ggml_cuda_ar_q8_init(const int * devices, size_t n_devices) {
    if (n_devices < 2 || n_devices > Q8_MAXDEV) {
        return nullptr;
    }
    auto * ar = new ggml_cuda_ar_q8;
    ar->n = (int) n_devices;
    // GGML_CUDA_AR_Q8_MODE: owner (one kernel, packed; the default), ring, owner3 (the first version: three kernels,
    // 128-value units). GGML_CUDA_AR_Q8_RING=1 / 0 still selects ring / owner3.
    const char * mode_env = getenv("GGML_CUDA_AR_Q8_MODE");
    const char * ring_env = getenv("GGML_CUDA_AR_Q8_RING");
    ar->mode = mode_env ? (std::string(mode_env) == "ring" ? 1 : std::string(mode_env) == "owner3" ? 2 : 0)
             : ring_env ? (atoi(ring_env) != 0 ? 1 : 2) : 0;
    ar->ring = ar->mode == 1;
    const char * bits_env = getenv("GGML_CUDA_AR_Q8_BITS");
    ar->bits = bits_env && atoi(bits_env) == 4 && ar->ring ? 4 : 8;  // 4 bits: ring only
    const char * rot_env = getenv("GGML_CUDA_AR_Q8_ROTATE");
    ar->rot = !(rot_env && atoi(rot_env) == 0);
    ar->devices.assign(devices, devices + n_devices);
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(devices[d]);
        for (int o = 0; o < ar->n; o++) {
            if (o == d) {
                continue;
            }
            int can = 0;
            CUDA_CHECK(cudaDeviceCanAccessPeer(&can, devices[d], devices[o]));
            if (!can) {
                GGML_LOG_WARN("q8 AllReduce: no peer access from device %d to %d\n", devices[d], devices[o]);
                ggml_cuda_ar_q8_free(ar);
                return nullptr;
            }
            const cudaError_t err = cudaDeviceEnablePeerAccess(devices[o], 0);
            if (err == cudaErrorPeerAccessAlreadyEnabled) {
                (void) cudaGetLastError();
            } else if (err != cudaSuccess) {
                GGML_LOG_WARN("q8 AllReduce: enabling peer access %d -> %d failed: %s\n", devices[d], devices[o],
                              cudaGetErrorString(err));
                (void) cudaGetLastError();
                ggml_cuda_ar_q8_free(ar);
                return nullptr;
            }
        }
        CUDA_CHECK(cudaMalloc(&ar->p.rs[d], Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&ar->p.ag[d], Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&ar->ctr[d], 24 * sizeof(unsigned)));
        CUDA_CHECK(cudaMalloc(&ar->r.flag[d], 16 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->r.flag[d], 0, 16 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->p.rs[d], 0, Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->p.ag[d], 0, Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->ctr[d], 0, 24 * sizeof(unsigned)));
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    return ar;
}

void ggml_cuda_ar_q8_free(ggml_cuda_ar_q8 * ar) {
    if (!ar) {
        return;
    }
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        CUDA_CHECK(cudaDeviceSynchronize());
    }
    q8_free_buffers(ar);
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        if (ar->p.rs[d]) {
            CUDA_CHECK(cudaFree(ar->p.rs[d]));
        }
        if (ar->p.ag[d]) {
            CUDA_CHECK(cudaFree(ar->p.ag[d]));
        }
        if (ar->ctr[d]) {
            CUDA_CHECK(cudaFree(ar->ctr[d]));
        }
        if (ar->r.flag[d]) {
            CUDA_CHECK(cudaFree(ar->r.flag[d]));
        }
    }
    delete ar;
}

bool ggml_cuda_ar_q8_allreduce(ggml_cuda_ar_q8 * ar, float ** data, int64_t ne, cudaStream_t * streams) {
    if (ne <= 0 || ne % (ar->mode == 2 ? 128 : Q8_RU) != 0 || !q8_grow(ar, ne)) {
        return false;
    }
    if (ar->mode == 0) {
        const int64_t nu = ne / Q8_RU;
        for (int d = 0; d < ar->n; d++) {
            ggml_cuda_set_device(ar->devices[d]);
            if (ar->rot) {
                q8_owner1<true><<<Q8_RING_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->p, d, ar->n, nu, ar->cap, ar->ctr[d]);
            } else {
                q8_owner1<false><<<Q8_RING_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->p, d, ar->n, nu, ar->cap, ar->ctr[d]);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }
    if (ar->ring) {
        const int64_t nu = ne / Q8_RU;
        for (int d = 0; d < ar->n; d++) {
            ggml_cuda_set_device(ar->devices[d]);
            if (ar->bits == 4) {
                q8_ring<4><<<Q8_RING_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->r, d, ar->n, nu, ar->rcap, ar->ctr[d]);
            } else {
                q8_ring<8><<<Q8_RING_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->r, d, ar->n, nu, ar->rcap, ar->ctr[d]);
            }
            CUDA_CHECK(cudaGetLastError());
        }
        return true;
    }
    const int64_t nu = ne / 128;
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        q8_push<<<Q8_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->p, d, ar->n, nu, ar->cap, ar->ctr[d]);
        q8_reduce<<<Q8_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->p, d, ar->n, nu, ar->cap, ar->ctr[d]);
        q8_gather<<<Q8_BLOCKS, Q8_NT, 0, streams[d]>>>(data[d], ar->p, d, ar->n, nu, ar->ctr[d]);
        CUDA_CHECK(cudaGetLastError());
    }
    return true;
}
