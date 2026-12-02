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
#include <vector>

#define Q8_MAXDEV GGML_CUDA_MAX_DEVICES
#define Q8_NT 256
#define Q8_BLOCKS 128

struct q8_peers {
    int8_t *   stg[Q8_MAXDEV];   // device d's staging: [n sources][cap] int8
    __half *   sstg[Q8_MAXDEV];  // its scales: [n sources][cap / 32]
    int8_t *   sum[Q8_MAXDEV];   // device d's compressed sums from the owners: [cap]
    __half *   ssum[Q8_MAXDEV];  // their scales: [cap / 32]
    unsigned * rs[Q8_MAXDEV];    // device d's flags from each source: [n]
    unsigned * ag[Q8_MAXDEV];    // device d's flags from each owner: [n]
};

struct ggml_cuda_ar_q8 {
    int                  n = 0;
    std::vector<int>     devices;
    int64_t              cap = 0;  // elements the staging holds
    q8_peers             p = {};
    unsigned *           ctr[Q8_MAXDEV] = {};  // per device: [0] calls done, [1..3] last-block counters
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

// The last block of a grid (after every block's writes and a system fence) runs `last`.
template <typename F>
static __device__ __forceinline__ void q8_last_block(unsigned * counter, F last) {
    __threadfence_system();
    __syncthreads();
    if (threadIdx.x == 0) {
        const unsigned prev = atomicAdd(counter, 1u);
        if (prev == gridDim.x - 1) {
            *counter = 0;
            __threadfence_system();
            last();
        }
    }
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
    }
    ar->cap = 0;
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
    const int64_t cap = (ne + (1 << 20) - 1) / (1 << 20) * (1 << 20);
    for (int d = 0; d < ar->n; d++) {
        ggml_cuda_set_device(ar->devices[d]);
        if (cudaMalloc(&ar->p.stg[d], (size_t) ar->n * cap) != cudaSuccess ||
            cudaMalloc(&ar->p.sstg[d], (size_t) ar->n * (cap / 32) * sizeof(__half)) != cudaSuccess ||
            cudaMalloc(&ar->p.sum[d], (size_t) cap) != cudaSuccess ||
            cudaMalloc(&ar->p.ssum[d], (size_t) (cap / 32) * sizeof(__half)) != cudaSuccess) {
            (void) cudaGetLastError();
            q8_free_buffers(ar);
            return false;
        }
    }
    ar->cap = cap;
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
        CUDA_CHECK(cudaMalloc(&ar->ctr[d], 4 * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->p.rs[d], 0, Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->p.ag[d], 0, Q8_MAXDEV * sizeof(unsigned)));
        CUDA_CHECK(cudaMemset(ar->ctr[d], 0, 4 * sizeof(unsigned)));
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
    }
    delete ar;
}

bool ggml_cuda_ar_q8_allreduce(ggml_cuda_ar_q8 * ar, float ** data, int64_t ne, cudaStream_t * streams) {
    if (ne <= 0 || ne % 128 != 0 || !q8_grow(ar, ne)) {
        return false;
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
