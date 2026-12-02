#pragma once

#include "common.cuh"

#include <cstddef>
#include <cstdint>

// Compressed all-reduce over CUDA P2P (GGML_CUDA_ALLREDUCE=q8): each card owns one contiguous stretch of the tensor;
// the others send it their part of that stretch as int8 with one fp16 scale (absmax / 127) per 32 values (1.06 bytes
// per value instead of bf16's 2); the owner adds its own part exactly and the others' in f32, compresses the sum once
// and sends it to every card. Every card, the owner too, ends with the decoded sum, so all copies are identical.
// One process driving every GPU, peer access between every pair; the call count lives in device memory, so the
// kernels can be captured in CUDA graphs.
struct ggml_cuda_ar_q8;

// devices[] in rank order. nullptr when a pair has no peer access or an allocation fails.
ggml_cuda_ar_q8 * ggml_cuda_ar_q8_init(const int * devices, size_t n_devices);

void ggml_cuda_ar_q8_free(ggml_cuda_ar_q8 * ar);

// In place: data[i] (f32, ne elements, 16-byte aligned, on devices[i]) becomes the sum over i. ne % 128 == 0.
// streams[i]: device i's stream. Enqueues only; returns false if the call cannot be taken (size, allocation).
bool ggml_cuda_ar_q8_allreduce(ggml_cuda_ar_q8 * ar, float ** data, int64_t ne, cudaStream_t * streams);
