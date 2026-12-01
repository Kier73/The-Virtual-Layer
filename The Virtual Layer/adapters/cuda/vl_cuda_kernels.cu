// ============================================================================
// The Virtual Layer — Optional CUDA 12.4 Kernel Substrate (adapters/cuda)
// Kernels:
//   1. Shared-memory 16x16 tiled FP32 Matrix Multiplication (C = A * B)
//   2. Block-parallel FP64-accumulated Row-Wise RMSNorm
//   3. Tile-streamed Associative Online Flash-Stream Log-Sum-Exp Monoid Reduction
// ============================================================================

#include <atomic>
#include <cuda_runtime.h>
#include <math.h>
#include <memory>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string.h>
#include <unordered_map>

#ifdef _WIN32
#define VL_CUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define VL_CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define TILE_DIM 16
#define FLASH_TILE_K 32
#define MAX_GRID_DIM_2D 65535u
#define VL_CUDA_NUM_STREAMS 4u

__global__ void kernel_tiled_matmul_f32(
    size_t M,
    size_t K,
    size_t N,
    const float* __restrict__ A,
    const float* __restrict__ B,
    float* __restrict__ C
) {
    __shared__ float sA[TILE_DIM][TILE_DIM];
    __shared__ float sB[TILE_DIM][TILE_DIM];

    size_t tiles_M = (M + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_N = (N + TILE_DIM - 1) / TILE_DIM;
    size_t num_tiles = (K + TILE_DIM - 1) / TILE_DIM;

    for (size_t tile_m = blockIdx.y; tile_m < tiles_M; tile_m += gridDim.y) {
        size_t row = tile_m * TILE_DIM + threadIdx.y;
        for (size_t tile_n = blockIdx.x; tile_n < tiles_N; tile_n += gridDim.x) {
            size_t col = tile_n * TILE_DIM + threadIdx.x;
            double acc = 0.0;

            for (size_t t = 0; t < num_tiles; ++t) {
                size_t a_col = t * TILE_DIM + threadIdx.x;
                size_t b_row = t * TILE_DIM + threadIdx.y;

                sA[threadIdx.y][threadIdx.x] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
                sB[threadIdx.y][threadIdx.x] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < TILE_DIM; ++k) {
                    acc += (double)sA[threadIdx.y][k] * (double)sB[k][threadIdx.x];
                }
                __syncthreads();
            }

            if (row < M && col < N) {
                C[row * N + col] = (float)acc;
            }
        }
    }
}

__global__ void kernel_rms_norm_f32(
    size_t rows,
    size_t cols,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    float* __restrict__ out
) {
    __shared__ double s_sum[256];
    size_t tid = threadIdx.x;

    for (size_t r = blockIdx.x; r < rows; r += gridDim.x) {
        const float* row_in = x + r * cols;
        float* row_out = out + r * cols;

        double local_sq = 0.0;
        for (size_t c = tid; c < cols; c += blockDim.x) {
            double v = (double)row_in[c];
            local_sq += v * v;
        }
        s_sum[tid] = local_sq;
        __syncthreads();

        for (unsigned int stride = blockDim.x / 2; stride > 0; stride >>= 1) {
            if (tid < stride) {
                s_sum[tid] += s_sum[tid + stride];
            }
            __syncthreads();
        }

        double denom_sq = s_sum[0] / (double)cols + (double)eps;
        double scale = (denom_sq > 0.0) ? rsqrt(denom_sq) : 0.0;
        for (size_t c = tid; c < cols; c += blockDim.x) {
            row_out[c] = (float)(((double)row_in[c] * scale) * (double)w[c]);
        }
        __syncthreads();
    }
}

// One thread per (q, d) with 2D grid-stride tiling over (Q, ceil(D/256)) and 256 threads/block,
// supporting arbitrary Q, D >= 1 AND causal -Infinity masks without materializing softmax[Q, K_len]!
__global__ void kernel_online_flash_reduce_f32(
    size_t Q,
    size_t K_len,
    size_t D,
    const float* __restrict__ scores, // [Q, K_len]
    const float* __restrict__ values, // [K_len, D]
    float* __restrict__ out           // [Q, D]
) {
    __shared__ float s_scores[FLASH_TILE_K];

    size_t tid = threadIdx.x;
    size_t tiles_D = (D + 255u) / 256u;

    for (size_t q = blockIdx.x; q < Q; q += gridDim.x) {
        for (size_t d_tile = blockIdx.y; d_tile < tiles_D; d_tile += gridDim.y) {
            size_t d = d_tile * 256u + tid;
            double m_acc = -INFINITY;
            double l_acc = 0.0;
            double o_acc = 0.0;
            bool has_state = false;

            for (size_t k_base = 0; k_base < K_len; k_base += FLASH_TILE_K) {
                size_t tile_len = (k_base + FLASH_TILE_K <= K_len) ? FLASH_TILE_K : (K_len - k_base);
                if (tid < tile_len) {
                    s_scores[tid] = scores[q * K_len + k_base + tid];
                }
                __syncthreads();

                if (d < D) {
                    // Compute tile monoid state (m_B, l_B, o_B), treating -Infinity as masked (weight 0)
                    double m_b = -INFINITY;
                    bool tile_has_unmasked = false;
                    for (size_t j = 0; j < tile_len; ++j) {
                        float sc_f = s_scores[j];
                        if (sc_f == -INFINITY) continue;
                        tile_has_unmasked = true;
                        double sc = (double)sc_f;
                        if (sc > m_b) m_b = sc;
                    }
                    if (tile_has_unmasked) {
                        double l_b = 0.0;
                        double o_b = 0.0;
                        for (size_t j = 0; j < tile_len; ++j) {
                            float sc_f = s_scores[j];
                            if (sc_f == -INFINITY) continue;
                            double w = exp((double)sc_f - m_b);
                            l_b += w;
                            o_b += w * (double)values[(k_base + j) * D + d];
                        }

                        // Associative monoid merge: (m_acc, l_acc, o_acc) (x) (m_b, l_b, o_b)
                        if (!has_state) {
                            m_acc = m_b;
                            l_acc = l_b;
                            o_acc = o_b;
                            has_state = true;
                        } else {
                            double m_new = (m_acc >= m_b) ? m_acc : m_b;
                            double wa = exp(m_acc - m_new);
                            double wb = exp(m_b - m_new);
                            m_acc = m_new;
                            l_acc = wa * l_acc + wb * l_b;
                            o_acc = wa * o_acc + wb * o_b;
                        }
                    }
                }
                __syncthreads();
            }

            if (d < D) {
                out[q * D + d] = (l_acc > 0.0) ? (float)(o_acc / l_acc) : 0.0f;
            }
        }
    }
}

static bool has_nonfinite_f32(const float* buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        if (!isfinite(buf[i])) return true;
    }
    return false;
}

static bool has_nan_or_posinf_f32(const float* buf, size_t n) {
    for (size_t i = 0; i < n; ++i) {
        float v = buf[i];
        if (isnan(v) || v == INFINITY) return true;
    }
    return false;
}

static bool checked_mul_size(size_t a, size_t b, size_t* out) {
    if (a != 0 && b > (SIZE_MAX / a)) return false;
    *out = a * b;
    return true;
}

static bool checked_add_size(size_t a, size_t b, size_t* out) {
    if (b > (SIZE_MAX - a)) return false;
    *out = a + b;
    return true;
}

static bool checked_align256(size_t n, size_t* out) {
    if (n > (SIZE_MAX - 255u)) return false;
    *out = (n + 255u) & ~((size_t)255u);
    return true;
}

static unsigned int clamp_grid_dim(size_t blocks) {
    return (blocks > (size_t)MAX_GRID_DIM_2D) ? MAX_GRID_DIM_2D : (unsigned int)blocks;
}

static bool host_ranges_overlap(const void* a, size_t a_bytes, const void* b, size_t b_bytes) {
    if (a_bytes == 0 || b_bytes == 0) return false;
    uintptr_t a0 = (uintptr_t)a;
    uintptr_t b0 = (uintptr_t)b;
    if (a0 > UINTPTR_MAX - a_bytes || b0 > UINTPTR_MAX - b_bytes) return true;
    return (a0 < b0 + b_bytes) && (b0 < a0 + a_bytes);
}

// Pool of independent non-blocking CUDA streams, each owning a 256-byte-aligned device scratch arena.
// Concurrent host threads acquire free slots via try_lock() and execute H2D -> kernel -> D2H asynchronously
// on distinct cudaStream_t instances with per-stream cudaStreamSynchronize (no global device sync barrier).
struct CudaStreamSlot {
    std::mutex mtx;
    cudaStream_t stream = nullptr;
    uint8_t* arena_ptr = nullptr;
    size_t arena_cap = 0;
};

static CudaStreamSlot g_slots[VL_CUDA_NUM_STREAMS];
static std::atomic<uint32_t> g_next_slot{0};

struct SlotLease {
    CudaStreamSlot* slot = nullptr;
    std::unique_lock<std::mutex> lock;

    SlotLease() {
        uint32_t start = g_next_slot.fetch_add(1u, std::memory_order_relaxed) % VL_CUDA_NUM_STREAMS;
        for (uint32_t i = 0; i < VL_CUDA_NUM_STREAMS; ++i) {
            uint32_t idx = (start + i) % VL_CUDA_NUM_STREAMS;
            std::unique_lock<std::mutex> candidate(g_slots[idx].mtx, std::try_to_lock);
            if (candidate.owns_lock()) {
                slot = &g_slots[idx];
                lock = std::move(candidate);
                return;
            }
        }
        slot = &g_slots[start];
        lock = std::unique_lock<std::mutex>(slot->mtx);
    }
};

// Caller MUST hold slot->mtx and have bound device 0 via cudaSetDevice(0).
static bool ensure_slot_stream_locked(CudaStreamSlot& slot) {
    if (slot.stream == nullptr) {
        if (cudaStreamCreateWithFlags(&slot.stream, cudaStreamNonBlocking) != cudaSuccess) {
            (void)cudaGetLastError();
            return false;
        }
    }
    return true;
}

// Caller MUST hold slot->mtx and have bound device 0 via cudaSetDevice(0).
static uint8_t* ensure_slot_ready_locked(CudaStreamSlot& slot, size_t total_bytes) {
    if (!ensure_slot_stream_locked(slot)) {
        return nullptr;
    }
    if (total_bytes <= slot.arena_cap && slot.arena_ptr != nullptr) {
        return slot.arena_ptr;
    }
    size_t min_bytes = total_bytes < (1u << 20) ? (1u << 20) : total_bytes;
    size_t next_cap = 0;
    if (!checked_align256(min_bytes, &next_cap)) {
        return nullptr;
    }
    uint8_t* new_ptr = nullptr;
    if (cudaMalloc((void**)&new_ptr, next_cap) != cudaSuccess) {
        (void)cudaGetLastError();
        return nullptr;
    }
    if (slot.arena_ptr != nullptr) {
        (void)cudaStreamSynchronize(slot.stream);
        if (cudaFree(slot.arena_ptr) != cudaSuccess) {
            (void)cudaGetLastError();
        }
    }
    slot.arena_ptr = new_ptr;
    slot.arena_cap = next_cap;
    return slot.arena_ptr;
}

VL_CUDA_EXPORT int32_t vl_cuda_stream_pool_size(void) {
    return (int32_t)VL_CUDA_NUM_STREAMS;
}

VL_CUDA_EXPORT int32_t vl_cuda_release_arena(void) {
    int32_t rc = 0;
    for (uint32_t i = 0; i < VL_CUDA_NUM_STREAMS; ++i) {
        std::lock_guard<std::mutex> lock(g_slots[i].mtx);
        bool has_res = (g_slots[i].arena_ptr != nullptr) || (g_slots[i].stream != nullptr);
        if (!has_res) continue;
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            rc = -1;
            continue;
        }
        if (g_slots[i].stream != nullptr) {
            (void)cudaStreamSynchronize(g_slots[i].stream);
        }
        if (g_slots[i].arena_ptr != nullptr) {
            uint8_t* ptr = g_slots[i].arena_ptr;
            g_slots[i].arena_ptr = nullptr;
            g_slots[i].arena_cap = 0;
            if (cudaFree(ptr) != cudaSuccess) {
                (void)cudaGetLastError();
                rc = -1;
            }
        }
        if (g_slots[i].stream != nullptr) {
            cudaStream_t st = g_slots[i].stream;
            g_slots[i].stream = nullptr;
            if (cudaStreamDestroy(st) != cudaSuccess) {
                (void)cudaGetLastError();
                rc = -1;
            }
        }
    }
    return rc;
}

VL_CUDA_EXPORT int32_t vl_cuda_device_info(
    char* name_out,
    int32_t max_len,
    int32_t* sm_major,
    int32_t* sm_minor,
    size_t* vram_bytes
) {
    int count = 0;
    if (cudaGetDeviceCount(&count) != cudaSuccess || count <= 0) {
        (void)cudaGetLastError();
        return -1;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -2;
    }
    if (name_out && max_len > 0) {
        strncpy(name_out, prop.name, (size_t)(max_len - 1));
        name_out[max_len - 1] = '\0';
    }
    if (sm_major) *sm_major = prop.major;
    if (sm_minor) *sm_minor = prop.minor;
    if (vram_bytes) *vram_bytes = prop.totalGlobalMem;
    return count;
}

VL_CUDA_EXPORT int32_t vl_cuda_tiled_matmul_f32(
    size_t M,
    size_t K,
    size_t N,
    const float* h_A,
    const float* h_B,
    float* h_C
) {
    if (M == 0 || K == 0 || N == 0 || !h_A || !h_B || !h_C) return -1;
    size_t elemsA = 0, elemsB = 0, elemsC = 0;
    size_t bytesA = 0, bytesB = 0, bytesC = 0;
    size_t alignA = 0, alignB = 0, alignC = 0, offC = 0, total_arena = 0;
    if (!checked_mul_size(M, K, &elemsA) || !checked_mul_size(K, N, &elemsB) || !checked_mul_size(M, N, &elemsC) ||
        !checked_mul_size(elemsA, sizeof(float), &bytesA) ||
        !checked_mul_size(elemsB, sizeof(float), &bytesB) ||
        !checked_mul_size(elemsC, sizeof(float), &bytesC) ||
        !checked_align256(bytesA, &alignA) || !checked_align256(bytesB, &alignB) || !checked_align256(bytesC, &alignC) ||
        !checked_add_size(alignA, alignB, &offC) || !checked_add_size(offC, alignC, &total_arena)) {
        return -1;
    }
    if (host_ranges_overlap(h_C, bytesC, h_A, bytesA) || host_ranges_overlap(h_C, bytesC, h_B, bytesB)) {
        return -1;
    }
    if (has_nonfinite_f32(h_A, elemsA) || has_nonfinite_f32(h_B, elemsB)) return -2;

    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            return -3;
        }
        (void)cudaGetLastError();
        uint8_t* base = ensure_slot_ready_locked(slot, total_arena);
        if (!base) return -3;

        float* d_A = (float*)base;
        float* d_B = (float*)(base + alignA);
        float* d_C = (float*)(base + offC);

        if (cudaMemcpyAsync(d_A, h_A, bytesA, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaMemcpyAsync(d_B, h_B, bytesB, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -4;
        }
        dim3 block(TILE_DIM, TILE_DIM);
        dim3 grid(clamp_grid_dim((N + TILE_DIM - 1) / TILE_DIM),
                  clamp_grid_dim((M + TILE_DIM - 1) / TILE_DIM));
        kernel_tiled_matmul_f32<<<grid, block, 0, slot.stream>>>(M, K, N, d_A, d_B, d_C);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_C, d_C, bytesC, cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -5;
        }
    }
    if (has_nonfinite_f32(h_C, elemsC)) return -2;
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_rms_norm_f32(
    size_t rows,
    size_t cols,
    const float* h_x,
    const float* h_w,
    float eps,
    float* h_out
) {
    if (rows == 0 || cols == 0 || !h_x || !h_w || !h_out) return -1;
    size_t elems_x = 0, bytes_x = 0, bytes_w = 0;
    size_t off_w = 0, align_w = 0, off_out = 0, total_arena = 0;
    if (!checked_mul_size(rows, cols, &elems_x) ||
        !checked_mul_size(elems_x, sizeof(float), &bytes_x) ||
        !checked_mul_size(cols, sizeof(float), &bytes_w) ||
        !checked_align256(bytes_w, &align_w) ||
        !checked_align256(bytes_x, &off_w) ||
        !checked_add_size(off_w, align_w, &off_out) ||
        !checked_add_size(off_out, off_w, &total_arena)) {
        return -1;
    }
    if (host_ranges_overlap(h_out, bytes_x, h_x, bytes_x) || host_ranges_overlap(h_out, bytes_x, h_w, bytes_w)) {
        return -1;
    }
    if (!isfinite(eps) || eps < 0.0f || has_nonfinite_f32(h_x, elems_x) || has_nonfinite_f32(h_w, cols)) {
        return -2;
    }

    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            return -3;
        }
        (void)cudaGetLastError();
        uint8_t* base = ensure_slot_ready_locked(slot, total_arena);
        if (!base) return -3;

        float* d_x = (float*)base;
        float* d_w = (float*)(base + off_w);
        float* d_out = (float*)(base + off_out);

        if (cudaMemcpyAsync(d_x, h_x, bytes_x, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaMemcpyAsync(d_w, h_w, bytes_w, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -4;
        }
        kernel_rms_norm_f32<<<clamp_grid_dim(rows), 256, 0, slot.stream>>>(rows, cols, d_x, d_w, eps, d_out);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_out, d_out, bytes_x, cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -5;
        }
    }
    if (has_nonfinite_f32(h_out, elems_x)) return -2;
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_online_flash_reduce_f32(
    size_t Q,
    size_t K_len,
    size_t D,
    const float* h_scores,
    const float* h_values,
    float* h_out
) {
    if (Q == 0 || K_len == 0 || D == 0 || !h_scores || !h_values || !h_out) return -1;
    size_t elems_sc = 0, elems_val = 0, elems_out = 0;
    size_t b_sc = 0, b_val = 0, b_out = 0;
    size_t off_val = 0, align_val = 0, align_out = 0, off_out = 0, total_arena = 0;
    if (!checked_mul_size(Q, K_len, &elems_sc) ||
        !checked_mul_size(K_len, D, &elems_val) ||
        !checked_mul_size(Q, D, &elems_out) ||
        !checked_mul_size(elems_sc, sizeof(float), &b_sc) ||
        !checked_mul_size(elems_val, sizeof(float), &b_val) ||
        !checked_mul_size(elems_out, sizeof(float), &b_out) ||
        !checked_align256(b_sc, &off_val) ||
        !checked_align256(b_val, &align_val) ||
        !checked_align256(b_out, &align_out) ||
        !checked_add_size(off_val, align_val, &off_out) ||
        !checked_add_size(off_out, align_out, &total_arena)) {
        return -1;
    }
    if (host_ranges_overlap(h_out, b_out, h_scores, b_sc) || host_ranges_overlap(h_out, b_out, h_values, b_val)) {
        return -1;
    }
    if (has_nan_or_posinf_f32(h_scores, elems_sc) || has_nonfinite_f32(h_values, elems_val)) return -2;

    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            return -3;
        }
        (void)cudaGetLastError();
        uint8_t* base = ensure_slot_ready_locked(slot, total_arena);
        if (!base) return -3;

        float* d_sc = (float*)base;
        float* d_val = (float*)(base + off_val);
        float* d_out = (float*)(base + off_out);

        if (cudaMemcpyAsync(d_sc, h_scores, b_sc, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaMemcpyAsync(d_val, h_values, b_val, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -4;
        }
        dim3 grid(clamp_grid_dim(Q), clamp_grid_dim((D + 255u) / 256u));
        kernel_online_flash_reduce_f32<<<grid, 256, 0, slot.stream>>>(Q, K_len, D, d_sc, d_val, d_out);
        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_out, d_out, b_out, cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -5;
        }
    }
    if (has_nonfinite_f32(h_out, elems_out)) return -2;
    return 0;
}

// ============================================================================
// 4. VRAM-Resident Weight Cache + Fast SM 8.9 Warp-Reduced GEMV & Tiled Linear
//    Computes Y[M, N] = X[M, K] @ W[N, K]^T with ZERO PCIe weight traffic!
//    Supports both full FP32 weights and per-row symmetric INT8 weights (for
//    ErrorEnclosureCertificate adaptive precision fast-path / escalation).
// ============================================================================

__global__ void kernel_gemv_resident_f32(
    size_t M,
    size_t K,
    size_t N,
    const float* __restrict__ X,  // [M, K]
    const float* __restrict__ W,  // [N, K]
    float* __restrict__ Y         // [M, N]
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_blk = threadIdx.x >> 5;
    size_t warps_per_blk = blockDim.x >> 5;
    size_t n_start = (size_t)blockIdx.x * warps_per_blk + warp_in_blk;
    size_t n_stride = (size_t)gridDim.x * warps_per_blk;

    for (size_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float* x_row = X + m * K;
        for (size_t n = n_start; n < N; n += n_stride) {
            const float* w_row = W + n * K;
            float acc = 0.0f;
            for (size_t k = lane; k < K; k += 32u) {
                acc = fmaf(x_row[k], w_row[k], acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0u) {
                Y[m * N + n] = acc;
            }
        }
    }
}

__global__ void kernel_gemv_resident_i8(
    size_t M,
    size_t K,
    size_t N,
    const float* __restrict__ X,        // [M, K]
    const int8_t* __restrict__ W_i8,    // [N, K]
    const float* __restrict__ W_scales, // [N]
    float* __restrict__ Y               // [M, N]
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_blk = threadIdx.x >> 5;
    size_t warps_per_blk = blockDim.x >> 5;
    size_t n_start = (size_t)blockIdx.x * warps_per_blk + warp_in_blk;
    size_t n_stride = (size_t)gridDim.x * warps_per_blk;

    for (size_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float* x_row = X + m * K;
        for (size_t n = n_start; n < N; n += n_stride) {
            const int8_t* w_row = W_i8 + n * K;
            float acc = 0.0f;
            for (size_t k = lane; k < K; k += 32u) {
                acc = fmaf(x_row[k], (float)w_row[k], acc);
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0u) {
                Y[m * N + n] = acc * W_scales[n];
            }
        }
    }
}

__global__ void kernel_linear_tiled_f32(
    size_t M,
    size_t K,
    size_t N,
    const float* __restrict__ X, // [M, K]
    const float* __restrict__ W, // [N, K]
    float* __restrict__ Y        // [M, N]
) {
    __shared__ float sX[TILE_DIM][TILE_DIM];
    __shared__ float sW[TILE_DIM][TILE_DIM];

    size_t tiles_M = (M + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_N = (N + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_K = (K + TILE_DIM - 1) / TILE_DIM;

    for (size_t tm = blockIdx.y; tm < tiles_M; tm += gridDim.y) {
        size_t row = tm * TILE_DIM + threadIdx.y;
        for (size_t tn = blockIdx.x; tn < tiles_N; tn += gridDim.x) {
            size_t col = tn * TILE_DIM + threadIdx.x;
            size_t w_row_load = tn * TILE_DIM + threadIdx.y;
            float acc = 0.0f;

            for (size_t tk = 0; tk < tiles_K; ++tk) {
                size_t k_load = tk * TILE_DIM + threadIdx.x;
                sX[threadIdx.y][threadIdx.x] = (row < M && k_load < K) ? X[row * K + k_load] : 0.0f;
                sW[threadIdx.y][threadIdx.x] = (w_row_load < N && k_load < K) ? W[w_row_load * K + k_load] : 0.0f;
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < TILE_DIM; ++k) {
                    acc = fmaf(sX[threadIdx.y][k], sW[threadIdx.x][k], acc);
                }
                __syncthreads();
            }

            if (row < M && col < N) {
                Y[row * N + col] = acc;
            }
        }
    }
}

__global__ void kernel_linear_tiled_i8(
    size_t M,
    size_t K,
    size_t N,
    const float* __restrict__ X,        // [M, K]
    const int8_t* __restrict__ W_i8,    // [N, K]
    const float* __restrict__ W_scales, // [N]
    float* __restrict__ Y               // [M, N]
) {
    __shared__ float sX[TILE_DIM][TILE_DIM];
    __shared__ float sW[TILE_DIM][TILE_DIM];

    size_t tiles_M = (M + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_N = (N + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_K = (K + TILE_DIM - 1) / TILE_DIM;

    for (size_t tm = blockIdx.y; tm < tiles_M; tm += gridDim.y) {
        size_t row = tm * TILE_DIM + threadIdx.y;
        for (size_t tn = blockIdx.x; tn < tiles_N; tn += gridDim.x) {
            size_t col = tn * TILE_DIM + threadIdx.x;
            size_t w_row_load = tn * TILE_DIM + threadIdx.y;
            float acc = 0.0f;

            for (size_t tk = 0; tk < tiles_K; ++tk) {
                size_t k_load = tk * TILE_DIM + threadIdx.x;
                sX[threadIdx.y][threadIdx.x] = (row < M && k_load < K) ? X[row * K + k_load] : 0.0f;
                sW[threadIdx.y][threadIdx.x] = (w_row_load < N && k_load < K) ? (float)W_i8[w_row_load * K + k_load] : 0.0f;
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < TILE_DIM; ++k) {
                    acc = fmaf(sX[threadIdx.y][k], sW[threadIdx.x][k], acc);
                }
                __syncthreads();
            }

            if (row < M && col < N) {
                Y[row * N + col] = acc * W_scales[col];
            }
        }
    }
}

// Register-packed 3-instruction branch-free OCP FP4 E2M1 decode (0 memory/constant-cache stalls!):
// Positive magnitudes * 2 = {0, 1, 2, 3, 4, 6, 8, 12} packed in nibbles 0..7 of 0xC8643210u.
__device__ __forceinline__ float decode_fp4_e2m1_reg(uint32_t nib) {
    uint32_t mag = nib & 7u;
    float v = 0.5f * (float)((0xC8643210u >> (mag << 2)) & 0xFu);
    return (nib & 8u) ? -v : v;
}

__device__ __forceinline__ size_t fast_group_idx(size_t k, size_t group_size, uint32_t group_shift) {
    return (group_shift > 0u) ? (k >> group_shift) : (k / group_size);
}

__global__ void kernel_gemv_resident_i4(
    size_t M,
    size_t K,
    size_t N,
    size_t K_packed,
    size_t num_groups,
    size_t group_size,
    uint32_t group_shift,
    const float* __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_i4,   // [N, K_packed]
    const float* __restrict__ W_scales, // [N, num_groups]
    float* __restrict__ Y               // [M, N]
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_blk = threadIdx.x >> 5;
    size_t warps_per_blk = blockDim.x >> 5;
    size_t n_start = (size_t)blockIdx.x * warps_per_blk + warp_in_blk;
    size_t n_stride = (size_t)gridDim.x * warps_per_blk;

    for (size_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float* x_row = X + m * K;
        for (size_t n = n_start; n < N; n += n_stride) {
            const uint8_t* w_row = W_i4 + n * K_packed;
            const float* s_row = W_scales + n * num_groups;
            float acc = 0.0f;
            if (group_shift >= 3u && (K & 7u) == 0u && (((uintptr_t)w_row & 3u) == 0u) && (((uintptr_t)x_row & 15u) == 0u)) {
                size_t k_words = K >> 3;
                const uint32_t* w32 = (const uint32_t*)w_row;
                const float4* x4 = (const float4*)x_row;
                for (size_t kw = lane; kw < k_words; kw += 32u) {
                    uint32_t word = w32[kw];
                    float sc = s_row[(kw << 3) >> group_shift];
                    float4 xv0 = x4[kw << 1];
                    float4 xv1 = x4[(kw << 1) + 1u];
                    float sub = 0.0f;
                    sub = fmaf(xv0.x, (float)((int)( word        & 0xFu) - 8), sub);
                    sub = fmaf(xv0.y, (float)((int)((word >>  4) & 0xFu) - 8), sub);
                    sub = fmaf(xv0.z, (float)((int)((word >>  8) & 0xFu) - 8), sub);
                    sub = fmaf(xv0.w, (float)((int)((word >> 12) & 0xFu) - 8), sub);
                    sub = fmaf(xv1.x, (float)((int)((word >> 16) & 0xFu) - 8), sub);
                    sub = fmaf(xv1.y, (float)((int)((word >> 20) & 0xFu) - 8), sub);
                    sub = fmaf(xv1.z, (float)((int)((word >> 24) & 0xFu) - 8), sub);
                    sub = fmaf(xv1.w, (float)((int)((word >> 28) & 0xFu) - 8), sub);
                    acc = fmaf(sub, sc, acc);
                }
            } else {
                for (size_t kp = lane; kp < K_packed; kp += 32u) {
                    uint8_t packed = w_row[kp];
                    size_t k0 = kp << 1;
                    size_t k1 = k0 + 1u;
                    float sc0 = s_row[fast_group_idx(k0, group_size, group_shift)];
                    float w0 = (float)((int)(packed & 0x0Fu) - 8) * sc0;
                    acc = fmaf(x_row[k0], w0, acc);
                    if (k1 < K) {
                        float sc1 = (group_shift > 0u) ? sc0 : s_row[k1 / group_size];
                        float w1 = (float)((int)((packed >> 4) & 0x0Fu) - 8) * sc1;
                        acc = fmaf(x_row[k1], w1, acc);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0u) {
                Y[m * N + n] = acc;
            }
        }
    }
}

__global__ void kernel_linear_tiled_i4(
    size_t M,
    size_t K,
    size_t N,
    size_t K_packed,
    size_t num_groups,
    size_t group_size,
    uint32_t group_shift,
    const float* __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_i4,   // [N, K_packed]
    const float* __restrict__ W_scales, // [N, num_groups]
    float* __restrict__ Y               // [M, N]
) {
    __shared__ float sX[TILE_DIM][TILE_DIM];
    __shared__ float sW[TILE_DIM][TILE_DIM];

    size_t tiles_M = (M + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_N = (N + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_K = (K + TILE_DIM - 1) / TILE_DIM;

    for (size_t tm = blockIdx.y; tm < tiles_M; tm += gridDim.y) {
        size_t row = tm * TILE_DIM + threadIdx.y;
        for (size_t tn = blockIdx.x; tn < tiles_N; tn += gridDim.x) {
            size_t col = tn * TILE_DIM + threadIdx.x;
            size_t w_row_load = tn * TILE_DIM + threadIdx.y;
            float acc = 0.0f;

            for (size_t tk = 0; tk < tiles_K; ++tk) {
                size_t k_load = tk * TILE_DIM + threadIdx.x;
                sX[threadIdx.y][threadIdx.x] = (row < M && k_load < K) ? X[row * K + k_load] : 0.0f;
                if (w_row_load < N && k_load < K) {
                    uint8_t packed = W_i4[w_row_load * K_packed + (k_load >> 1)];
                    int nib = (k_load & 1u) ? (int)((packed >> 4) & 0x0Fu) : (int)(packed & 0x0Fu);
                    float sc = W_scales[w_row_load * num_groups + fast_group_idx(k_load, group_size, group_shift)];
                    sW[threadIdx.y][threadIdx.x] = (float)(nib - 8) * sc;
                } else {
                    sW[threadIdx.y][threadIdx.x] = 0.0f;
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < TILE_DIM; ++k) {
                    acc = fmaf(sX[threadIdx.y][k], sW[threadIdx.x][k], acc);
                }
                __syncthreads();
            }

            if (row < M && col < N) {
                Y[row * N + col] = acc;
            }
        }
    }
}

__global__ void kernel_gemv_resident_fp4(
    size_t M,
    size_t K,
    size_t N,
    size_t K_packed,
    size_t num_groups,
    size_t group_size,
    uint32_t group_shift,
    const float* __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_fp4,  // [N, K_packed]
    const float* __restrict__ W_scales, // [N, num_groups]
    float* __restrict__ Y               // [M, N]
) {
    unsigned int lane = threadIdx.x & 31u;
    unsigned int warp_in_blk = threadIdx.x >> 5;
    size_t warps_per_blk = blockDim.x >> 5;
    size_t n_start = (size_t)blockIdx.x * warps_per_blk + warp_in_blk;
    size_t n_stride = (size_t)gridDim.x * warps_per_blk;

    for (size_t m = blockIdx.y; m < M; m += gridDim.y) {
        const float* x_row = X + m * K;
        for (size_t n = n_start; n < N; n += n_stride) {
            const uint8_t* w_row = W_fp4 + n * K_packed;
            const float* s_row = W_scales + n * num_groups;
            float acc = 0.0f;
            if (group_shift >= 3u && (K & 7u) == 0u && (((uintptr_t)w_row & 3u) == 0u) && (((uintptr_t)x_row & 15u) == 0u)) {
                size_t k_words = K >> 3;
                const uint32_t* w32 = (const uint32_t*)w_row;
                const float4* x4 = (const float4*)x_row;
                for (size_t kw = lane; kw < k_words; kw += 32u) {
                    uint32_t word = w32[kw];
                    float sc = s_row[(kw << 3) >> group_shift];
                    float4 xv0 = x4[kw << 1];
                    float4 xv1 = x4[(kw << 1) + 1u];
                    float sub = 0.0f;
                    sub = fmaf(xv0.x, decode_fp4_e2m1_reg( word        & 0xFu), sub);
                    sub = fmaf(xv0.y, decode_fp4_e2m1_reg((word >>  4) & 0xFu), sub);
                    sub = fmaf(xv0.z, decode_fp4_e2m1_reg((word >>  8) & 0xFu), sub);
                    sub = fmaf(xv0.w, decode_fp4_e2m1_reg((word >> 12) & 0xFu), sub);
                    sub = fmaf(xv1.x, decode_fp4_e2m1_reg((word >> 16) & 0xFu), sub);
                    sub = fmaf(xv1.y, decode_fp4_e2m1_reg((word >> 20) & 0xFu), sub);
                    sub = fmaf(xv1.z, decode_fp4_e2m1_reg((word >> 24) & 0xFu), sub);
                    sub = fmaf(xv1.w, decode_fp4_e2m1_reg((word >> 28) & 0xFu), sub);
                    acc = fmaf(sub, sc, acc);
                }
            } else {
                for (size_t kp = lane; kp < K_packed; kp += 32u) {
                    uint8_t packed = w_row[kp];
                    size_t k0 = kp << 1;
                    size_t k1 = k0 + 1u;
                    float sc0 = s_row[fast_group_idx(k0, group_size, group_shift)];
                    float w0 = decode_fp4_e2m1_reg((uint32_t)(packed & 0x0Fu)) * sc0;
                    acc = fmaf(x_row[k0], w0, acc);
                    if (k1 < K) {
                        float sc1 = (group_shift > 0u) ? sc0 : s_row[k1 / group_size];
                        float w1 = decode_fp4_e2m1_reg((uint32_t)((packed >> 4) & 0x0Fu)) * sc1;
                        acc = fmaf(x_row[k1], w1, acc);
                    }
                }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                acc += __shfl_down_sync(0xFFFFFFFFu, acc, off);
            }
            if (lane == 0u) {
                Y[m * N + n] = acc;
            }
        }
    }
}

__global__ void kernel_linear_tiled_fp4(
    size_t M,
    size_t K,
    size_t N,
    size_t K_packed,
    size_t num_groups,
    size_t group_size,
    uint32_t group_shift,
    const float* __restrict__ X,        // [M, K]
    const uint8_t* __restrict__ W_fp4,  // [N, K_packed]
    const float* __restrict__ W_scales, // [N, num_groups]
    float* __restrict__ Y               // [M, N]
) {
    __shared__ float sX[TILE_DIM][TILE_DIM];
    __shared__ float sW[TILE_DIM][TILE_DIM];

    size_t tiles_M = (M + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_N = (N + TILE_DIM - 1) / TILE_DIM;
    size_t tiles_K = (K + TILE_DIM - 1) / TILE_DIM;

    for (size_t tm = blockIdx.y; tm < tiles_M; tm += gridDim.y) {
        size_t row = tm * TILE_DIM + threadIdx.y;
        for (size_t tn = blockIdx.x; tn < tiles_N; tn += gridDim.x) {
            size_t col = tn * TILE_DIM + threadIdx.x;
            size_t w_row_load = tn * TILE_DIM + threadIdx.y;
            float acc = 0.0f;

            for (size_t tk = 0; tk < tiles_K; ++tk) {
                size_t k_load = tk * TILE_DIM + threadIdx.x;
                sX[threadIdx.y][threadIdx.x] = (row < M && k_load < K) ? X[row * K + k_load] : 0.0f;
                if (w_row_load < N && k_load < K) {
                    uint8_t packed = W_fp4[w_row_load * K_packed + (k_load >> 1)];
                    uint32_t nib = (k_load & 1u) ? ((uint32_t)(packed >> 4) & 0x0Fu) : ((uint32_t)packed & 0x0Fu);
                    float sc = W_scales[w_row_load * num_groups + fast_group_idx(k_load, group_size, group_shift)];
                    sW[threadIdx.y][threadIdx.x] = decode_fp4_e2m1_reg(nib) * sc;
                } else {
                    sW[threadIdx.y][threadIdx.x] = 0.0f;
                }
                __syncthreads();

                #pragma unroll
                for (int k = 0; k < TILE_DIM; ++k) {
                    acc = fmaf(sX[threadIdx.y][k], sW[threadIdx.x][k], acc);
                }
                __syncthreads();
            }

            if (row < M && col < N) {
                Y[row * N + col] = acc;
            }
        }
    }
}

enum WeightKind : uint8_t {
    W_F32 = 0,
    W_I8 = 1,
    W_I4_GROUPED = 2,
    W_FP4_E2M1 = 3,
};

static std::atomic<size_t> g_resident_vram_bytes{0};

struct ResidentWeight {
    size_t N = 0;
    size_t K = 0;
    size_t K_packed = 0;
    size_t group_size = 0;
    size_t num_groups = 0;
    size_t vram_bytes = 0;
    uint32_t group_shift = 0;
    WeightKind kind = W_F32;
    void* d_weight = nullptr;
    float* d_scales = nullptr;

    ~ResidentWeight() {
        if (d_weight != nullptr || d_scales != nullptr) {
            (void)cudaSetDevice(0);
            if (d_weight != nullptr) {
                (void)cudaFree(d_weight);
                d_weight = nullptr;
            }
            if (d_scales != nullptr) {
                (void)cudaFree(d_scales);
                d_scales = nullptr;
            }
            (void)cudaGetLastError();
        }
        if (vram_bytes > 0) {
            g_resident_vram_bytes.fetch_sub(vram_bytes, std::memory_order_relaxed);
            vram_bytes = 0;
        }
    }
};

static std::mutex g_weights_mtx;
static std::unordered_map<uint64_t, std::shared_ptr<ResidentWeight>> g_weights;
static std::atomic<uint64_t> g_next_weight_handle{1};

VL_CUDA_EXPORT size_t vl_cuda_vram_usage_bytes(void) {
    return g_resident_vram_bytes.load(std::memory_order_relaxed);
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_upload_f32(
    size_t N,
    size_t K,
    const float* h_W,
    uint64_t* handle_out
) {
    if (N == 0 || K == 0 || !h_W || !handle_out) return -1;
    size_t elems = 0, nbytes = 0;
    if (!checked_mul_size(N, K, &elems) || !checked_mul_size(elems, sizeof(float), &nbytes)) return -1;
    if (has_nonfinite_f32(h_W, elems)) return -2;

    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    (void)cudaGetLastError();
    auto rw = std::make_shared<ResidentWeight>();
    rw->N = N;
    rw->K = K;
    rw->kind = W_F32;
    if (cudaMalloc(&rw->d_weight, nbytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    rw->vram_bytes = nbytes;
    g_resident_vram_bytes.fetch_add(nbytes, std::memory_order_relaxed);
    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (!ensure_slot_stream_locked(slot)) {
            return -3;
        }
        if (cudaMemcpyAsync(rw->d_weight, h_W, nbytes, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(slot.stream);
            (void)cudaGetLastError();
            return -4;
        }
    }
    uint64_t hid = g_next_weight_handle.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        g_weights[hid] = std::move(rw);
    }
    *handle_out = hid;
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_upload_i8(
    size_t N,
    size_t K,
    const int8_t* h_W_i8,
    const float* h_scales,
    uint64_t* handle_out
) {
    if (N == 0 || K == 0 || !h_W_i8 || !h_scales || !handle_out) return -1;
    size_t elems = 0, sbytes = 0;
    if (!checked_mul_size(N, K, &elems) || !checked_mul_size(N, sizeof(float), &sbytes)) return -1;
    if (has_nonfinite_f32(h_scales, N)) return -2;

    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    (void)cudaGetLastError();
    auto rw = std::make_shared<ResidentWeight>();
    rw->N = N;
    rw->K = K;
    rw->kind = W_I8;
    if (cudaMalloc(&rw->d_weight, elems) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    rw->vram_bytes = elems;
    g_resident_vram_bytes.fetch_add(elems, std::memory_order_relaxed);
    if (cudaMalloc((void**)&rw->d_scales, sbytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    rw->vram_bytes += sbytes;
    g_resident_vram_bytes.fetch_add(sbytes, std::memory_order_relaxed);
    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (!ensure_slot_stream_locked(slot)) {
            return -3;
        }
        if (cudaMemcpyAsync(rw->d_weight, h_W_i8, elems, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaMemcpyAsync(rw->d_scales, h_scales, sbytes, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(slot.stream);
            (void)cudaGetLastError();
            return -4;
        }
    }
    uint64_t hid = g_next_weight_handle.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        g_weights[hid] = std::move(rw);
    }
    *handle_out = hid;
    return 0;
}

static int32_t upload_grouped_4bit_common(
    size_t N,
    size_t K,
    size_t group_size,
    WeightKind kind,
    const uint8_t* h_W_packed,
    const float* h_scales,
    uint64_t* handle_out
) {
    if (N == 0 || K == 0 || group_size == 0 || !h_W_packed || !h_scales || !handle_out) return -1;
    if (K > (SIZE_MAX - group_size)) return -1;
    size_t K_packed = (K + 1u) >> 1;
    size_t num_groups = (K + group_size - 1u) / group_size;
    size_t wbytes = 0, s_elems = 0, sbytes = 0;
    if (!checked_mul_size(N, K_packed, &wbytes) ||
        !checked_mul_size(N, num_groups, &s_elems) ||
        !checked_mul_size(s_elems, sizeof(float), &sbytes)) {
        return -1;
    }
    if (has_nonfinite_f32(h_scales, s_elems)) return -2;

    if (cudaSetDevice(0) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    (void)cudaGetLastError();
    auto rw = std::make_shared<ResidentWeight>();
    rw->N = N;
    rw->K = K;
    rw->K_packed = K_packed;
    rw->group_size = group_size;
    rw->num_groups = num_groups;
    uint32_t gshift = 0u;
    if (group_size >= 2u && (group_size & (group_size - 1u)) == 0u) {
        size_t tmp_g = group_size;
        while ((tmp_g >>= 1u) != 0u) {
            ++gshift;
        }
    }
    rw->group_shift = gshift;
    rw->kind = kind;
    if (cudaMalloc(&rw->d_weight, wbytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    rw->vram_bytes = wbytes;
    g_resident_vram_bytes.fetch_add(wbytes, std::memory_order_relaxed);
    if (cudaMalloc((void**)&rw->d_scales, sbytes) != cudaSuccess) {
        (void)cudaGetLastError();
        return -3;
    }
    rw->vram_bytes += sbytes;
    g_resident_vram_bytes.fetch_add(sbytes, std::memory_order_relaxed);
    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (!ensure_slot_stream_locked(slot)) {
            return -3;
        }
        if (cudaMemcpyAsync(rw->d_weight, h_W_packed, wbytes, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaMemcpyAsync(rw->d_scales, h_scales, sbytes, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(slot.stream);
            (void)cudaGetLastError();
            return -4;
        }
    }
    uint64_t hid = g_next_weight_handle.fetch_add(1u, std::memory_order_relaxed);
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        g_weights[hid] = std::move(rw);
    }
    *handle_out = hid;
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_upload_i4_g128(
    size_t N,
    size_t K,
    size_t group_size,
    const uint8_t* h_W_packed,
    const float* h_scales,
    uint64_t* handle_out
) {
    return upload_grouped_4bit_common(N, K, group_size, W_I4_GROUPED, h_W_packed, h_scales, handle_out);
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_upload_fp4(
    size_t N,
    size_t K,
    size_t group_size,
    const uint8_t* h_W_packed,
    const float* h_scales,
    uint64_t* handle_out
) {
    return upload_grouped_4bit_common(N, K, group_size, W_FP4_E2M1, h_W_packed, h_scales, handle_out);
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_free(uint64_t handle) {
    std::shared_ptr<ResidentWeight> victim;
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        auto it = g_weights.find(handle);
        if (it == g_weights.end()) return -1;
        victim = std::move(it->second);
        g_weights.erase(it);
    }
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_weight_free_all(void) {
    std::unordered_map<uint64_t, std::shared_ptr<ResidentWeight>> victims;
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        victims.swap(g_weights);
    }
    return 0;
}

VL_CUDA_EXPORT int32_t vl_cuda_linear_resident(
    uint64_t handle,
    size_t M,
    size_t K,
    size_t N,
    const float* h_X,
    float* h_Y
) {
    if (M == 0 || K == 0 || N == 0 || !h_X || !h_Y) return -1;
    std::shared_ptr<ResidentWeight> rw;
    {
        std::lock_guard<std::mutex> lock(g_weights_mtx);
        auto it = g_weights.find(handle);
        if (it == g_weights.end()) return -1;
        rw = it->second;
    }
    if (K != rw->K || N != rw->N) return -1;
    size_t elemsX = 0, elemsY = 0, bytesX = 0, bytesY = 0, alignX = 0, alignY = 0, total_arena = 0;
    if (!checked_mul_size(M, K, &elemsX) || !checked_mul_size(M, N, &elemsY) ||
        !checked_mul_size(elemsX, sizeof(float), &bytesX) ||
        !checked_mul_size(elemsY, sizeof(float), &bytesY) ||
        !checked_align256(bytesX, &alignX) || !checked_align256(bytesY, &alignY) ||
        !checked_add_size(alignX, alignY, &total_arena)) {
        return -1;
    }
    if (host_ranges_overlap(h_Y, bytesY, h_X, bytesX)) return -1;
    if (has_nonfinite_f32(h_X, elemsX)) return -2;

    {
        SlotLease lease;
        CudaStreamSlot& slot = *lease.slot;
        if (cudaSetDevice(0) != cudaSuccess) {
            (void)cudaGetLastError();
            return -3;
        }
        (void)cudaGetLastError();
        uint8_t* base = ensure_slot_ready_locked(slot, total_arena);
        if (!base) return -3;

        float* d_X = (float*)base;
        float* d_Y = (float*)(base + alignX);
        if (cudaMemcpyAsync(d_X, h_X, bytesX, cudaMemcpyHostToDevice, slot.stream) != cudaSuccess) {
            (void)cudaGetLastError();
            return -4;
        }

        if (M <= 4u) {
            // 8 warps = 256 threads per block -> 8 output rows per block
            size_t blocks_x = (N + 7u) / 8u;
            dim3 grid(clamp_grid_dim(blocks_x), clamp_grid_dim(M));
            if (rw->kind == W_I8) {
                kernel_gemv_resident_i8<<<grid, 256, 0, slot.stream>>>(
                    M, K, N, d_X, (const int8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else if (rw->kind == W_I4_GROUPED) {
                kernel_gemv_resident_i4<<<grid, 256, 0, slot.stream>>>(
                    M, K, N, rw->K_packed, rw->num_groups, rw->group_size, rw->group_shift,
                    d_X, (const uint8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else if (rw->kind == W_FP4_E2M1) {
                kernel_gemv_resident_fp4<<<grid, 256, 0, slot.stream>>>(
                    M, K, N, rw->K_packed, rw->num_groups, rw->group_size, rw->group_shift,
                    d_X, (const uint8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else {
                kernel_gemv_resident_f32<<<grid, 256, 0, slot.stream>>>(
                    M, K, N, d_X, (const float*)rw->d_weight, d_Y
                );
            }
        } else {
            dim3 block(TILE_DIM, TILE_DIM);
            dim3 grid(clamp_grid_dim((N + TILE_DIM - 1) / TILE_DIM),
                      clamp_grid_dim((M + TILE_DIM - 1) / TILE_DIM));
            if (rw->kind == W_I8) {
                kernel_linear_tiled_i8<<<grid, block, 0, slot.stream>>>(
                    M, K, N, d_X, (const int8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else if (rw->kind == W_I4_GROUPED) {
                kernel_linear_tiled_i4<<<grid, block, 0, slot.stream>>>(
                    M, K, N, rw->K_packed, rw->num_groups, rw->group_size, rw->group_shift,
                    d_X, (const uint8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else if (rw->kind == W_FP4_E2M1) {
                kernel_linear_tiled_fp4<<<grid, block, 0, slot.stream>>>(
                    M, K, N, rw->K_packed, rw->num_groups, rw->group_size, rw->group_shift,
                    d_X, (const uint8_t*)rw->d_weight, rw->d_scales, d_Y
                );
            } else {
                kernel_linear_tiled_f32<<<grid, block, 0, slot.stream>>>(
                    M, K, N, d_X, (const float*)rw->d_weight, d_Y
                );
            }
        }

        if (cudaGetLastError() != cudaSuccess ||
            cudaMemcpyAsync(h_Y, d_Y, bytesY, cudaMemcpyDeviceToHost, slot.stream) != cudaSuccess ||
            cudaStreamSynchronize(slot.stream) != cudaSuccess) {
            (void)cudaStreamSynchronize(slot.stream);
            (void)cudaGetLastError();
            return -5;
        }
    }
    if (has_nonfinite_f32(h_Y, elemsY)) return -2;
    return 0;
}
