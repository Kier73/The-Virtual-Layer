// ============================================================================
// The Virtual Layer — Optional CUDA 12.4 Kernel Substrate (adapters/cuda)
// Kernels:
//   1. Shared-memory 16x16 tiled FP32 Matrix Multiplication (C = A * B)
//   2. Block-parallel FP64-accumulated Row-Wise RMSNorm
//   3. Tile-streamed Associative Online Flash-Stream Log-Sum-Exp Monoid Reduction
// ============================================================================

#include <cuda_runtime.h>
#include <math.h>
#include <mutex>
#include <stddef.h>
#include <stdint.h>
#include <string.h>

#ifdef _WIN32
#define VL_CUDA_EXPORT extern "C" __declspec(dllexport)
#else
#define VL_CUDA_EXPORT extern "C" __attribute__((visibility("default")))
#endif

#define TILE_DIM 16
#define FLASH_TILE_K 32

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

    size_t row = (size_t)blockIdx.y * TILE_DIM + threadIdx.y;
    size_t col = (size_t)blockIdx.x * TILE_DIM + threadIdx.x;

    double acc = 0.0;
    size_t num_tiles = (K + TILE_DIM - 1) / TILE_DIM;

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

__global__ void kernel_rms_norm_f32(
    size_t rows,
    size_t cols,
    const float* __restrict__ x,
    const float* __restrict__ w,
    float eps,
    float* __restrict__ out
) {
    __shared__ double s_sum[256];
    size_t r = blockIdx.x;
    if (r >= rows) return;

    size_t tid = threadIdx.x;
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

    double scale = rsqrt(s_sum[0] / (double)cols + (double)eps);
    float fscale = (float)scale;
    for (size_t c = tid; c < cols; c += blockDim.x) {
        row_out[c] = (row_in[c] * fscale) * w[c];
    }
}

// One thread per (q, d) with blockIdx = (q, d_tile) and threadIdx.x = d_local (256 threads/block),
// supporting arbitrary head/latent dimension D >= 1 AND causal -Infinity masks without materializing softmax[Q, K_len]!
__global__ void kernel_online_flash_reduce_f32(
    size_t Q,
    size_t K_len,
    size_t D,
    const float* __restrict__ scores, // [Q, K_len]
    const float* __restrict__ values, // [K_len, D]
    float* __restrict__ out           // [Q, D]
) {
    __shared__ float s_scores[FLASH_TILE_K];

    size_t q = blockIdx.x;
    size_t tid = threadIdx.x;
    size_t d = (size_t)blockIdx.y * 256 + tid;
    if (q >= Q) return;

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

// Persistent 256-byte-aligned device scratch arena avoiding repeated micro-call cudaMalloc/cudaFree overhead.
// Guarded by g_arena_mutex across arena sizing, H2D transfer, kernel execution, sync, and D2H copy
// so concurrent multi-threaded callers into CUDA_BRIDGE cannot race or corrupt shared device memory.
static std::mutex g_arena_mutex;
static uint8_t* g_arena_ptr = nullptr;
static size_t g_arena_cap = 0;

static size_t align256(size_t n) {
    return (n + 255u) & ~((size_t)255u);
}

// Caller MUST hold g_arena_mutex and have bound device 0 via cudaSetDevice(0).
static uint8_t* ensure_device_arena_locked(size_t total_bytes) {
    if (total_bytes <= g_arena_cap && g_arena_ptr != nullptr) {
        return g_arena_ptr;
    }
    size_t next_cap = align256(total_bytes < (1u << 20) ? (1u << 20) : total_bytes);
    uint8_t* new_ptr = nullptr;
    if (cudaMalloc((void**)&new_ptr, next_cap) != cudaSuccess) {
        return nullptr;
    }
    if (g_arena_ptr != nullptr) {
        cudaFree(g_arena_ptr);
    }
    g_arena_ptr = new_ptr;
    g_arena_cap = next_cap;
    return g_arena_ptr;
}

VL_CUDA_EXPORT int32_t vl_cuda_release_arena(void) {
    std::lock_guard<std::mutex> lock(g_arena_mutex);
    if (g_arena_ptr != nullptr) {
        cudaSetDevice(0);
        cudaFree(g_arena_ptr);
        g_arena_ptr = nullptr;
        g_arena_cap = 0;
    }
    return 0;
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
        return -1;
    }
    cudaDeviceProp prop;
    if (cudaGetDeviceProperties(&prop, 0) != cudaSuccess) {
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
    if (has_nonfinite_f32(h_A, M * K) || has_nonfinite_f32(h_B, K * N)) return -2;

    size_t bytesA = M * K * sizeof(float);
    size_t bytesB = K * N * sizeof(float);
    size_t bytesC = M * N * sizeof(float);
    size_t offB = align256(bytesA);
    size_t offC = offB + align256(bytesB);

    std::lock_guard<std::mutex> lock(g_arena_mutex);
    if (cudaSetDevice(0) != cudaSuccess) return -3;
    uint8_t* base = ensure_device_arena_locked(offC + align256(bytesC));
    if (!base) return -3;

    float* d_A = (float*)base;
    float* d_B = (float*)(base + offB);
    float* d_C = (float*)(base + offC);

    if (cudaMemcpy(d_A, h_A, bytesA, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_B, h_B, bytesB, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -4;
    }
    dim3 block(TILE_DIM, TILE_DIM);
    dim3 grid((unsigned int)((N + TILE_DIM - 1) / TILE_DIM),
              (unsigned int)((M + TILE_DIM - 1) / TILE_DIM));
    kernel_tiled_matmul_f32<<<grid, block>>>(M, K, N, d_A, d_B, d_C);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return -5;
    }
    if (cudaMemcpy(h_C, d_C, bytesC, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -6;
    }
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
    if (!isfinite(eps) || eps < 0.0f || has_nonfinite_f32(h_x, rows * cols) || has_nonfinite_f32(h_w, cols)) {
        return -2;
    }
    size_t bytes_x = rows * cols * sizeof(float);
    size_t bytes_w = cols * sizeof(float);
    size_t off_w = align256(bytes_x);
    size_t off_out = off_w + align256(bytes_w);

    std::lock_guard<std::mutex> lock(g_arena_mutex);
    if (cudaSetDevice(0) != cudaSuccess) return -3;
    uint8_t* base = ensure_device_arena_locked(off_out + align256(bytes_x));
    if (!base) return -3;

    float* d_x = (float*)base;
    float* d_w = (float*)(base + off_w);
    float* d_out = (float*)(base + off_out);

    if (cudaMemcpy(d_x, h_x, bytes_x, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_w, h_w, bytes_w, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -4;
    }
    kernel_rms_norm_f32<<<(unsigned int)rows, 256>>>(rows, cols, d_x, d_w, eps, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return -5;
    }
    if (cudaMemcpy(h_out, d_out, bytes_x, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -6;
    }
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
    if (has_nan_or_posinf_f32(h_scores, Q * K_len) || has_nonfinite_f32(h_values, K_len * D)) return -2;

    size_t b_sc = Q * K_len * sizeof(float);
    size_t b_val = K_len * D * sizeof(float);
    size_t b_out = Q * D * sizeof(float);
    size_t off_val = align256(b_sc);
    size_t off_out = off_val + align256(b_val);

    std::lock_guard<std::mutex> lock(g_arena_mutex);
    if (cudaSetDevice(0) != cudaSuccess) return -3;
    uint8_t* base = ensure_device_arena_locked(off_out + align256(b_out));
    if (!base) return -3;

    float* d_sc = (float*)base;
    float* d_val = (float*)(base + off_val);
    float* d_out = (float*)(base + off_out);

    if (cudaMemcpy(d_sc, h_scores, b_sc, cudaMemcpyHostToDevice) != cudaSuccess ||
        cudaMemcpy(d_val, h_values, b_val, cudaMemcpyHostToDevice) != cudaSuccess) {
        return -4;
    }
    dim3 grid((unsigned int)Q, (unsigned int)((D + 255u) / 256u));
    kernel_online_flash_reduce_f32<<<grid, 256>>>(Q, K_len, D, d_sc, d_val, d_out);
    if (cudaGetLastError() != cudaSuccess || cudaDeviceSynchronize() != cudaSuccess) {
        return -5;
    }
    if (cudaMemcpy(h_out, d_out, b_out, cudaMemcpyDeviceToHost) != cudaSuccess) {
        return -6;
    }
    return 0;
}
