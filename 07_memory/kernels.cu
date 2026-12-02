// GPU memory hierarchy microbenchmarks for the T4 in Kaggle Notebooks.
// Compiled at runtime by torch.utils.cpp_extension.load_inline.
//
// Two build modes:
//   default                 -> torch extension, host wrappers callable from Python
//   -DCOMPILE_ONLY_PROBE    -> kernels only, plain nvcc, no torch headers needed.
//                              Used to verify the CUDA sources compile and to read
//                              ptxas register / stack-frame accounting without a GPU.

#include <cuda_runtime.h>

#ifdef COMPILE_ONLY_PROBE
#define HOST_WRAPPERS 0
#define CHECK_CUDA() do { } while (0)
#else
#include <torch/extension.h>
#define HOST_WRAPPERS 1
#define CHECK_CUDA() do { \
  cudaError_t e = cudaGetLastError(); \
  TORCH_CHECK(e == cudaSuccess, "CUDA error: ", cudaGetErrorString(e)); \
} while (0)
#endif

// ---------------------------------------------------------------- global memory
// y[i] = x[(i * stride) % n]. stride=1 is fully coalesced; stride=32 makes
// every lane in a warp touch a different 128B sector.
__global__ void copy_kernel(const float* __restrict__ x,
                            float* __restrict__ y,
                            int n, int stride) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) {
    long src = ((long)i * stride) % n;
    y[i] = x[src];
  }
}

#if HOST_WRAPPERS
void copy_run(torch::Tensor x, torch::Tensor y, int stride) {
  int n = (int)x.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  copy_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n, stride);
  CHECK_CUDA();
}
#endif

// Read-only streaming kernel, used for the cache-hierarchy sweep.
// A fixed, large grid is essential: if the grid is sized from `n`, a 4 KB
// buffer only launches 4 blocks and the number measures launch/occupancy, not
// cache bandwidth. Here every thread does `iters` loads with a grid-wide
// stride; for a working set smaller than the grid the index wraps, so every
// SM re-reads the same few lines out of its own L1. `n` must be a power of two.
__global__ void read_kernel(const float* __restrict__ x,
                            float* __restrict__ out,
                            int mask, int iters) {
  int tid = blockIdx.x * blockDim.x + threadIdx.x;
  int step = gridDim.x * blockDim.x;
  int i = tid & mask;
  float s = 0.0f;
  for (int k = 0; k < iters; ++k) {
    s += x[i];
    i = (i + step) & mask;
  }
  if (tid < 1024) out[tid] = s;
}

#if HOST_WRAPPERS
void read_run(torch::Tensor x, torch::Tensor out, int iters) {
  int n = (int)x.numel();
  TORCH_CHECK(n > 0 && (n & (n - 1)) == 0, "read_run: n must be a power of two");
  const int threads = 256;
  const int blocks = 4096;         // 1,048,576 threads, enough to fill any SM
  read_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), n - 1, iters);
  CHECK_CUDA();
}
#endif

// Same copy, but through the read-only data cache (__ldg).
__global__ void ldg_kernel(const float* __restrict__ x,
                           float* __restrict__ y,
                           int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) y[i] = __ldg(&x[i]);
}

#if HOST_WRAPPERS
void ldg_run(torch::Tensor x, torch::Tensor y) {
  int n = (int)x.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  ldg_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- shared memory
// Without padding: thread tx reads s[tx][ty]; for a fixed ty the bank is
// (tx*32 + ty) % 32 == ty, so all 32 lanes hit one bank (32-way conflict).
__global__ void bank_conflict_kernel(float* out, int iters) {
  __shared__ float s[32][32];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  s[ty][tx] = (float)(tx + ty);
  __syncthreads();
  volatile float* p = &s[0][0];
  float acc = 0.0f;
  for (int k = 0; k < iters; ++k) acc += p[tx * 32 + ty];
  out[ty * 32 + tx] = acc;
}

// Padding by one float: address becomes tx*33 + ty, bank = (tx + ty) % 32,
// which is a permutation of the 32 banks.
__global__ void bank_pad_kernel(float* out, int iters) {
  __shared__ float s[32][33];
  int tx = threadIdx.x;
  int ty = threadIdx.y;
  s[ty][tx] = (float)(tx + ty);
  __syncthreads();
  volatile float* p = &s[0][0];
  float acc = 0.0f;
  for (int k = 0; k < iters; ++k) acc += p[tx * 33 + ty];
  out[ty * 32 + tx] = acc;
}

#if HOST_WRAPPERS
void bank_run(torch::Tensor out, int iters, bool padded) {
  dim3 block(32, 8);
  dim3 grid(1);
  if (padded)
    bank_pad_kernel<<<grid, block>>>(out.data_ptr<float>(), iters);
  else
    bank_conflict_kernel<<<grid, block>>>(out.data_ptr<float>(), iters);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- registers/local
// 32 accumulators, 256 unrolled FMAs per thread: ptxas keeps these in registers.
__global__ void reg_kernel(const float* __restrict__ x,
                           float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float acc[32];
#pragma unroll
  for (int k = 0; k < 32; ++k) acc[k] = 0.0f;
#pragma unroll
  for (int k = 0; k < 256; ++k) acc[k & 31] += x[(i + k * blockDim.x) % n];
  float s = 0.0f;
#pragma unroll
  for (int k = 0; k < 32; ++k) s += acc[k];
  out[i] = s;
}

// 256-element array with a runtime index and no unrolling: ptxas places it in
// local memory (a per-thread stack frame backed by global memory).
__global__ void local_kernel(const float* __restrict__ x,
                             float* __restrict__ out, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float a[256];
#pragma unroll 1
  for (int k = 0; k < 256; ++k) {
    int idx = (k * 17) & 255;
    a[idx] = x[(i + k * blockDim.x) % n];
  }
  float s = 0.0f;
#pragma unroll 1
  for (int k = 0; k < 256; ++k) {
    int idx = (k * 17) & 255;
    s += a[idx];
  }
  out[i] = s;
}

#if HOST_WRAPPERS
void reg_run(torch::Tensor x, torch::Tensor out) {
  int n = (int)x.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  reg_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
  CHECK_CUDA();
}

void local_run(torch::Tensor x, torch::Tensor out) {
  int n = (int)x.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  local_kernel<<<blocks, threads>>>(x.data_ptr<float>(), out.data_ptr<float>(), n);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- constant memory
__constant__ float c_table[1024];

#if HOST_WRAPPERS
void set_const(torch::Tensor t) {
  cudaMemcpyToSymbol(c_table, t.data_ptr<float>(), 1024 * sizeof(float));
  CHECK_CUDA();
}
#endif

__global__ void const_kernel(float* __restrict__ out, int n, int idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = c_table[idx];
}

__global__ void const_global_kernel(const float* __restrict__ g,
                                    float* __restrict__ out, int n, int idx) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) out[i] = g[idx];
}

#if HOST_WRAPPERS
void const_run(torch::Tensor out, int idx, bool use_const, torch::Tensor g) {
  int n = (int)out.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  if (use_const)
    const_kernel<<<blocks, threads>>>(out.data_ptr<float>(), n, idx);
  else
    const_global_kernel<<<blocks, threads>>>(g.data_ptr<float>(), out.data_ptr<float>(), n, idx);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- latency
// Each thread follows its own dependent chain: next[idx]. No prefetching can
// help because the next address is only known after the previous load returns.
// The same kernel serves both the random and the sequential case — only the
// contents of `next` differ (a random permutation vs. an identity chain), so
// the comparison is apples to apples: identical instruction stream, identical
// dependency structure, only the address pattern changes.
__global__ void chase_kernel(const int* __restrict__ next,
                             int* __restrict__ out, int steps) {
  int idx = threadIdx.x;
  for (int k = 0; k < steps; ++k) idx = next[idx];
  out[threadIdx.x] = idx;
}

#if HOST_WRAPPERS
void chase_run(torch::Tensor next, torch::Tensor out, int steps) {
  chase_kernel<<<1, 256>>>(next.data_ptr<int>(), out.data_ptr<int>(), steps);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- transpose
__global__ void transpose_naive_kernel(const float* __restrict__ in,
                                       float* __restrict__ out, int n) {
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < n && y < n) out[x * n + y] = in[y * n + x];
}

__global__ void transpose_shared_kernel(const float* __restrict__ in,
                                        float* __restrict__ out, int n) {
  __shared__ float tile[32][32];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
  __syncthreads();
  int ox = blockIdx.y * 32 + threadIdx.x;
  int oy = blockIdx.x * 32 + threadIdx.y;
  if (ox < n && oy < n) out[oy * n + ox] = tile[threadIdx.x][threadIdx.y];
}

__global__ void transpose_pad_kernel(const float* __restrict__ in,
                                     float* __restrict__ out, int n) {
  __shared__ float tile[32][33];
  int x = blockIdx.x * 32 + threadIdx.x;
  int y = blockIdx.y * 32 + threadIdx.y;
  if (x < n && y < n) tile[threadIdx.y][threadIdx.x] = in[y * n + x];
  __syncthreads();
  int ox = blockIdx.y * 32 + threadIdx.x;
  int oy = blockIdx.x * 32 + threadIdx.y;
  if (ox < n && oy < n) out[oy * n + ox] = tile[threadIdx.x][threadIdx.y];
}

#if HOST_WRAPPERS
void transpose_run(torch::Tensor in, torch::Tensor out, int variant) {
  int n = (int)in.size(0);
  dim3 block(32, 32);
  dim3 grid((n + 31) / 32, (n + 31) / 32);
  if (variant == 0)
    transpose_naive_kernel<<<grid, block>>>(in.data_ptr<float>(), out.data_ptr<float>(), n);
  else if (variant == 1)
    transpose_shared_kernel<<<grid, block>>>(in.data_ptr<float>(), out.data_ptr<float>(), n);
  else
    transpose_pad_kernel<<<grid, block>>>(in.data_ptr<float>(), out.data_ptr<float>(), n);
  CHECK_CUDA();
}
#endif
