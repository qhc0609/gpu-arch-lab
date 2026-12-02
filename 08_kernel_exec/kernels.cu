// GPU kernel execution lifecycle microbenchmarks (article 05).
// Compiled at runtime by torch.utils.cpp_extension.load_inline.
//
// Two build modes, identical to 07_memory:
//   default              -> torch extension, host wrappers callable from Python
//   -DCOMPILE_ONLY_PROBE -> kernels only, plain nvcc, no torch headers needed.
//                           Lets us prove syntax + read ptxas accounting without a GPU.

#include <cuda_runtime.h>
#include <cstdint>

#ifdef COMPILE_ONLY_PROBE
#define HOST_WRAPPERS 0
#define CHECK_CUDA() do { } while (0)
#define CURRENT_STREAM 0
#else
#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#define HOST_WRAPPERS 1
#define CURRENT_STREAM at::cuda::getCurrentCUDAStream()
#define CHECK_CUDA() do { \
  cudaError_t e = cudaGetLastError(); \
  TORCH_CHECK(e == cudaSuccess, "CUDA error: ", cudaGetErrorString(e)); \
} while (0)
#endif

// ---------------------------------------------------------------- vector add
// The running example of the whole article: c[i] = a[i] + b[i].
// Every launch maps one thread to one element.
__global__ void add_kernel(const float* __restrict__ a,
                           const float* __restrict__ b,
                           float* __restrict__ c, int n) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i < n) c[i] = a[i] + b[i];
}

#if HOST_WRAPPERS
// Launch with a fixed thread count, derive the grid from n.
void add_run(torch::Tensor a, torch::Tensor b, torch::Tensor c, int threads) {
  int n = (int)a.numel();
  int blocks = (n + threads - 1) / threads;
  add_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                  c.data_ptr<float>(), n);
  CHECK_CUDA();
}

// Launch with an explicit (blocks, threads) — used by the grid/block sweep.
void add_run_cfg(torch::Tensor a, torch::Tensor b, torch::Tensor c,
                 int blocks, int threads) {
  int n = (int)a.numel();
  add_kernel<<<blocks, threads>>>(a.data_ptr<float>(), b.data_ptr<float>(),
                                  c.data_ptr<float>(), n);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- block -> SM map
// Which SM does each block land on? The %smid special register gives the
// answer at runtime. One block writes one slot.
__global__ void probe_smid_kernel(int* block_out, int* smid_out, int nblocks) {
  int b = blockIdx.x;
  if (b < nblocks) {
    int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    block_out[b] = b;
    smid_out[b] = sm;
  }
}

#if HOST_WRAPPERS
void probe_smid_run(torch::Tensor block_out, torch::Tensor smid_out, int blocks) {
  probe_smid_kernel<<<blocks, 32>>>(block_out.data_ptr<int>(),
                                    smid_out.data_ptr<int>(), blocks);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- warp scheduling
// lane 0 of each warp stamps clock64() and its SM id. Grouping by SM afterwards
// shows the start-time spread of warps resident on the same SM.
// Assumes 256 threads/block (8 warps); slot = blockIdx.x * 8 + warp_id.
__global__ void warp_clock_kernel(int64_t* t0, int* smids, int nslots) {
  int lane = threadIdx.x & 31;
  int wid  = threadIdx.x >> 5;
  int slot = blockIdx.x * 8 + wid;
  if (lane == 0 && slot < nslots) {
    int sm;
    asm volatile("mov.u32 %0, %%smid;" : "=r"(sm));
    smids[slot] = sm;
    t0[slot] = clock64();
  }
}

#if HOST_WRAPPERS
void warp_clock_run(torch::Tensor t0, torch::Tensor smids, int blocks) {
  warp_clock_kernel<<<blocks, 256>>>(t0.data_ptr<int64_t>(),
                                     smids.data_ptr<int>(),
                                     (int)(t0.numel()));
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- instruction / divergence
// Same arithmetic, different control flow. With random input half the lanes of
// a warp take each branch, so the divergent version serializes the two paths.
__global__ void diverge_kernel(const float* __restrict__ x,
                               float* __restrict__ y, int n, int reps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  float acc = 0.0f;
  // Two distinct runtime loops. The compiler cannot collapse them into one
  // predicated loop, so a warp with mixed signs must execute both paths.
  if (v > 0.0f) {
#pragma unroll 1
    for (int k = 0; k < reps; ++k) acc += v * 1.01f + 0.5f;
  } else {
#pragma unroll 1
    for (int k = 0; k < reps; ++k) acc += v * 0.99f - 0.5f;
  }
  y[i] = acc;
}

// Branch-free equivalent: one loop, arithmetic select, no warp divergence.
__global__ void nodiverge_kernel(const float* __restrict__ x,
                                 float* __restrict__ y, int n, int reps) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  if (i >= n) return;
  float v = x[i];
  float s = (v > 0.0f) ? 1.0f : -1.0f;
  float acc = 0.0f;
#pragma unroll 1
  for (int k = 0; k < reps; ++k) acc += v * (1.0f + 0.01f * s) + 0.5f * s;
  y[i] = acc;
}

#if HOST_WRAPPERS
void diverge_run(torch::Tensor x, torch::Tensor y, int reps, bool divergent) {
  int n = (int)x.numel();
  int threads = 256;
  int blocks = (n + threads - 1) / threads;
  if (divergent)
    diverge_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n, reps);
  else
    nodiverge_kernel<<<blocks, threads>>>(x.data_ptr<float>(), y.data_ptr<float>(), n, reps);
  CHECK_CUDA();
}
#endif

// ---------------------------------------------------------------- deliberate work
// A timed spin so a launch is still running on the GPU when the CPU returns.
// Used to demonstrate async launch and the completion-notification mechanisms.
__global__ void spin_kernel(float* out, int n, long long cycles) {
  int i = blockIdx.x * blockDim.x + threadIdx.x;
  long long s = clock64();
  long long e;
  do { e = clock64(); } while (e - s < cycles);
  if (i < n) out[i] = (float)(e - s);
}

#if HOST_WRAPPERS
void spin_run(torch::Tensor out, long long cycles, int blocks, int threads) {
  // Launch on PyTorch's current stream so multi-stream ordering is observable.
  spin_kernel<<<blocks, threads, 0, CURRENT_STREAM>>>(
      out.data_ptr<float>(), (int)out.numel(), cycles);
  CHECK_CUDA();
}
#endif
