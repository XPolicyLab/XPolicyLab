// Spatial Winograd F(4,3) with direct temporal convolution.
// Transforms use FP32, the packed matrices use FP16, and GEMM accumulates
// in FP32. Computing the weight transform in FP64 is intentional.
#include <ATen/ATen.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <torch/library.h>
#include <cuda_fp16.h>
#include <climits>

namespace {
using at::Half;
using at::Tensor;
using Opt = std::optional<Tensor>;

#define BLAS_CHECK(expr)                                                                                \
  do {                                                                                                  \
    auto status = (expr);                                                                               \
    TORCH_CHECK(status == CUBLAS_STATUS_SUCCESS, #expr, " failed: ", status);                           \
  } while (0)

// Keep PyTorch's shared handle state intact on normal and exceptional exits.
struct FP32ReductionGuard {
  cublasHandle_t handle;
  cublasMath_t previous = CUBLAS_DEFAULT_MATH;
  explicit FP32ReductionGuard(cublasHandle_t handle_) : handle(handle_) {
    BLAS_CHECK(cublasGetMathMode(handle, &previous));
    BLAS_CHECK(cublasSetMathMode(
        handle, static_cast<cublasMath_t>(previous | CUBLAS_MATH_DISALLOW_REDUCED_PRECISION_REDUCTION)));
  }
  ~FP32ReductionGuard() { cublasSetMathMode(handle, previous); }
  FP32ReductionGuard(const FP32ReductionGuard &) = delete;
  FP32ReductionGuard &operator=(const FP32ReductionGuard &) = delete;
};

inline void validate_weight(const Tensor &weight) {
  TORCH_CHECK(weight.is_cuda() && weight.scalar_type() == at::kFloat && weight.is_contiguous() &&
                  weight.dim() == 5 && weight.size(0) > 0 && weight.size(1) > 0 && weight.size(2) == 3 &&
                  weight.size(3) == 3 && weight.size(4) == 3,
              "contiguous CUDA FP32 [Cout,Cin,3,3,3] weight required");
}

inline void validate_pack(const Tensor &x, const Tensor &weight, const Tensor &bias, bool ring) {
  TORCH_CHECK(x.dim() == 5 && bias.dim() == 1 && bias.numel() > 0, "invalid input or bias dimensions");
  TORCH_CHECK(weight.device() == x.device() && bias.device() == x.device() &&
                  weight.scalar_type() == at::kHalf && bias.scalar_type() == at::kFloat &&
                  weight.is_contiguous() && bias.is_contiguous(),
              "invalid weight/bias device, dtype or layout");
  const int64_t k = (3 * x.size(1) + 7) / 8 * 8;
  const int64_t n = (bias.numel() + 15) / 16 * 16;
  const std::vector<int64_t> expected =
      ring ? std::vector<int64_t>{3, 36, k, n} : std::vector<int64_t>{36, k, n};
  TORCH_CHECK(weight.sizes().vec() == expected, "invalid prepared F4 weight shape");
}

inline void validate_residual(const Opt &residual, const Tensor &x, int64_t channels) {
  if (!residual.has_value())
    return;
  const auto &value = *residual;
  TORCH_CHECK(value.device() == x.device() && value.scalar_type() == at::kFloat &&
                  value.is_contiguous() &&
                  value.sizes().vec() ==
                      std::vector<int64_t>({x.size(0), channels, x.size(2), x.size(3), x.size(4)}),
              "contiguous CUDA FP32 residual matching the convolution output required");
}

struct Shape {
  // B/C/T/H/W: input dimensions; L: cached frames; O: output channels.
  // HT/WT: spatial tile grid; M: flattened batch/time/tile count.
  // K: padded temporal-input channels; N: padded output channels.
  int B, C, T, H, W, L, O, HT, WT, M, K, N;
};
static Shape shape(const Tensor &x, const Opt &cache, int O) {
  TORCH_CHECK(x.is_cuda() && x.scalar_type() == at::kHalf && x.dim() == 5 && x.is_contiguous() &&
                  x.size(0) > 0 && x.size(1) > 0 && x.size(2) > 0 && x.size(3) > 0 && x.size(4) > 0,
              "contiguous CUDA FP16 NCTHW required");
  if (cache.has_value())
    TORCH_CHECK(cache->dim() == 5, "five-dimensional cache required");
  TORCH_CHECK(x.numel() < INT_MAX &&
                  (int64_t)x.size(0) * O * x.size(2) * x.size(3) * x.size(4) < INT_MAX,
              "F4 index range exceeded");
  int64_t L = cache.has_value() ? cache->size(2) : 0;
  if (cache.has_value())
    TORCH_CHECK(cache->is_contiguous() && cache->device() == x.device() &&
                    cache->scalar_type() == x.scalar_type() && cache->size(0) == x.size(0) &&
                    cache->size(1) == x.size(1) && cache->size(3) == x.size(3) &&
                    cache->size(4) == x.size(4) && L <= 2,
                "cache contract");
  Shape z{(int)x.size(0),
          (int)x.size(1),
          (int)x.size(2),
          (int)x.size(3),
          (int)x.size(4),
          static_cast<int>(L),
          O};
  z.HT = (z.H + 3) / 4;
  z.WT = (z.W + 3) / 4;
  z.M = z.B * z.T * z.HT * z.WT;
  z.K = (3 * z.C + 7) / 8 * 8;
  z.N = (O + 15) / 16 * 16;
  return z;
}

static int blocks(int64_t n) { return (int)std::min<int64_t>((n + 255) / 256, 65535); }

// Apply B^T to six input samples along one spatial axis.
__device__ __forceinline__ void bt6(const float *d, float *b) {
  const float a = fmaf(-4.f, d[2], d[4]);
  const float q = fmaf(-4.f, d[1], d[3]);
  const float c = d[4] - d[2];
  const float e = d[3] - d[1];
  b[0] = fmaf(-5.f, d[2], fmaf(4.f, d[0], d[4]));
  b[1] = a + q;
  b[2] = a - q;
  b[3] = fmaf(2.f, e, c);
  b[4] = fmaf(-2.f, e, c);
  b[5] = fmaf(-5.f, d[3], fmaf(4.f, d[1], d[5]));
}
__device__ __forceinline__ void at6(const float *d, float *b) {
  const float s12 = d[1] + d[2], s34 = d[3] + d[4];
  const float d12 = d[1] - d[2], d34 = d[3] - d[4];
  b[0] = (d[0] + s12) + s34;
  b[1] = fmaf(2.f, d34, d12);
  b[2] = fmaf(4.f, s34, s12);
  b[3] = fmaf(8.f, d34, d12) + d[5];
}

// Element (s, i) of the 6 x 3 weight transform G.
__device__ __forceinline__ double gg6(int s, int i) {
  if (s == 0)
    return i == 0 ? .25 : 0.;
  if (s == 5)
    return i == 2 ? 1. : 0.;
  if (s == 1)
    return -1. / 6.;
  if (s == 2)
    return i == 1 ? 1. / 6. : -1. / 6.;
  if (i == 0)
    return 1. / 24.;
  if (i == 1)
    return s == 3 ? 1. / 12. : -1. / 12.;
  return 1. / 6.;
}
__global__ void weight4_k(const float *w, Half *u, int C, int O, int K, int N) {
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < (int64_t)36 * K * N;
       idx += (int64_t)blockDim.x * gridDim.x) {
    int o = idx % N, k = idx / N % K, s = idx / (N * K);
    double v = 0.;
    if (o < O && k < 3 * C) {
#pragma unroll
      for (int i = 0; i < 3; i++) {
#pragma unroll
        for (int j = 0; j < 3; j++)
          v += gg6(s / 6, i) * (double)w[((int64_t)o * C * 3 + k) * 9 + i * 3 + j] * gg6(s % 6, j);
      }
    }
    u[idx] = Half((float)v);
  }
}

// Select a causal input frame once, before reading its six spatial rows.
__device__ __forceinline__ const Half *input_frame(const Half *x, const Half *cache, Shape z, int b,
                                                   int c, int t, bool valid) {
  if (!valid || c >= z.C)
    return nullptr;
  if (t >= 0 && t < z.T)
    return x + (((int64_t)b * z.C + c) * z.T + t) * z.H * z.W;
  const int ct = z.L + t;
  if (t < 0 && ct >= 0)
    return cache + (((int64_t)b * z.C + c) * z.L + ct) * z.H * z.W;
  return nullptr;
}

// FP16 is storage only: convert the aligned center and halos to FP32
// before any Winograd arithmetic. Unaligned offsets retain a scalar path.
__device__ __forceinline__ void input_row6(const Half *frame, int height, int width, int row, int column,
                                           float *a) {
  if (!frame || row < 0 || row >= height) {
#pragma unroll
    for (int j = 0; j < 6; ++j)
      a[j] = 0.f;
    return;
  }
  const Half *center = frame + (int64_t)row * width + column;
  if (width % 4 == 0 && column + 3 < width && (reinterpret_cast<uintptr_t>(center) & 7) == 0) {
    const uint2 middle = *reinterpret_cast<const uint2 *>(center);
    const float2 first = __half22float2(*reinterpret_cast<const __half2 *>(&middle.x));
    const float2 second = __half22float2(*reinterpret_cast<const __half2 *>(&middle.y));
    a[0] = column > 0 ? float(center[-1]) : 0.f;
    a[1] = first.x;
    a[2] = first.y;
    a[3] = second.x;
    a[4] = second.y;
    a[5] = column + 4 < width ? float(center[4]) : 0.f;
  } else {
#pragma unroll
    for (int j = 0; j < 6; ++j)
      a[j] = column + j - 1 >= 0 && column + j - 1 < width ? float(center[j - 1]) : 0.f;
  }
}

__global__ void inverse4_k(const Half *a, const float *bias, const float *residual, float *y, Shape z,
                           int start, int count, int MP, int fixed_time) {
  int mi = blockIdx.x * blockDim.x + threadIdx.x, o = blockIdx.y;
  if (mi >= count)
    return;
  int m = start + mi;
  if (fixed_time >= 0) {
    // Ring GEMM rows span independent samples at the same causal timestep.
    const int spatial_tiles = z.HT * z.WT;
    m = ((m / spatial_tiles) * z.T + fixed_time) * spatial_tiles + m % spatial_tiles;
  }
  int tw = m % z.WT, th = m / z.WT % z.HT, t = m / (z.WT * z.HT) % z.T, b = m / (z.WT * z.HT * z.T);
  float q[4][6];
#pragma unroll
  for (int j = 0; j < 6; j++) {
    float v[6], r[4];
#pragma unroll
    for (int i = 0; i < 6; i++) {
      int s = i * 6 + j;
      // Undo the power-of-two scaling from GEMM in FP32.
      v[i] = 2.f * float(a[((int64_t)s * z.N + o) * MP + mi]);
    }
    at6(v, r);
#pragma unroll
    for (int i = 0; i < 4; i++)
      q[i][j] = r[i];
  }
#pragma unroll
  for (int i = 0; i < 4; i++) {
    float v[4];
    at6(q[i], v);
    const int row = 4 * th + i, column = 4 * tw;
    if (row >= z.H)
      continue;
    const int64_t offset = ((((int64_t)b * z.O + o) * z.T + t) * z.H + row) * z.W + column;
    // A width divisible by four keeps each row of the output aligned.
    if (z.W % 4 == 0 && column + 3 < z.W &&
        (!residual || reinterpret_cast<std::uintptr_t>(residual + offset) % 16 == 0)) {
      float4 value = make_float4(v[0] + bias[o], v[1] + bias[o], v[2] + bias[o], v[3] + bias[o]);
      if (residual) {
        const float4 skip = *reinterpret_cast<const float4 *>(residual + offset);
        value = make_float4(__fadd_rn(value.x, skip.x), __fadd_rn(value.y, skip.y),
                            __fadd_rn(value.z, skip.z), __fadd_rn(value.w, skip.w));
      }
      *reinterpret_cast<float4 *>(y + offset) = value;
    } else {
#pragma unroll
      for (int j = 0; j < 4; j++)
        if (column + j < z.W) {
          const float value = v[j] + bias[o];
          y[offset + j] = residual ? __fadd_rn(value, residual[offset + j]) : value;
        }
    }
  }
}

Tensor weight4(Tensor w) {
  validate_weight(w);
  c10::cuda::CUDAGuard guard(w.device());
  int C = w.size(1), O = w.size(0), K = (3 * C + 7) / 8 * 8, N = (O + 15) / 16 * 16;

  auto u = at::empty({36, K, N}, w.options().dtype(at::kHalf));
  weight4_k<<<blocks(u.numel()), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      w.data_ptr<float>(), u.data_ptr<Half>(), C, O, K, N);
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  TORCH_CHECK(at::isfinite(u).all().item<bool>(), "FP16 transformed weight overflow");
  return u;
}

// Rotate the temporal weights along with the ring buffer. The three phases
// read [W0,W1,W2], [W2,W0,W1] and [W1,W2,W0]. This also fixes the order
// of the FP32 reduction over channels and taps for each timestep.
__global__ void rotate_weights_k(const Half *u, Half *w, int C, int K, int N) {
  int64_t total = (int64_t)3 * 36 * K * N;
  for (int64_t idx = (int64_t)blockIdx.x * blockDim.x + threadIdx.x; idx < total;
       idx += (int64_t)blockDim.x * gridDim.x) {
    int o = idx % N, k = idx / N % K, s = idx / (N * K) % 36, phase = idx / ((int64_t)36 * N * K);
    int src = k < 3 * C ? 3 * (k / 3) + (k % 3 - phase + 3) % 3 : k;
    w[idx] = u[((int64_t)s * K + src) * N + o];
  }
}

Tensor rotate_weight(Tensor u, int64_t C) {
  TORCH_CHECK(u.is_cuda() && u.scalar_type() == at::kHalf && u.is_contiguous() && u.dim() == 3 &&
                  u.size(0) == 36 && C > 0 && u.size(1) == ((3 * C + 7) / 8 * 8),
              "invalid transformed weight");
  c10::cuda::CUDAGuard guard(u.device());
  auto w = at::empty({3, u.size(0), u.size(1), u.size(2)}, u.options());

  rotate_weights_k<<<blocks(w.numel()), 256, 0, at::cuda::getCurrentCUDAStream()>>>(
      u.data_ptr<Half>(), w.data_ptr<Half>(), C, u.size(1), u.size(2));
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return w;
}

// Transform a 6x6 input tile in FP32 and write the packed FP16 coefficients.
__device__ __forceinline__ void transform_tile(const Half *frame, int h, int w, int th, int tw,
                                               Half *dst, int64_t stride) {
  float tmp[6][6];
#pragma unroll
  for (int i = 0; i < 6; ++i) {
    float row[6];
    input_row6(frame, h, w, 4 * th + i - 1, 4 * tw, row);
    bt6(row, tmp[i]);
  }
#pragma unroll
  for (int j = 0; j < 6; ++j) {
    float column[6], values[6];
#pragma unroll
    for (int i = 0; i < 6; ++i)
      column[i] = tmp[i][j];
    bt6(column, values);
#pragma unroll
    for (int i = 0; i < 6; ++i)
      dst[(i * 6 + j) * stride] = Half(values[i]);
  }
}

// Preserve contiguous mi ordering but specialize the fixed encoder spatial
// sizes. Division by HT/WT becomes compile-time integer multiply/shift, and
// blockIdx.y supplies the channel without per-thread division by MP.
template <int CHANNELS, int HEIGHT, int WIDTH>
__global__ void input_ring_coords_k(const Half *x, Half *v, Shape z, int time, int MP) {
  constexpr int HT = HEIGHT / 4, WT = WIDTH / 4, S = HT * WT, K = 3 * CHANNELS;
  const int mi = blockIdx.x * blockDim.x + threadIdx.x;
  if (mi >= MP)
    return;
  const int channel = blockIdx.y, batch = mi / S, spatial = mi % S;
  const int row_tile = spatial / WT, column_tile = spatial % WT;
  const int k = channel * 3 + (time - 1) % 3;
  const Half *frame = x + ((((int64_t)batch * CHANNELS + channel) * z.T + time) * HEIGHT) * WIDTH;
  transform_tile(frame, HEIGHT, WIDTH, row_tile, column_tile, v + k * MP + mi, (int64_t)K * MP);
}

template <int CHANNELS>
void launch_input_coords(const Half *x, Half *v, Shape z, int time, int MP, int threads,
                         cudaStream_t stream) {
  const dim3 grid((MP + threads - 1) / threads, CHANNELS);
  if (z.H == 256 && z.W == 224)
    input_ring_coords_k<CHANNELS, 256, 224><<<grid, threads, 0, stream>>>(x, v, z, time, MP);
  else if (z.H == 128 && z.W == 112)
    input_ring_coords_k<CHANNELS, 128, 112><<<grid, threads, 0, stream>>>(x, v, z, time, MP);
  else if (z.H == 64 && z.W == 56)
    input_ring_coords_k<CHANNELS, 64, 56><<<grid, threads, 0, stream>>>(x, v, z, time, MP);
  else
    input_ring_coords_k<CHANNELS, 32, 28><<<grid, threads, 0, stream>>>(x, v, z, time, MP);
}

// At time -1 process all temporal taps for each tile. At time 0 fill
// the three ring slots. Later frames only replace the oldest slot.
template <bool UPDATE>
__global__ void input4_k(const Half *x, const Half *cache, Half *v, Shape z, int time, int start,
                         int count, int MP) {
  const int channels = UPDATE ? z.C : z.K;
  const int spatial_tiles = z.HT * z.WT;
  for (int idx = blockIdx.x * blockDim.x + threadIdx.x; idx < channels * MP;
       idx += blockDim.x * gridDim.x) {
    int channel = idx / MP, mi = idx % MP;
    int spatial = (start + mi) % spatial_tiles;
    int batch = (start + mi) / spatial_tiles;
    int k = UPDATE ? channel * 3 + (time - 1) % 3 : channel;
    int t = UPDATE ? time : k % 3 - 2;
    if (time < 0) {
      t += batch % z.T;
      batch /= z.T;
    }
    const Half *frame = input_frame(x, cache, z, batch, k / 3, t, mi < count);
    transform_tile(frame, z.H, z.W, spatial / z.WT, spatial % z.WT, v + k * MP + mi, (int64_t)z.K * MP);
  }
}

void transform(const Tensor &input, const Opt &history, Half *packed, Shape z, int time, int start,
               int count, int mp, cudaStream_t stream) {
  constexpr int threads = 128;
  auto x = input.data_ptr<Half>();
  auto cache = history ? history->data_ptr<Half>() : nullptr;
  const int channels = time > 0 ? z.C : z.K;
  const int grid = std::min((channels * mp + threads - 1) / threads, 65535);
  if (time <= 0) {
    input4_k<false><<<grid, threads, 0, stream>>>(x, cache, packed, z, time, start, count, mp);
  } else if (start == 0 && count == mp && mp == z.B * z.HT * z.WT &&
             (z.C == 160 || z.C == 320 || z.C == 640) &&
             ((z.H == 256 && z.W == 224) || (z.H == 128 && z.W == 112) || (z.H == 64 && z.W == 56) ||
              (z.H == 32 && z.W == 28))) {
    if (z.C == 160)
      launch_input_coords<160>(x, packed, z, time, mp, threads, stream);
    if (z.C == 320)
      launch_input_coords<320>(x, packed, z, time, mp, threads, stream);
    if (z.C == 640)
      launch_input_coords<640>(x, packed, z, time, mp, threads, stream);
  } else {
    input4_k<true><<<grid, threads, 0, stream>>>(x, cache, packed, z, time, start, count, mp);
  }
}

Tensor convolution(Tensor x, Opt cache, Tensor w, Tensor bias, int64_t tile, Opt residual) {
  const bool ring = w.dim() == 4;
  validate_pack(x, w, bias, ring);
  validate_residual(residual, x, bias.numel());
  c10::cuda::CUDAGuard guard(x.device());
  auto z = shape(x, cache, bias.numel());
  TORCH_CHECK(tile > 0 && tile <= 65536 && tile % 16 == 0, "invalid tile size");
  int tiles = ring ? z.B * z.HT * z.WT : z.M;
  int mp = std::min<int64_t>((tiles + 15) / 16 * 16, tile);
  TORCH_CHECK(int64_t(z.K) * mp < INT_MAX, "F4 input index range exceeded");
  auto y = at::empty({z.B, z.O, z.T, z.H, z.W}, bias.options());
  auto v = at::empty({36, z.K, mp}, w.options());
  auto out = at::empty({36, z.N, mp}, w.options());
  auto stream = at::cuda::getCurrentCUDAStream();
  auto handle = at::cuda::getCurrentCUDABlasHandle();
  FP32ReductionGuard reduction_guard(handle);
  BLAS_CHECK(cublasSetStream(handle, stream));
  const float alpha = 0.5f, beta = 0.f;
  constexpr int threads = 128;
  for (int start = 0; start < tiles; start += mp) {
    int count = std::min(mp, tiles - start);
    for (int t = 0; t < (ring ? z.T : 1); ++t) {
      int time = ring ? t : -1;
      transform(x, cache, v.data_ptr<Half>(), z, time, start, count, mp, stream);
      const auto *phase = w.data_ptr<Half>() + int64_t(t % 3) * 36 * z.K * z.N;
      BLAS_CHECK(cublasGemmStridedBatchedEx(
          handle, CUBLAS_OP_N, CUBLAS_OP_T, mp, z.N, z.K, &alpha, v.data_ptr(), CUDA_R_16F, mp,
          int64_t(z.K) * mp, phase, CUDA_R_16F, z.N, int64_t(z.K) * z.N, &beta, out.data_ptr(),
          CUDA_R_16F, mp, int64_t(mp) * z.N, 36, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT));
      inverse4_k<<<dim3((count + threads - 1) / threads, z.O), threads, 0, stream>>>(
          out.data_ptr<Half>(), bias.data_ptr<float>(), residual ? residual->data_ptr<float>() : nullptr,
          y.data_ptr<float>(), z, start, count, mp, time);
    }
  }
  C10_CUDA_KERNEL_LAUNCH_CHECK();
  return y;
}
} // namespace

TORCH_LIBRARY(synworld_vae, m) {
  m.def("weight", &weight4);
  m.def("rotate", &rotate_weight);
  m.def("convolution", &convolution);
}
