// Generic GGUF CPU prefill expert executor over ggml-cpu row kernels (all ggml quant types + float).
// On AVX-512 BF16 CPUs, weight rows dequantize once per M-token tile (M <= 8) into L1 bf16 and dot
// against all M tokens simultaneously via vdpbf16ps (2 rows x M tokens), amortizing dequantization
// and avoiding per-token activation quantization.
#pragma once

#include <algorithm>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstring>
#include <functional>
#include <limits>
#include <mutex>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#if defined(__x86_64__) || defined(__i386__)
#include <immintrin.h>
#endif
#include <pthread.h>
#include <sched.h>

#include "common.h"
#include "cpu_kernels.h"

namespace ggufcpu {

using freetoken::cpu_moe::ACT_GELU;
using freetoken::cpu_moe::ACT_GELU_TANH;
using freetoken::cpu_moe::ACT_SILU;
using freetoken::cpu_moe::ACT_SWIGLUOAI;
using freetoken::cpu_moe::ACT_SWIGLU_CLAMP;
using freetoken::cpu_moe::ACT_SWIGLUSTEP;
using freetoken::cpu_moe::AlignedVector;
using freetoken::cpu_moe::act_apply;
using freetoken::cpu_moe::bf16_to_f32;
using freetoken::cpu_moe::f32_to_bf16;

struct Route {
  int token;
  float weight;
};

struct Layer {
  const uint8_t* gu = nullptr;
  const uint8_t* dn = nullptr;
  const uint8_t* scales = nullptr;
  ft_ggml_row_kernel gu_k{};
  ft_ggml_row_kernel dn_k{};
  size_t gu_stride = 0;
  size_t dn_stride = 0;
  size_t sc_stride = 0;
  float limit = std::numeric_limits<float>::infinity();
};

struct Dims {
  int H = 0;
  int I = 0;
  int act = ACT_SILU;
  float alpha = 1.0f;
};

constexpr int MT = 8;
constexpr int N_TILE = 64;  // outer route chunk: dequantizes each weight row ONCE across up to 64 tokens

inline float gated_act(const Dims& d, float gate, float up, float limit) {
  if (d.act == ACT_SWIGLUOAI) {
    const float g = std::min(gate, limit);
    const float u = std::min(std::max(up, -limit), limit);
    return (g / (1.0f + std::exp(-g * d.alpha))) * (u + 1.0f);
  }
  if (d.act == ACT_SWIGLU_CLAMP) {
    const float g = std::min(gate, limit);
    const float u = std::min(std::max(up, -limit), limit);
    return (g / (1.0f + std::exp(-g * d.alpha))) * u;
  }
  if (d.act == ACT_SWIGLUSTEP) {
    const float u = std::min(std::max(up, -limit), limit);
    return std::min(gate / (1.0f + std::exp(-gate)), limit) * u;
  }
  return act_apply(d.act, gate) * up;
}

class Pool {
 public:
  Pool(int n, const std::vector<int>& cpus) : n_(n) {
    for (int t = 0; t < n; ++t) {
      int cpu = cpus.empty() ? -1 : cpus[t % cpus.size()];
      th_.emplace_back([this, t, cpu] { loop(t, cpu); });
    }
  }
  ~Pool() {
    {
      std::lock_guard<std::mutex> lk(mu_);
      stop_ = true;
      gen_.fetch_add(1);
    }
    cv_.notify_all();
    for (auto& t : th_) t.join();
  }
  int size() const { return n_; }
  void run(const std::function<void(int)>& fn) {
    job_ = &fn;
    done_.store(0);
    {
      std::lock_guard<std::mutex> lk(mu_);
      gen_.fetch_add(1);
    }
    cv_.notify_all();
    while (done_.load(std::memory_order_acquire) < n_) {
#if defined(__x86_64__) || defined(__i386__)
      _mm_pause();
#endif
    }
    job_ = nullptr;
  }

 private:
  void loop(int t, int cpu) {
    if (cpu >= 0) {
      cpu_set_t set;
      CPU_ZERO(&set);
      CPU_SET(cpu, &set);
      pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
    }
    uint64_t seen = 0;
    while (true) {
      int spins = 0;
      while (gen_.load(std::memory_order_acquire) == seen && spins < 200000) {
#if defined(__x86_64__) || defined(__i386__)
        _mm_pause();
#endif
        ++spins;
      }
      if (gen_.load(std::memory_order_acquire) == seen) {
        std::unique_lock<std::mutex> lk(mu_);
        cv_.wait(lk, [&] { return gen_.load() != seen; });
      }
      seen = gen_.load();
      if (stop_) return;
      (*job_)(t);
      done_.fetch_add(1, std::memory_order_release);
    }
  }
  int n_;
  std::vector<std::thread> th_;
  std::atomic<uint64_t> gen_{0};
  std::atomic<int> done_{0};
  const std::function<void(int)>* job_ = nullptr;
  std::mutex mu_;
  std::condition_variable cv_;
  bool stop_ = false;
};

struct Scratch {
  AlignedVector<float> xf;
  AlignedVector<float> inter_f;
  AlignedVector<uint8_t> gq;
  AlignedVector<uint8_t> xq1;
  AlignedVector<uint16_t> w0_bf16;
  AlignedVector<uint16_t> w1_bf16;
  AlignedVector<uint16_t> inter_bf16;
  AlignedVector<float> dn_out;

  void ensure(int H, int I, size_t max_gu_act_bytes, size_t max_dn_act_bytes) {
    const int Kmax = std::max(H, I);
    xf.resize(size_t(Kmax) + 32);
    inter_f.resize(size_t(MT) * I);
    gq.resize(size_t(MT) * std::max<size_t>(max_dn_act_bytes, 64));
    xq1.resize(std::max<size_t>(max_gu_act_bytes, 64));
    w0_bf16.resize(size_t(Kmax) + 32);
    w1_bf16.resize(size_t(Kmax) + 32);
    inter_bf16.resize(size_t(N_TILE) * I);
    dn_out.resize(size_t(MT) * H);
  }
};

#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512BW__)

inline void row_to_bf16(const ft_ggml_row_kernel& rk, const uint8_t* w_row, int K, uint16_t* dst, float* tmp_f) {
  if (rk.to_bf16 != nullptr) {
    rk.to_bf16(w_row, dst, K);
    return;
  }
  rk.to_float(w_row, tmp_f, K);
  for (int k = 0; k < K; k += 32) {
    const __m512 f0 = _mm512_loadu_ps(tmp_f + k);
    const __m512 f1 = _mm512_loadu_ps(tmp_f + k + 16);
    _mm512_storeu_si512(reinterpret_cast<__m512i*>(dst + k), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
  }
}

template <int M>
inline void dot2_bf16(const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1,
                      const uint16_t* const* __restrict__ xm, int K, float* __restrict__ out0,
                      float* __restrict__ out1) {
  __m512 a0[M], a1[M];
  for (int m = 0; m < M; ++m) {
    a0[m] = _mm512_setzero_ps();
    a1[m] = _mm512_setzero_ps();
  }
  for (int k = 0; k < K; k += 32) {
    const __m512bh v0 = (__m512bh)_mm512_loadu_si512(w0 + k);
    const __m512bh v1 = (__m512bh)_mm512_loadu_si512(w1 + k);
#pragma GCC unroll 8
    for (int m = 0; m < M; ++m) {
      const __m512bh xv = (__m512bh)_mm512_loadu_si512(xm[m] + k);
      a0[m] = _mm512_dpbf16_ps(a0[m], v0, xv);
      a1[m] = _mm512_dpbf16_ps(a1[m], v1, xv);
    }
  }
  for (int m = 0; m < M; ++m) {
    out0[m] = _mm512_reduce_add_ps(a0[m]);
    out1[m] = _mm512_reduce_add_ps(a1[m]);
  }
}

template <int M>
inline void dot1_bf16(const uint16_t* __restrict__ w0, const uint16_t* const* __restrict__ xm, int K,
                      float* __restrict__ out0) {
  __m512 a0[M];
  for (int m = 0; m < M; ++m) a0[m] = _mm512_setzero_ps();
  for (int k = 0; k < K; k += 32) {
    const __m512bh v0 = (__m512bh)_mm512_loadu_si512(w0 + k);
#pragma GCC unroll 8
    for (int m = 0; m < M; ++m) {
      a0[m] = _mm512_dpbf16_ps(a0[m], v0, (__m512bh)_mm512_loadu_si512(xm[m] + k));
    }
  }
  for (int m = 0; m < M; ++m) out0[m] = _mm512_reduce_add_ps(a0[m]);
}

inline void dot2_bf16_n(const uint16_t* __restrict__ w0, const uint16_t* __restrict__ w1,
                        const uint16_t* const* __restrict__ xm, int n, int K, float* __restrict__ out0,
                        float* __restrict__ out1) {
  int off = 0;
  for (; off + 8 <= n; off += 8) dot2_bf16<8>(w0, w1, xm + off, K, out0 + off, out1 + off);
  switch (n - off) {
    case 0: break;
    case 1: dot2_bf16<1>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    case 2: dot2_bf16<2>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    case 3: dot2_bf16<3>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    case 4: dot2_bf16<4>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    case 5: dot2_bf16<5>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    case 6: dot2_bf16<6>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
    default: dot2_bf16<7>(w0, w1, xm + off, K, out0 + off, out1 + off); break;
  }
}

inline void dot1_bf16_n(const uint16_t* __restrict__ w0, const uint16_t* const* __restrict__ xm, int n, int K,
                        float* __restrict__ out0) {
  int off = 0;
  for (; off + 8 <= n; off += 8) dot1_bf16<8>(w0, xm + off, K, out0 + off);
  switch (n - off) {
    case 0: break;
    case 1: dot1_bf16<1>(w0, xm + off, K, out0 + off); break;
    case 2: dot1_bf16<2>(w0, xm + off, K, out0 + off); break;
    case 3: dot1_bf16<3>(w0, xm + off, K, out0 + off); break;
    case 4: dot1_bf16<4>(w0, xm + off, K, out0 + off); break;
    case 5: dot1_bf16<5>(w0, xm + off, K, out0 + off); break;
    case 6: dot1_bf16<6>(w0, xm + off, K, out0 + off); break;
    default: dot1_bf16<7>(w0, xm + off, K, out0 + off); break;
  }
}

// Dequantizes each weight row ONCE across up to N_TILE tokens, then dots in 8-token register tiles.
inline void expert_chunk_bf16(const Layer& L, const Dims& d, const uint8_t* gu_w, const uint8_t* dn_w,
                              const float* sc, const Route* tile, int n, const uint16_t* x_bf16, float* acc_rows,
                              Scratch& s) {
  const int H = d.H, I = d.I;
  const uint16_t* xm[N_TILE];
  const uint16_t* hm[N_TILE];
  float wt[N_TILE];
  const float sg = sc ? sc[0] : 1.0f;
  const float su = sc ? sc[1] : 1.0f;
  const float sd = sc ? sc[2] : 1.0f;
  for (int m = 0; m < n; ++m) {
    xm[m] = x_bf16 + int64_t(tile[m].token) * H;
    hm[m] = s.inter_bf16.data() + size_t(m) * I;
    wt[m] = tile[m].weight * sd;
  }

  float gv[N_TILE], uv[N_TILE];
  for (int i = 0; i < I; ++i) {
    row_to_bf16(L.gu_k, gu_w + size_t(i) * L.gu_k.row_bytes, H, s.w0_bf16.data(), s.xf.data());
    row_to_bf16(L.gu_k, gu_w + size_t(I + i) * L.gu_k.row_bytes, H, s.w1_bf16.data(), s.xf.data());
    dot2_bf16_n(s.w0_bf16.data(), s.w1_bf16.data(), xm, n, H, gv, uv);
    if (sc != nullptr) {
      for (int m = 0; m < n; ++m) {
        gv[m] *= sg;
        uv[m] *= su;
      }
    }
    for (int m = 0; m < n; ++m) {
      s.inter_bf16[size_t(m) * I + i] = f32_to_bf16(gated_act(d, gv[m], uv[m], L.limit));
    }
  }

  float d0[N_TILE], d1[N_TILE];
  int h = 0;
  for (; h + 1 < H; h += 2) {
    row_to_bf16(L.dn_k, dn_w + size_t(h) * L.dn_k.row_bytes, I, s.w0_bf16.data(), s.xf.data());
    row_to_bf16(L.dn_k, dn_w + size_t(h + 1) * L.dn_k.row_bytes, I, s.w1_bf16.data(), s.xf.data());
    dot2_bf16_n(s.w0_bf16.data(), s.w1_bf16.data(), hm, n, I, d0, d1);
    for (int m = 0; m < n; ++m) {
      float* yr = acc_rows + int64_t(tile[m].token) * H;
      yr[h] += wt[m] * d0[m];
      yr[h + 1] += wt[m] * d1[m];
    }
  }
  if (h < H) {
    row_to_bf16(L.dn_k, dn_w + size_t(h) * L.dn_k.row_bytes, I, s.w0_bf16.data(), s.xf.data());
    dot1_bf16_n(s.w0_bf16.data(), hm, n, I, d0);
    for (int m = 0; m < n; ++m) {
      acc_rows[int64_t(tile[m].token) * H + h] += wt[m] * d0[m];
    }
  }
}

inline void expert_single_vnni(const Layer& L, const Dims& d, const uint8_t* gu_w, const uint8_t* dn_w,
                               const float* sc, const Route& rt, const uint16_t* x_bf16, float* acc_rows,
                               Scratch& s) {
  const int H = d.H, I = d.I;
  const uint16_t* xr = x_bf16 + int64_t(rt.token) * H;
  for (int h = 0; h < H; ++h) s.xf[h] = bf16_to_f32(xr[h]);
  L.gu_k.from_float(s.xf.data(), s.xq1.data(), H);
  for (int i = 0; i < I; ++i) {
    float gv = 0.0f, uv = 0.0f;
    L.gu_k.vec_dot(H, &gv, 0, gu_w + size_t(i) * L.gu_k.row_bytes, 0, s.xq1.data(), 0, 1);
    L.gu_k.vec_dot(H, &uv, 0, gu_w + size_t(I + i) * L.gu_k.row_bytes, 0, s.xq1.data(), 0, 1);
    if (sc != nullptr) {
      gv *= sc[0];
      uv *= sc[1];
    }
    s.inter_f[i] = bf16_to_f32(f32_to_bf16(gated_act(d, gv, uv, L.limit)));
  }
  L.dn_k.from_float(s.inter_f.data(), s.gq.data(), I);
  float* yr = acc_rows + int64_t(rt.token) * H;
  const float wt = rt.weight * (sc ? sc[2] : 1.0f);
  for (int h = 0; h < H; ++h) {
    float dv = 0.0f;
    L.dn_k.vec_dot(I, &dv, 0, dn_w + size_t(h) * L.dn_k.row_bytes, 0, s.gq.data(), 0, 1);
    yr[h] += wt * dv;
  }
}

#endif  // __AVX512BF16__

class Executor {
 public:
  Executor(int threads, const std::vector<int>& cpus, const Dims& d, int num_experts)
      : d_(d), E_(num_experts), pool_(threads, cpus), scratch_(threads), acc_(threads) {}

  void set_layer(int layer, const Layer& L) {
    if (int(layers_.size()) <= layer) layers_.resize(layer + 1);
    layers_[layer] = L;
    max_gu_act_bytes_ = std::max(max_gu_act_bytes_, L.gu_k.act_row_bytes);
    max_dn_act_bytes_ = std::max(max_dn_act_bytes_, L.dn_k.act_row_bytes);
    for (auto& s : scratch_) s.ensure(d_.H, d_.I, max_gu_act_bytes_, max_dn_act_bytes_);
  }

  int threads() const { return pool_.size(); }

  int forward(int layer, const uint16_t* x_bf16, int T, const int32_t* ids, const float* w, int topk,
              uint16_t* y_bf16, float* y32) {
    const Layer& L = layers_.at(layer);
    const int H = d_.H, I = d_.I, nt = pool_.size();
    count_.assign(E_ + 1, 0);
    tok_active_.assign(T, 0);
    for (int i = 0; i < T * topk; ++i) {
      if (ids[i] >= 0) {
        ++count_[ids[i] + 1];
        tok_active_[i / topk] = 1;
      }
    }
    for (int e = 0; e < E_; ++e) count_[e + 1] += count_[e];
    routes_.resize(count_[E_]);
    fill_.assign(count_.begin(), count_.end() - 1);
    for (int i = 0; i < T * topk; ++i)
      if (ids[i] >= 0) routes_[fill_[ids[i]]++] = Route{i / topk, w[i]};
    order_.clear();
    for (int e = 0; e < E_; ++e)
      if (count_[e + 1] > count_[e]) order_.push_back(e);
    std::sort(order_.begin(), order_.end(), [&](int a, int b) {
      return count_[a + 1] - count_[a] > count_[b + 1] - count_[b];
    });

#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512BW__)
    const bool use_bf16 = (H % 32 == 0) && (I % 32 == 0) &&
                          (L.gu_k.to_bf16 != nullptr || L.gu_k.to_float != nullptr) &&
                          (L.dn_k.to_bf16 != nullptr || L.dn_k.to_float != nullptr);
#else
    const bool use_bf16 = false;
#endif

    const size_t gu_act_rb = L.gu_k.act_row_bytes;
    const size_t dn_act_rb = L.dn_k.act_row_bytes;

    if (!use_bf16 && !order_.empty()) {
      xq_.resize(size_t(T) * gu_act_rb);
      std::function<void(int)> prep = [&](int tid) {
        Scratch& s = scratch_[tid];
        for (int t = tid; t < T; t += nt) {
          if (!tok_active_[t]) continue;
          const uint16_t* xr = x_bf16 + int64_t(t) * H;
          for (int h = 0; h < H; ++h) s.xf[h] = bf16_to_f32(xr[h]);
          L.gu_k.from_float(s.xf.data(), xq_.data() + size_t(t) * gu_act_rb, H);
        }
      };
      pool_.run(prep);
    }

    for (auto& a : acc_) {
      a.rows.resize(size_t(T) * H);
      a.touched.assign(T, 0);
    }
    next_.store(0);
    const int nexp = int(order_.size());
    if (nexp > 0) {
      std::function<void(int)> work = [&](int tid) {
        Acc& a = acc_[tid];
        Scratch& s = scratch_[tid];
        for (int idx; (idx = next_.fetch_add(1)) < nexp;) {
          const int e = order_[idx];
          const Route* rt = routes_.data() + count_[e];
          const int n = count_[e + 1] - count_[e];
          for (int r = 0; r < n; ++r) {
            if (!a.touched[rt[r].token]) {
              a.touched[rt[r].token] = 1;
              std::memset(a.rows.data() + int64_t(rt[r].token) * H, 0, sizeof(float) * H);
            }
          }
          const uint8_t* gu_w = L.gu + size_t(e) * L.gu_stride;
          const uint8_t* dn_w = L.dn + size_t(e) * L.dn_stride;
          const float* sc =
              L.scales ? reinterpret_cast<const float*>(L.scales + size_t(e) * L.sc_stride) : nullptr;
#if defined(__AVX512BF16__) && defined(__AVX512F__) && defined(__AVX512BW__)
          if (use_bf16) {
            if (n == 1) {
              expert_single_vnni(L, d_, gu_w, dn_w, sc, rt[0], x_bf16, a.rows.data(), s);
              continue;
            }
            for (int off = 0; off < n; off += N_TILE) {
              const int chunk = std::min(N_TILE, n - off);
              if (chunk == 1) {
                expert_single_vnni(L, d_, gu_w, dn_w, sc, rt[off], x_bf16, a.rows.data(), s);
              } else {
                expert_chunk_bf16(L, d_, gu_w, dn_w, sc, rt + off, chunk, x_bf16, a.rows.data(), s);
              }
            }
            continue;
          }
#endif
          for (int off = 0; off < n; off += MT) {
            const int M = std::min(MT, n - off);
            const Route* tile = rt + off;
            for (int i = 0; i < I; ++i) {
              const uint8_t* g_row = gu_w + size_t(i) * L.gu_k.row_bytes;
              const uint8_t* u_row = gu_w + size_t(I + i) * L.gu_k.row_bytes;
              for (int m = 0; m < M; ++m) {
                const uint8_t* xq = xq_.data() + size_t(tile[m].token) * gu_act_rb;
                float gv = 0.0f, uv = 0.0f;
                L.gu_k.vec_dot(H, &gv, 0, g_row, 0, xq, 0, 1);
                L.gu_k.vec_dot(H, &uv, 0, u_row, 0, xq, 0, 1);
                if (sc != nullptr) {
                  gv *= sc[0];
                  uv *= sc[1];
                }
                s.inter_f[size_t(m) * I + i] = bf16_to_f32(f32_to_bf16(gated_act(d_, gv, uv, L.limit)));
              }
            }
            for (int m = 0; m < M; ++m) {
              L.dn_k.from_float(s.inter_f.data() + size_t(m) * I, s.gq.data() + size_t(m) * dn_act_rb, I);
            }
            for (int h = 0; h < H; ++h) {
              const uint8_t* d_row = dn_w + size_t(h) * L.dn_k.row_bytes;
              for (int m = 0; m < M; ++m) {
                float dv = 0.0f;
                L.dn_k.vec_dot(I, &dv, 0, d_row, 0, s.gq.data() + size_t(m) * dn_act_rb, 0, 1);
                if (sc != nullptr) dv *= sc[2];
                a.rows[int64_t(tile[m].token) * H + h] += tile[m].weight * dv;
              }
            }
          }
        }
      };
      pool_.run(work);
    }

    std::function<void(int)> reduce = [&](int tid) {
      for (int t = tid; t < T; t += nt) {
        uint16_t* yr = y32 ? nullptr : y_bf16 + int64_t(t) * H;
        float* yr32 = y32 ? y32 + int64_t(t) * H : nullptr;
        bool any = false;
        for (int k = 0; k < nt; ++k) any |= acc_[k].touched[t] != 0;
        if (!any) {
          if (yr32)
            std::memset(yr32, 0, sizeof(float) * H);
          else
            std::memset(yr, 0, sizeof(uint16_t) * H);
          continue;
        }
        float* dst = yr32 ? yr32 : scratch_[tid].xf.data();
        std::memset(dst, 0, sizeof(float) * H);
        for (int k = 0; k < nt; ++k) {
          if (!acc_[k].touched[t]) continue;
          const float* src = acc_[k].rows.data() + int64_t(t) * H;
          int h = 0;
#if defined(__AVX512F__)
          for (; h + 16 <= H; h += 16) {
            _mm512_storeu_ps(dst + h, _mm512_add_ps(_mm512_loadu_ps(dst + h), _mm512_loadu_ps(src + h)));
          }
#endif
          for (; h < H; ++h) dst[h] += src[h];
        }
        if (!yr32) {
          int h = 0;
#if defined(__AVX512BF16__) && defined(__AVX512F__)
          for (; h + 32 <= H; h += 32) {
            const __m512 f0 = _mm512_loadu_ps(dst + h);
            const __m512 f1 = _mm512_loadu_ps(dst + h + 16);
            _mm512_storeu_si512(reinterpret_cast<__m512i*>(yr + h), (__m512i)_mm512_cvtne2ps_pbh(f1, f0));
          }
#endif
          for (; h < H; ++h) yr[h] = f32_to_bf16(dst[h]);
        }
      }
    };
    pool_.run(reduce);
    return nexp;
  }

 private:
  struct Acc {
    AlignedVector<float> rows;
    std::vector<uint8_t> touched;
  };
  Dims d_;
  int E_;
  Pool pool_;
  std::vector<Layer> layers_;
  size_t max_gu_act_bytes_ = 0;
  size_t max_dn_act_bytes_ = 0;
  std::vector<Scratch> scratch_;
  std::vector<Acc> acc_;
  std::vector<int> count_, fill_, order_;
  std::vector<uint8_t> tok_active_;
  std::vector<Route> routes_;
  AlignedVector<uint8_t> xq_;
  std::atomic<int> next_{0};
};

}  // namespace ggufcpu
