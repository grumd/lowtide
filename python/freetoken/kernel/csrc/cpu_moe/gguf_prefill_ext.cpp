// Python binding for the GGUF CPU prefill expert executor (gguf_cpu.h).
#include <torch/extension.h>

#include <atomic>
#include <memory>
#include <mutex>
#include <stdexcept>
#include <string>

#include "gguf_cpu.h"

namespace {

std::atomic<const ft_ggml_cpu_api*> g_ggml{nullptr};

const ft_ggml_cpu_api& ggml_api() {
  const ft_ggml_cpu_api* api = g_ggml.load();
  if (api == nullptr) {
    throw std::logic_error("GgufCpuPrefill needs a ggml-cpu variant; call set_ggml_cpu first");
  }
  return *api;
}

void set_ggml_cpu(uintptr_t addr) {
  const auto* api = reinterpret_cast<const ft_ggml_cpu_api*>(addr);
  if (api == nullptr || api->abi != FT_GGML_CPU_ABI) {
    throw std::invalid_argument("set_ggml_cpu: not a ggml-cpu kernel table of this build");
  }
  const ft_ggml_cpu_api* prev = nullptr;
  if (!g_ggml.compare_exchange_strong(prev, api) && prev != api) {
    throw std::invalid_argument(std::string("set_ggml_cpu: process already uses ") + prev->name);
  }
}

struct GgufCpuPrefill {
  std::unique_ptr<ggufcpu::Executor> ex;
  ggufcpu::Dims d{};
  int num_experts;

  GgufCpuPrefill(int threads, std::vector<int> cpus, int hidden, int inter, int num_experts_,
                 int act_id, double alpha)
      : num_experts(num_experts_) {
    d.H = hidden;
    d.I = inter;
    d.act = act_id;
    d.alpha = static_cast<float>(alpha);
    ex = std::make_unique<ggufcpu::Executor>(threads, cpus, d, num_experts);
  }

  void set_layer(int layer, torch::Tensor gu, torch::Tensor dn, c10::optional<torch::Tensor> scales,
                 int gate_up_type, int down_type, double limit, int64_t gu_stride, int64_t dn_stride,
                 int64_t sc_stride) {
    const auto& api = ggml_api();
    static std::once_flag init_once;
    std::call_once(init_once, api.init);
    TORCH_CHECK(gu.device().is_cpu() && gu.size(0) > 0 && gu.size(0) <= num_experts, "gate_up must be a CPU [E, ...] tensor");
    TORCH_CHECK(dn.device().is_cpu() && dn.size(0) > 0 && dn.size(0) <= num_experts, "down must be a CPU [E, ...] tensor");
    ggufcpu::Layer L{};
    auto resolve = [&](int type, int k, const char* role) {
      ft_ggml_row_kernel rk{};
      const int rc = api.row_kernel(type, k, &rk);
      const std::string name = api.type_name(type);
      TORCH_CHECK(rc != FT_GGML_NO_KERNEL, "ggml-cpu has no dot product for ", name, " (", role, ")");
      TORCH_CHECK(rc == FT_GGML_OK, "ggml-cpu ", name, " ", role, " K=", k, " is not whole blocks");
      return rk;
    };
    L.gu_k = resolve(gate_up_type, d.H, "gate_up");
    L.dn_k = resolve(down_type, d.I, "down");
    L.gu = reinterpret_cast<const uint8_t*>(gu.data_ptr());
    L.dn = reinterpret_cast<const uint8_t*>(dn.data_ptr());
    L.gu_stride = gu_stride > 0 ? static_cast<size_t>(gu_stride) : static_cast<size_t>(2) * d.I * L.gu_k.row_bytes;
    L.dn_stride = dn_stride > 0 ? static_cast<size_t>(dn_stride) : static_cast<size_t>(d.H) * L.dn_k.row_bytes;
    if (scales.has_value()) {
      const auto& sc = scales.value();
      TORCH_CHECK(sc.device().is_cpu() && sc.scalar_type() == at::kFloat && sc.size(0) > 0 && sc.size(0) <= num_experts,
                  "scales must be a CPU fp32 [E, 4] tensor");
      L.scales = reinterpret_cast<const uint8_t*>(sc.data_ptr());
      L.sc_stride = sc_stride > 0 ? static_cast<size_t>(sc_stride) : 4 * sizeof(float);
    }
    L.limit = static_cast<float>(limit);
    TORCH_CHECK(L.limit > 0, "the clamp limit must be positive (+inf for none)");
    ex->set_layer(layer, L);
  }

  int64_t forward(int layer, torch::Tensor x, torch::Tensor ids, torch::Tensor w, torch::Tensor y,
                  bool /*precise*/) {
    TORCH_CHECK(x.device().is_cpu() && x.scalar_type() == at::kBFloat16 && x.is_contiguous() && x.dim() == 2 &&
                    x.size(1) == d.H,
                "x must be a contiguous host bf16 [T, hidden]");
    const int64_t T = x.size(0);
    TORCH_CHECK(ids.device().is_cpu() && ids.scalar_type() == at::kInt && ids.is_contiguous() && ids.dim() == 2 &&
                    ids.size(0) >= T,
                "ids must be a contiguous host int32 [T, top_k]");
    TORCH_CHECK(w.device().is_cpu() && w.scalar_type() == at::kFloat && w.is_contiguous() && w.sizes() == ids.sizes(),
                "weights must be a contiguous host float32 shaped like ids");
    const bool y32 = y.scalar_type() == at::kFloat;
    TORCH_CHECK(y.device().is_cpu() && (y32 || y.scalar_type() == at::kBFloat16) && y.is_contiguous() &&
                    y.size(0) >= T && y.size(1) == d.H,
                "y must be a contiguous host bf16 or float32 [T, hidden]");
    const int topk = static_cast<int>(ids.size(1));
    const int32_t* idp = ids.data_ptr<int32_t>();
    for (int64_t i = 0; i < T * topk; ++i) TORCH_CHECK(idp[i] < num_experts, "expert id out of range");
    py::gil_scoped_release release;
    uint16_t* yb = y32 ? nullptr : reinterpret_cast<uint16_t*>(y.data_ptr<at::BFloat16>());
    float* yf = y32 ? y.data_ptr<float>() : nullptr;
    return ex->forward(layer, reinterpret_cast<const uint16_t*>(x.data_ptr<at::BFloat16>()), static_cast<int>(T), idp,
                       w.data_ptr<float>(), topk, yb, yf);
  }

  int threads() const { return ex->threads(); }
};

}  // namespace

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
  m.def("set_ggml_cpu", &set_ggml_cpu, py::arg("api"));
  py::class_<GgufCpuPrefill>(m, "GgufCpuPrefill")
      .def(py::init<int, std::vector<int>, int, int, int, int, double>(),
           py::arg("threads"), py::arg("cpus"), py::arg("hidden"), py::arg("inter"),
           py::arg("num_experts"), py::arg("act_id") = 0, py::arg("alpha") = 1.0)
      .def("set_layer", &GgufCpuPrefill::set_layer,
           py::arg("layer"), py::arg("gu"), py::arg("dn"), py::arg("scales"),
           py::arg("gate_up_type"), py::arg("down_type"), py::arg("limit"),
           py::arg("gu_stride") = 0, py::arg("dn_stride") = 0, py::arg("sc_stride") = 0)
      .def("forward", &GgufCpuPrefill::forward,
           py::arg("layer"), py::arg("x"), py::arg("ids"), py::arg("w"),
           py::arg("y"), py::arg("precise") = false)
      .def_property_readonly("threads", &GgufCpuPrefill::threads);
}
