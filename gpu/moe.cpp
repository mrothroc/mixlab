#include "moe.h"
#include "mlx_bridge.h"

#include <mlx/utils.h>

#include <cstdio>
#include <cstdlib>
#include <limits>
#include <mutex>
#include <optional>
#include <stdexcept>
#include <string_view>

namespace mx = mlx::core;
namespace mlx_ir {
namespace {

enum MoEExpertType {
  MOE_EXPERT_SWIGLU = 0,
  MOE_EXPERT_GEGLU = 1,
  MOE_EXPERT_MLP = 2,
};

enum MoEActivationType {
  MOE_ACT_SILU = 0,
  MOE_ACT_GELU = 1,
  MOE_ACT_RELU = 2,
  MOE_ACT_LEAKY_RELU_SQ = 3,
};

mx::array moe_activation(const mx::array& x, int activation, float leaky_slope) {
  auto gelu_tanh = [](const mx::array& v) {
    return 0.5f * v * (1.0f + mx::tanh(0.7978845608f * (v + 0.044715f * v * mx::square(v))));
  };
  switch (activation) {
    case MOE_ACT_SILU:
      return x * mx::sigmoid(x);
    case MOE_ACT_GELU:
      return gelu_tanh(x);
    case MOE_ACT_RELU:
      return mx::maximum(x, mx::zeros_like(x));
    case MOE_ACT_LEAKY_RELU_SQ: {
      auto y = mx::where(mx::greater(x, mx::array(0.0f)), x, x * mx::array(leaky_slope));
      return mx::square(y);
    }
    default:
      throw std::runtime_error("OP_MOE_FEED_FORWARD unsupported activation");
  }
}

struct Expert {
  int type;
  int activation;
  float slope;

  int parts() const { return type == MOE_EXPERT_MLP ? 2 : 3; }

  template <typename Project>
  mx::array apply(const mx::array& x, Project project) const {
    auto hidden = project(x, 0);
    if (type == MOE_EXPERT_MLP) {
      return project(moe_activation(hidden, activation, slope), 1);
    }
    // Keep the historical sigmoid gate of MoE SwiGLU (also used in export).
    auto gate = type == MOE_EXPERT_SWIGLU
        ? mx::sigmoid(hidden) : moe_activation(hidden, MOE_ACT_GELU, 0.0f);
    return project(gate * project(x, 1), 2);
  }
};

using Matrices = std::vector<std::vector<mx::array>>;

mx::array sorted_delta(const Expert& expert, const Matrices& weights,
                       const mx::array& x, const mx::array& ids, const mx::array& gates) {
  auto flat = mx::reshape(ids, {-1});
  auto order = mx::stop_gradient(mx::argsort(flat));
  auto undo = mx::stop_gradient(mx::argsort(order));
  auto grouped_ids = mx::stop_gradient(mx::take(flat, order, 0));
  // Physically group the LHS as well as the expert IDs. This lets MLX's
  // sorted VJP reduce by expert without per-route matrices in backward.
  auto rows = mx::floor_divide(order, mx::array(ids.shape(1), mx::uint32));
  // CUDA grouped GEMM uses stride(-2) to advance between routed rows.
  // expand_dims inserts stride 1 in MLX 0.32.4; reshape gives stride D.
  auto grouped_x = mx::reshape(mx::take(x, rows, 0), {-1, 1, x.shape(1)});
  auto projected = expert.apply(grouped_x, [&](const mx::array& a, int part) {
    // Stack graph operands, never cached buffers: every update or restore
    // supplies fresh weights and receives gradients in checkpoint order.
    auto bank = mx::stack(weights[part], 0);
    return mx::gather_mm(a, bank, std::nullopt, grouped_ids, true);
  });
  auto routed = mx::reshape(mx::take(projected, undo, 0),
                            {x.shape(0), ids.shape(1), x.shape(1)});
  return mx::sum(routed * mx::expand_dims(gates, -1), 1);
}

// Compute P(expert) * fraction of top-k slots, for one expert (dense)
// or all experts together (sparse). Only the probabilities carry gradients.
mx::array balance_terms(const mx::array& selected, const mx::array& probabilities) {
  auto counts = mx::sum(mx::astype(selected, mx::float32), 1);
  return mx::mean(probabilities, 0) * mx::mean(counts / float(selected.shape(1)), 0);
}

bool use_sorted(bool fp32, bool training, int n, int d, int f, int e, int k, int type) {
  const char* env = std::getenv("MIXLAB_MOE_PATH");
  std::string_view mode = env ? env : "";
  if (!mode.empty() && mode != "auto" && mode != "dense" && mode != "sorted") {
    throw std::runtime_error("MIXLAB_MOE_PATH must be auto, dense or sorted");
  }
  // Qualification is per backend and use: replay gains do not imply a
  // faster optimizer step. Bound even diagnostic runs to small route banks.
  const std::string_view device = mlx_device_name();
  const bool metal = device == "Apple M1 Max" && (n == 128 || (!training && n == 512));
  const bool cuda = device == "NVIDIA GeForce RTX 4090" && (n == 512 || (!training && n == 128));
  const bool eligible = (metal || cuda) && type == MOE_EXPERT_SWIGLU &&
                        d == 128 && f == 256 && e == 16 && k == 2;
  const char* fallback = nullptr;
  if (mode == "dense") {
    fallback = "forced";
  } else if (!fp32 || mx::env::enable_tf32()) {
    fallback = "precision";
  } else if (mx::default_device() != mx::Device::gpu) {
    fallback = "cpu";
  } else if (mode == "sorted") {
    if (n > 512 || d > 128 || f > 256 || e > 16) fallback = "probe-limit";
  } else if (!eligible) {
    fallback = "unqualified";
  }
  const bool sorted = fallback == nullptr;
  const char* trace = std::getenv("MIXLAB_TRACE_MOE");
  if (trace && std::string_view(trace) == "1") {
    static std::once_flag reported[2][2];
    std::call_once(reported[training][sorted], [&] {
      std::fprintf(stderr, "moe path=%s N=%d D=%d F=%d E=%d K=%d type=%d training=%d reason=%s\n",
                   sorted ? "sorted" : "dense", n, d, f, e, k, type, training,
                   fallback ? fallback : (mode == "sorted" ? "probe" : "qualified"));
    });
  }
  return sorted;
}

} // namespace

std::tuple<mx::array, mx::array, mx::array> moe_feed_forward(
    const IRop& op, bool training,
    const std::function<const mx::array&(int)>& input_at) {
  if (op.n_int_params < 8) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD requires B,T,D,E,topK,expertType,ffn,activation");
  }
  const int B = op.int_params[0];
  const int T = op.int_params[1];
  const int D = op.int_params[2];
  const int E = op.int_params[3];
  const int top_k = op.int_params[4];
  const int expert_type = op.int_params[5];
  const int ffn = op.int_params[6];
  const int activation = op.int_params[7];
  const float leaky_slope = (op.n_float_params > 0) ? op.float_params[0] : 0.0f;
  if (B <= 0 || T <= 0 || B > std::numeric_limits<int>::max() / T ||
      D <= 0 || E <= 0 || top_k <= 0 || top_k > E || ffn <= 0) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD invalid dimensions");
  }
  const int N = B * T;
  const auto& x = input_at(0);
  const auto& router_w = input_at(1);
  if (x.ndim() != 2 || x.shape(0) != N || x.shape(1) != D) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD expects x shape [B*T,D]");
  }
  if (router_w.ndim() != 2 || router_w.shape(0) != D || router_w.shape(1) != E) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD expects router_w shape [D,num_experts]");
  }

  if (expert_type < MOE_EXPERT_SWIGLU || expert_type > MOE_EXPERT_MLP) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD unsupported expert type");
  }
  const Expert expert{expert_type, activation, leaky_slope};
  if (E > (std::size(op.inputs) - 2) / expert.parts() ||
      op.n_inputs != 2 + E * expert.parts()) {
    throw std::runtime_error("OP_MOE_FEED_FORWARD unexpected expert weight input count");
  }

  Matrices weights(expert.parts());
  bool fp32 = x.dtype() == mx::float32 && router_w.dtype() == mx::float32;
  for (int e = 0; e < E; ++e) {
    for (int p = 0; p < expert.parts(); ++p) {
      const auto& w = input_at(2 + e * expert.parts() + p);
      bool down = p == expert.parts() - 1;
      if (w.ndim() != 2 || w.shape(0) != (down ? ffn : D) || w.shape(1) != (down ? D : ffn)) {
        throw std::runtime_error("OP_MOE_FEED_FORWARD invalid expert matrix shape");
      }
      fp32 = fp32 && w.dtype() == mx::float32;
      weights[p].push_back(w);
    }
  }

  auto probs = mx::softmax(mx::matmul(x, router_w), -1);
  auto top_idx = mx::stop_gradient(mx::slice(mx::argsort(-probs, -1), {0, 0}, {N, top_k}));
  auto top_probs = mx::take_along_axis(probs, top_idx, 1);
  auto top_norm = top_probs / mx::maximum(mx::sum(top_probs, 1, true), mx::array(1e-12f, mx::float32));

  auto out = mx::zeros({N, D}, mx::float32);
  auto aux = mx::array(0.0f);
  if (use_sorted(fp32, training, N, D, ffn, E, top_k, expert_type)) {
    out = sorted_delta(expert, weights, x, top_idx, top_norm);
    auto selected = mx::expand_dims(top_idx, -1) == mx::arange(E);
    aux = mx::sum(balance_terms(selected, probs));
  } else {
    for (int e = 0; e < E; ++e) {
      auto selected = top_idx == mx::array(e, mx::int32);
      auto gate = mx::sum(mx::where(selected, top_norm, mx::zeros_like(top_norm)), 1, true);
      auto delta = expert.apply(x, [&](const mx::array& a, int part) {
        return mx::matmul(a, weights[part][e]);
      });
      out = out + delta * gate;
      auto p = mx::reshape(mx::slice(probs, {0, e}, {N, e + 1}), {N});
      auto term = balance_terms(selected, p);
      aux = e == 0 ? term : aux + term;
    }
  }
  aux = aux * float(E);

  auto safe_probs = mx::maximum(probs, mx::array(1e-12f, mx::float32));
  auto entropy = -mx::mean(mx::sum(probs * mx::log(safe_probs), 1));
  return {mx::astype(out, mx::float32), mx::astype(aux, mx::float32), mx::astype(entropy, mx::float32)};
}

} // namespace mlx_ir
