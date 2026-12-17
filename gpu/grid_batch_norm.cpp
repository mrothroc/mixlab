#include "grid_spatial.h"

#include <cmath>
#include <stdexcept>

namespace mx = mlx::core;
namespace mlx_ir {
namespace {
// The optimizer transaction, not the forward, owns the eventual writes.
std::vector<mx::array> reduce_observations(
    const IRop& op, const std::vector<mx::array>& inputs, bool training) {
  if ((inputs.size() != 4 && inputs.size() != 6) || op.n_outputs != 2 ||
      op.n_int_params || op.n_float_params != 1 ||
      !(op.float_params[0] > 0 && op.float_params[0] <= 1))
    throw std::runtime_error("invalid spatial EMA contract");
  for (const auto& x : inputs) {
    if (x.shape() != inputs[0].shape())
      throw std::runtime_error("incompatible spatial statistic shapes");
  }
  if (!training) return {inputs[0], inputs[1]};
  const float rate = op.float_params[0];
  std::vector<mx::array> next;
  for (int i = 0; i < 2; ++i) {
    auto obs = inputs[i+2];
    if (inputs.size() == 6) obs = (obs + inputs[i+4]) * mx::array(0.5f);
    next.push_back(mx::stop_gradient(inputs[i] * mx::array(1-rate) + obs * mx::array(rate)));
  }
  return next;
}
}  // namespace

std::vector<mx::array> spatial_normalization(
    const IRop& op, const std::vector<mx::array>& inputs, bool training) {
  if (op.type == OP_SPATIAL_EMA) return reduce_observations(op, inputs, training);
  const bool supervised = inputs.size() == 6;
  if ((!supervised && inputs.size() != 5) || op.n_outputs != (supervised ? 3 : 1) ||
      op.n_int_params || op.n_float_params || inputs[0].ndim() != 4 ||
      (supervised && inputs[5].size() != 1))
    throw std::runtime_error("invalid spatial_batch_norm contract");
  auto x = mx::astype(inputs[0], mx::float32);
  int c = x.shape(3);
  for (int i = 1; i < 5; ++i) {
    if (inputs[i].shape() != mx::Shape{c} && inputs[i].shape() != mx::Shape{1,c})
      throw std::runtime_error("spatial_batch_norm requires channel vectors");
  }
  const auto& gamma = inputs[1];
  const auto& beta = inputs[2];
  if (!training || !supervised) {
    auto y = (x - inputs[3]) / inputs[4] * gamma + beta;
    if (supervised) return {y, inputs[3], inputs[4]};
    return {y};
  }

  // Ignore padding even when previous layers have biased the padded rows.
  auto count = mx::reshape(inputs[5], {});
  auto valid = mx::reshape(mx::less(mx::arange(x.shape(0), mx::float32), count),
                           {x.shape(0),1,1,1});
  auto size = count * mx::array(float(x.shape(1)) * x.shape(2));
  auto zero = mx::array(0.0f);
  auto real = mx::where(valid, x, zero);
  const std::vector<int> axes{0,1,2};
  auto mu = mx::sum(real, axes) / size;
  auto centered = mx::where(valid, real - mu, zero);
  auto sigma = mx::sqrt(mx::sum(mx::square(centered), axes) / size + mx::array(1e-5f));
  auto y = mx::where(valid, centered / sigma * gamma + beta, zero);
  return {y, mx::stop_gradient(mx::reshape(mu, inputs[3].shape())),
             mx::stop_gradient(mx::reshape(sigma, inputs[4].shape()))};
}
}  // namespace mlx_ir
