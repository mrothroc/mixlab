#pragma once

#include "ir.h"

namespace mlx_ir {
std::vector<mlx::core::array> spatial_normalization(
    const IRop& op, const std::vector<mlx::core::array>& inputs, bool training);
mlx::core::array spatial_pool(const IRop& op, const mlx::core::array& input);
mlx::core::array spatial_xcorr(const mlx::core::array& z, const mlx::core::array& x);
mlx::core::array spatial_convolution(const IRop& op, const std::vector<mlx::core::array>& inputs);
mlx::core::array spatial_pad(const IRop& op, const mlx::core::array& input);
}
