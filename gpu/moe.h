#pragma once

#include "ir.h"

#include <functional>
#include <tuple>

namespace mlx_ir {
std::tuple<mlx::core::array, mlx::core::array, mlx::core::array> moe_feed_forward(
    const IRop& op, bool training,
    const std::function<const mlx::core::array&(int)>& input_at);
} // namespace mlx_ir
