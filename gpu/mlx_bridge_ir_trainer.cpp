#include "mlx_bridge_internal.h"
#include "group_runtime.h"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <iostream>
#include <stdexcept>
#include <vector>

namespace {

std::vector<mx::array> read_weight_arrays(int64_t* weight_handles, int n_weights) {
  std::vector<mx::array> weights;
  weights.reserve(static_cast<size_t>(n_weights));
  for (int i = 0; i < n_weights; ++i) {
    auto w = get_handle(weight_handles[i]);
    if (!w) {
      throw std::runtime_error("invalid weight handle");
    }
    weights.push_back(*w);
  }
  return weights;
}

std::vector<mlx_ir::WeightOptimizerSpec> read_weight_specs(
    const mlx_ir_weight_optimizer* weight_optimizers,
    int n_weight_optimizers) {
  std::vector<mlx_ir::WeightOptimizerSpec> specs;
  specs.reserve(static_cast<size_t>(n_weight_optimizers));
  for (int i = 0; i < n_weight_optimizers; ++i) {
    if (weight_optimizers[i].group_index < 0) {
      throw std::runtime_error("negative optimizer group index");
    }
    specs.push_back(mlx_ir::WeightOptimizerSpec{
        static_cast<uint32_t>(weight_optimizers[i].group_index),
        weight_optimizers[i].decay != 0,
        weight_optimizers[i].frozen != 0,
        weight_optimizers[i].muon_view,
    });
  }
  return specs;
}

std::vector<mlx_ir::OptimizerGroupConfig> read_optimizer_groups(
    const mlx_ir_optimizer_group* optimizer_groups,
    int n_optimizer_groups) {
  std::vector<mlx_ir::OptimizerGroupConfig> groups;
  groups.reserve(static_cast<size_t>(n_optimizer_groups));
  for (int i = 0; i < n_optimizer_groups; ++i) {
    mlx_ir::OptimizerKind kind;
    switch (optimizer_groups[i].kind) {
      case 0:
        kind = mlx_ir::OptimizerKind::AdamW;
        break;
      case 1:
        kind = mlx_ir::OptimizerKind::Muon;
        break;
      case 2:
        kind = mlx_ir::OptimizerKind::SGD;
        break;
      case 3:
        kind = mlx_ir::OptimizerKind::Lamb;
        break;
      case 4:
        kind = mlx_ir::OptimizerKind::SGDCoupled;
        break;
      default:
        throw std::runtime_error("unsupported optimizer kind");
    }
    mlx_ir::NewtonSchulzVariant newton_schulz_variant;
    switch (optimizer_groups[i].newton_schulz_variant) {
      case 0:
        newton_schulz_variant = mlx_ir::NewtonSchulzVariant::Fixed;
        break;
      case 1:
        newton_schulz_variant = mlx_ir::NewtonSchulzVariant::PolarExpress;
        break;
      default:
        throw std::runtime_error("unsupported newton-schulz variant");
    }
    mlx_ir::MuonNormalization muon_normalization;
    switch (optimizer_groups[i].muon_normalization) {
      case 0:
        muon_normalization = optimizer_groups[i].row_normalize != 0
            ? mlx_ir::MuonNormalization::RowL2
            : mlx_ir::MuonNormalization::None;
        break;
      case 1:
        muon_normalization = mlx_ir::MuonNormalization::RowL2;
        break;
      case 2:
        muon_normalization = mlx_ir::MuonNormalization::NorMuon;
        break;
      default:
        throw std::runtime_error("unsupported Muon normalization");
    }
    groups.push_back(mlx_ir::OptimizerGroupConfig{
        kind,
        optimizer_groups[i].lr,
        optimizer_groups[i].beta1,
        optimizer_groups[i].beta2,
        optimizer_groups[i].eps,
        optimizer_groups[i].weight_decay,
        optimizer_groups[i].lamb_trust_ratio_cap,
        optimizer_groups[i].cautious_weight_decay != 0,
        optimizer_groups[i].cautious_weight_decay_activation_step,
        optimizer_groups[i].backend_steps,
        newton_schulz_variant,
        optimizer_groups[i].nesterov != 0,
        muon_normalization,
    });
  }
  return groups;
}

float effective_lr_scale(const mlx_ir::IRTrainer& trainer, float lr) {
  if (trainer.default_base_lr <= 0.0f) {
    return 1.0f;
  }
  return lr / trainer.default_base_lr;
}

mlx_ir::QATMode parse_qat_mode(const char* mode) {
  if (!mode || mode[0] == '\0') {
    return mlx_ir::QATMode::None;
  }
  if (std::strcmp(mode, "none") == 0) {
    return mlx_ir::QATMode::None;
  }
  if (std::strcmp(mode, "int8") == 0) {
    return mlx_ir::QATMode::Int8;
  }
  if (std::strcmp(mode, "int6") == 0) {
    return mlx_ir::QATMode::Int6;
  }
  throw std::runtime_error("unsupported QAT mode");
}

} // namespace

extern "C" {

int64_t mlx_ir_create_trainer(
    int64_t program,
    int64_t* weight_handles,
    int n_weights,
    const int* decay_flags,
    float lr,
    float beta1,
    float beta2,
    float eps,
    float wd,
    float max_grad_norm) {
  if (program <= 0 || !weight_handles || n_weights <= 0 || !decay_flags) {
    return 0;
  }
  mlx_ir_optimizer_group group = {
      0,
      lr,
      beta1,
      beta2,
      eps,
      wd,
      10.0f,
      0,
      0,
      5,
      0,
      1,
      0,
      0,
  };
  std::vector<mlx_ir_weight_optimizer> specs(static_cast<size_t>(n_weights));
  for (int i = 0; i < n_weights; ++i) {
    specs[static_cast<size_t>(i)] = mlx_ir_weight_optimizer{0, decay_flags[i] != 0 ? 1 : 0, 0};
  }
  return mlx_ir_create_trainer_v2(
      program,
      weight_handles,
      n_weights,
      specs.data(),
      n_weights,
      &group,
      1,
      max_grad_norm,
      lr,
      0);
}

int64_t mlx_ir_create_trainer_v2(
    int64_t program,
    int64_t* weight_handles,
    int n_weights,
    const mlx_ir_weight_optimizer* weight_optimizers,
    int n_weight_optimizers,
    const mlx_ir_optimizer_group* optimizer_groups,
    int n_optimizer_groups,
    float max_grad_norm,
    float default_base_lr,
    int compute_dtype) {
  if (program <= 0 || !weight_handles || n_weights <= 0 || !weight_optimizers || !optimizer_groups ||
      n_weight_optimizers != n_weights || n_optimizer_groups <= 0) {
    return 0;
  }
  try {
    if (mlx_init() != 0) {
      return 0;
    }
    auto prog = get_ir_program(program);
    if (!prog || prog->n_weights != n_weights) {
      return 0;
    }
    auto weights = read_weight_arrays(weight_handles, n_weights);
    auto specs = read_weight_specs(weight_optimizers, n_weight_optimizers);
    auto groups = read_optimizer_groups(optimizer_groups, n_optimizer_groups);
    auto trainer = mlx_ir::create_ir_trainer(
        *prog, weights, specs, groups, max_grad_norm, default_base_lr, compute_dtype);
    return alloc_ir_trainer(std::move(trainer));
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_create_trainer_v2", e);
    return 0;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_create_trainer_v2 unknown exception" << std::endl;
    return 0;
  }
}

float mlx_ir_trainer_step_named(int64_t trainer, const mlx_tensor_input* inputs, int n_inputs) {
  clear_bridge_error();
  if (!inputs || n_inputs <= 0) {
    set_bridge_error_message("invalid trainer inputs");
    return std::nanf("");
  }
  try {
    if (mlx_init() != 0) {
      set_bridge_error_message("MLX initialization failed");
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      set_bridge_error_message("invalid trainer handle");
      return std::nanf("");
    }
    auto input_map = to_tensor_map(inputs, n_inputs);
    return t->step_named(input_map);
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_step_named", e);
    return std::nanf("");
  } catch (...) {
    set_bridge_error_message("unknown exception");
    std::cerr << "[mlx_bridge] mlx_ir_trainer_step_named unknown exception" << std::endl;
    return std::nanf("");
  }
}

int mlx_ir_trainer_set_program(int64_t trainer, int64_t program) {
  if (trainer <= 0 || program <= 0) {
    return -1;
  }
  try {
    if (mlx_init() != 0) {
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    auto prog = get_ir_program(program);
    if (!t || !prog) {
      return -1;
    }
    t->set_program(*prog);
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_program", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_program unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_set_group_runtime(int64_t trainer, int64_t group_runtime) {
  try {
    auto t = get_ir_trainer(trainer);
    auto* runtime = mlx_ir::group_runtime_from_handle(group_runtime);
    if (!t || !runtime) {
      return -1;
    }
    t->set_distributed_group(
        runtime->group(), runtime->rank(), runtime->world_size());
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_group_runtime", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_group_runtime unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_set_distributed_options(
    int64_t trainer,
    uint64_t gradient_bucket_bytes,
    int accumulation_steps) {
  try {
    auto t = get_ir_trainer(trainer);
    if (!t || t->step_count != 0 || t->uses_staged_updates() ||
        gradient_bucket_bytes == 0 || accumulation_steps <= 0) {
      return -1;
    }
    t->distributed_gradient_bucket_bytes =
        static_cast<size_t>(gradient_bucket_bytes);
    t->distributed_accumulation_steps = accumulation_steps;
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_distributed_options", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_distributed_options unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_distributed_bucket_metadata(
    int64_t trainer,
    uint64_t* target_bytes,
    uint64_t* total_bytes,
    uint64_t* digest,
    int* bucket_count) {
  auto t = get_ir_trainer(trainer);
  if (!t || !t->distributed_context_active || !target_bytes || !total_bytes ||
      !digest || !bucket_count) {
    return -1;
  }
  *target_bytes = static_cast<uint64_t>(
      t->distributed_gradient_bucket_plan.target_bytes);
  *total_bytes = static_cast<uint64_t>(
      t->distributed_gradient_bucket_plan.total_bytes);
  *digest = t->distributed_gradient_bucket_plan.digest;
  *bucket_count = static_cast<int>(
      t->distributed_gradient_bucket_plan.buckets.size());
  return 0;
}

int mlx_ir_trainer_distributed_step_telemetry(
    int64_t trainer,
    uint64_t* total_us,
    uint64_t* compute_us,
    uint64_t* wait_us,
    uint64_t* collective_us,
    uint64_t* gradient_all_reduce_us,
    uint64_t* microsteps,
    uint64_t* optimizer_attempts) {
  auto t = get_ir_trainer(trainer);
  if (!t || !t->distributed_context_active || !total_us || !compute_us ||
      !wait_us || !collective_us || !gradient_all_reduce_us || !microsteps ||
      !optimizer_attempts) {
    return -1;
  }
  *total_us = t->last_distributed_total_us;
  *compute_us = t->last_distributed_compute_us;
  *wait_us = t->last_distributed_wait_us;
  *collective_us = t->last_distributed_collective_us;
  *gradient_all_reduce_us =
      t->last_distributed_gradient_all_reduce_us;
  *microsteps = t->distributed_microstep_count;
  *optimizer_attempts = static_cast<uint64_t>(t->step_count);
  return 0;
}

int mlx_ir_trainer_argument_layout_rebuilds(
    int64_t trainer,
    uint64_t* rebuilds) {
  auto t = get_ir_trainer(trainer);
  if (!t || !rebuilds) {
    return -1;
  }
  *rebuilds = t->cached_named_step_argument_layout_rebuilds;
  return 0;
}

int mlx_ir_trainer_set_test_pre_update_bad(int64_t trainer, int enabled) {
  auto t = get_ir_trainer(trainer);
  if (!t || !t->distributed_context_active) {
    return -1;
  }
  t->distributed_test_pre_update_bad = enabled != 0;
  return 0;
}

int mlx_ir_trainer_set_next_loss_normalizer(
    int64_t trainer,
    float loss_normalizer) {
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    t->set_next_loss_normalizer(loss_normalizer);
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_next_loss_normalizer", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_next_loss_normalizer unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_last_stage_trace(int64_t trainer, char* out, int out_size) {
  auto t = get_ir_trainer(trainer);
  if (!t) {
    return -1;
  }
  std::string trace;
  for (size_t i = 0; i < t->last_step_stage_trace.size(); ++i) {
    if (i > 0) {
      trace.push_back(',');
    }
    trace += t->last_step_stage_trace[i];
  }
  const int required = static_cast<int>(trace.size()) + 1;
  if (!out || out_size <= 0) {
    return required;
  }
  if (out_size < required) {
    return -1;
  }
  std::memcpy(out, trace.c_str(), static_cast<size_t>(required));
  return required;
}

int mlx_ir_trainer_set_step_output_names(
    int64_t trainer,
    const char** output_names,
    int n_outputs) {
  if (n_outputs < 0 || (n_outputs > 0 && !output_names)) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    std::vector<std::string> names;
    names.reserve(static_cast<size_t>(n_outputs));
    for (int i = 0; i < n_outputs; ++i) {
      if (!output_names[i] || output_names[i][0] == '\0') {
        return -1;
      }
      names.emplace_back(output_names[i]);
    }
    t->set_training_step_extra_output_names(names);
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_step_output_names", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_step_output_names unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_submit_step(int64_t trainer, const mlx_tensor_input* inputs, int n_inputs) {
  clear_bridge_error();
  if (!inputs || n_inputs <= 0) {
    set_bridge_error_message("invalid trainer inputs");
    return -1;
  }
  try {
    if (mlx_init() != 0) {
      set_bridge_error_message("MLX initialization failed");
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      set_bridge_error_message("invalid trainer handle");
      return -1;
    }
    auto input_map = to_tensor_map(inputs, n_inputs);
    t->submit_step(input_map);
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_submit_step", e);
    return -1;
  } catch (...) {
    set_bridge_error_message("unknown exception");
    std::cout << "[mlx_bridge] mlx_ir_trainer_submit_step unknown exception" << std::endl;
    return -1;
  }
}

float mlx_ir_trainer_collect_loss(int64_t trainer) {
  clear_bridge_error();
  try {
    if (mlx_init() != 0) {
      set_bridge_error_message("MLX initialization failed");
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      set_bridge_error_message("invalid trainer handle");
      return std::nanf("");
    }
    return t->collect_loss();
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_collect_loss", e);
    return std::nanf("");
  } catch (...) {
    set_bridge_error_message("unknown exception");
    std::cerr << "[mlx_bridge] mlx_ir_trainer_collect_loss unknown exception" << std::endl;
    return std::nanf("");
  }
}

void mlx_ir_trainer_flush(int64_t trainer) {
  try {
    if (mlx_init() != 0) {
      return;
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return;
    }
    t->flush();
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_flush", e);
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_flush unknown exception" << std::endl;
  }
}

float mlx_ir_trainer_evaluate_named(int64_t trainer, const mlx_tensor_input* inputs, int n_inputs) {
  try {
    if (mlx_init() != 0) {
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t || !inputs || n_inputs <= 0) {
      return std::nanf("");
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    return t->evaluate_named(tensor_map);
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_evaluate_named", e);
    return std::nanf("");
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_evaluate_named unknown exception" << std::endl;
    return std::nanf("");
  }
}

float mlx_ir_trainer_evaluate_named_with_outputs(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    const char** output_names,
    int n_outputs) {
  try {
    if (mlx_init() != 0) {
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t || !inputs || n_inputs <= 0 || !output_names || n_outputs <= 0) {
      return std::nanf("");
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    std::vector<std::string> names;
    names.reserve(static_cast<size_t>(n_outputs));
    for (int i = 0; i < n_outputs; ++i) {
      if (!output_names[i] || output_names[i][0] == '\0') {
        return std::nanf("");
      }
      names.emplace_back(output_names[i]);
    }
    return t->evaluate_named_with_outputs(tensor_map, names);
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_evaluate_named_with_outputs", e);
    return std::nanf("");
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_evaluate_named_with_outputs unknown exception" << std::endl;
    return std::nanf("");
  }
}

float mlx_ir_trainer_compute_mean_square_grads_named(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    const char* output_name) {
  try {
    if (mlx_init() != 0) {
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t || !inputs || n_inputs <= 0 || !output_name || output_name[0] == '\0') {
      return std::nanf("");
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    return t->compute_mean_square_grads_named(tensor_map, output_name);
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_compute_mean_square_grads_named", e);
    return std::nanf("");
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_compute_mean_square_grads_named unknown exception" << std::endl;
    return std::nanf("");
  }
}

int mlx_ir_trainer_evaluate_per_token(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    float* out_nlls,
    int max_nlls,
    int* actual_nlls) {
  if (!actual_nlls) {
    return -1;
  }
  *actual_nlls = 0;
  try {
    if (mlx_init() != 0) {
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    if (!t || !inputs || n_inputs <= 0) {
      return -1;
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    auto nlls = t->evaluate_per_token(tensor_map);
    *actual_nlls = static_cast<int>(nlls.size());
    if (!out_nlls || max_nlls < *actual_nlls) {
      return -1;
    }
    std::memcpy(out_nlls, nlls.data(), static_cast<size_t>(*actual_nlls) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_evaluate_per_token", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_evaluate_per_token unknown exception" << std::endl;
    return -1;
  }
}

float mlx_ir_trainer_evaluate_lora_named(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    int rank,
    int steps,
    float lr) {
  try {
    if (mlx_init() != 0) {
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t || !inputs || n_inputs <= 0 || rank <= 0 || steps < 0) {
      return std::nanf("");
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    return t->evaluate_lora_named(tensor_map, rank, steps, lr);
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_evaluate_lora_named", e);
    return std::nanf("");
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_evaluate_lora_named unknown exception" << std::endl;
    return std::nanf("");
  }
}

int mlx_ir_trainer_read_output(int64_t trainer, const char* output_name, float* out, int out_size) {
  if (!output_name || output_name[0] == '\0' || !out || out_size <= 0) {
    return -1;
  }
  try {
    if (mlx_init() != 0) {
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    t->flush();
    auto output = t->read_output(output_name);
    if (output.dtype() != mx::float32 || static_cast<int>(output.size()) != out_size) {
      return -1;
    }
    mx::eval(output);
    std::memcpy(out, output.data<float>(), static_cast<size_t>(out_size) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_read_output", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_read_output unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_read_cached_output(int64_t trainer, const char* output_name, float* out, int out_size) {
  if (!output_name || output_name[0] == '\0' || !out || out_size <= 0) {
    return -1;
  }
  try {
    if (mlx_init() != 0) {
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    auto output = t->read_output(output_name);
    if (output.dtype() != mx::float32 || static_cast<int>(output.size()) != out_size) {
      return -1;
    }
    mx::eval(output);
    std::memcpy(out, output.data<float>(), static_cast<size_t>(out_size) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_read_cached_output", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_read_cached_output unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_sample_categorical_output(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    const char* output_name,
    int rows,
    int vocab,
    float temperature,
    uint64_t seed,
    int* out,
    int out_size) {
  return mlx_ir_trainer_sample_categorical_output_with_options(
      trainer,
      inputs,
      n_inputs,
      output_name,
      rows,
      vocab,
      temperature,
      seed,
      1,
      out,
      out_size);
}

int mlx_ir_trainer_sample_categorical_output_with_options(
    int64_t trainer,
    const mlx_tensor_input* inputs,
    int n_inputs,
    const char* output_name,
    int rows,
    int vocab,
    float temperature,
    uint64_t seed,
    int allow_compile,
    int* out,
    int out_size) {
  if (!inputs || n_inputs <= 0 || !output_name || output_name[0] == '\0' ||
      rows <= 0 || vocab <= 0 || !(temperature > 0.0f) || !std::isfinite(temperature) ||
      !out || out_size != rows) {
    return -1;
  }
  try {
    if (mlx_init() != 0) {
      return -1;
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    auto tensor_map = to_tensor_map(inputs, n_inputs);
    auto sampled = t->sample_categorical_output(
        tensor_map,
        output_name,
        rows,
        vocab,
        temperature,
        seed,
        allow_compile != 0);
    if (static_cast<int>(sampled.size()) != out_size) {
      return -1;
    }
    std::memcpy(out, sampled.data(), static_cast<size_t>(out_size) * sizeof(int32_t));
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_sample_categorical_output", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_sample_categorical_output unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_compile_stats(
    int64_t trainer,
    uint64_t* training_step_hits,
    uint64_t* training_step_misses,
    uint64_t* named_eval_hits,
    uint64_t* named_eval_misses,
    uint64_t* categorical_sampler_hits,
    uint64_t* categorical_sampler_misses) {
  if (!training_step_hits || !training_step_misses ||
      !named_eval_hits || !named_eval_misses ||
      !categorical_sampler_hits || !categorical_sampler_misses) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    *training_step_hits = t->compiled_named_step_cache_hits;
    *training_step_misses = t->compiled_named_step_cache_misses;
    *named_eval_hits = t->compiled_named_eval_cache_hits;
    *named_eval_misses = t->compiled_named_eval_cache_misses;
    *categorical_sampler_hits = t->compiled_categorical_sampler_cache_hits;
    *categorical_sampler_misses = t->compiled_categorical_sampler_cache_misses;
    return 0;
  } catch (...) {
    return -1;
  }
}

int mlx_ir_trainer_optimizer_stats(
    int64_t trainer,
    uint64_t* attempted_steps,
    uint64_t* committed_steps,
    uint64_t* skipped_steps,
    uint64_t* consecutive_skipped_steps,
    int* last_step_skipped,
    uint64_t* last_loss_nonfinite,
    uint64_t* last_gradient_nonfinite,
    uint64_t* last_state_nonfinite) {
  if (!attempted_steps || !committed_steps || !skipped_steps ||
      !consecutive_skipped_steps || !last_step_skipped ||
      !last_loss_nonfinite || !last_gradient_nonfinite || !last_state_nonfinite) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    *attempted_steps = static_cast<uint64_t>(t->step_count);
    *committed_steps = static_cast<uint64_t>(t->optimizer_step_count);
    *skipped_steps = t->skipped_optimizer_steps;
    *consecutive_skipped_steps = t->consecutive_skipped_optimizer_steps;
    *last_step_skipped = t->last_optimizer_step_skipped ? 1 : 0;
    *last_loss_nonfinite = t->last_optimizer_loss_nonfinite;
    *last_gradient_nonfinite = t->last_optimizer_gradient_nonfinite;
    *last_state_nonfinite = t->last_optimizer_state_nonfinite;
    return 0;
  } catch (...) {
    return -1;
  }
}

int mlx_ir_trainer_backward_trace_stats(
    int64_t trainer,
    uint64_t* bad_edges,
    int* first_forward_bad_op,
    int* first_forward_bad_op_type,
    int* first_forward_bad_output,
    int* first_bad_op,
    int* first_bad_op_type,
    int* first_bad_input) {
  if (!bad_edges || !first_forward_bad_op || !first_forward_bad_op_type ||
      !first_forward_bad_output || !first_bad_op || !first_bad_op_type ||
      !first_bad_input) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    *bad_edges = t->last_backward_trace_bad_edges;
    *first_forward_bad_op = t->last_backward_trace_first_forward_bad_op;
    *first_forward_bad_op_type = t->last_backward_trace_first_forward_bad_op_type;
    *first_forward_bad_output = t->last_backward_trace_first_forward_bad_output;
    *first_bad_op = t->last_backward_trace_first_bad_op;
    *first_bad_op_type = t->last_backward_trace_first_bad_op_type;
    *first_bad_input = t->last_backward_trace_first_bad_input;
    return 0;
  } catch (...) {
    return -1;
  }
}

float mlx_ir_trainer_evaluate(int64_t trainer, const int* tokens, const int* targets, int B, int T) {
  if (!tokens || !targets || B <= 0 || T <= 0) {
    return std::nanf("");
  }
  try {
    if (mlx_init() != 0) {
      return std::nanf("");
    }
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return std::nanf("");
    }

    const size_t n_tok = static_cast<size_t>(B) * static_cast<size_t>(T);
    std::vector<int32_t> tok32(n_tok);
    std::vector<int32_t> tgt32(n_tok);
    for (size_t i = 0; i < n_tok; ++i) {
      tok32[i] = static_cast<int32_t>(tokens[i]);
      tgt32[i] = static_cast<int32_t>(targets[i]);
    }

    auto tok_arr = mx::array(
        tok32.begin(),
        {static_cast<mx::ShapeElem>(B), static_cast<mx::ShapeElem>(T)},
        mx::int32);
    auto tgt_arr = mx::array(tgt32.begin(), {static_cast<mx::ShapeElem>(n_tok)}, mx::int32);
    return t->evaluate(tok_arr, tgt_arr);
  } catch (...) {
    return std::nanf("");
  }
}

int mlx_ir_trainer_num_weights(int64_t trainer) {
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    return static_cast<int>(t->weights.size());
  } catch (...) {
    return -1;
  }
}

int mlx_ir_trainer_weight_size(int64_t trainer, int weight_idx) {
  try {
    auto t = get_ir_trainer(trainer);
    if (!t || weight_idx < 0 || static_cast<size_t>(weight_idx) >= t->weights.size()) {
      return -1;
    }
    return static_cast<int>(t->weights[static_cast<size_t>(weight_idx)].size());
  } catch (...) {
    return -1;
  }
}

int mlx_ir_trainer_read_weight(int64_t trainer, int weight_idx, float* out, int size) {
  if (!out || size < 0) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t || weight_idx < 0 || static_cast<size_t>(weight_idx) >= t->weights.size()) {
      return -1;
    }
    t->flush();
    auto w = mx::astype(t->weights[static_cast<size_t>(weight_idx)], mx::float32);
    const int n = static_cast<int>(w.size());
    if (size != n) {
      return -1;
    }
    auto flat = mx::reshape(w, {static_cast<mx::ShapeElem>(n)});
    mx::eval(flat);
    std::memcpy(out, flat.data<float>(), static_cast<size_t>(n) * sizeof(float));
    return 0;
  } catch (...) {
    return -1;
  }
}

int mlx_ir_trainer_read_grad(int64_t trainer, int weight_idx, float* out, int size) {
  if (!out || size < 0) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t) {
      return -1;
    }
    auto g = mx::contiguous(mx::astype(t->read_grad(weight_idx), mx::float32));
    if (g.size() != static_cast<size_t>(size)) {
      return -1;
    }
    mx::eval(g);
    std::memcpy(out, g.data<float>(), static_cast<size_t>(size) * sizeof(float));
    return 0;
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_read_grad", e);
    return -1;
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_read_grad unknown exception" << std::endl;
    return -1;
  }
}

int mlx_ir_trainer_set_weight(int64_t trainer, int weight_idx, const float* data, int size) {
  if (!data || size <= 0) {
    return -1;
  }
  try {
    auto t = get_ir_trainer(trainer);
    if (!t || weight_idx < 0 || static_cast<size_t>(weight_idx) >= t->weights.size()) {
      return -1;
    }
    t->flush();
    auto& existing = t->weights[static_cast<size_t>(weight_idx)];
    if (static_cast<int>(existing.size()) != size) {
      return -1;
    }
    auto shape = existing.shape();
    auto new_array = mx::array(data, shape, mx::float32);
    mx::eval(new_array);
    existing = new_array;
    return 0;
  } catch (...) {
    return -1;
  }
}

void mlx_ir_trainer_set_lr(int64_t trainer, float lr) {
  auto t = get_ir_trainer(trainer);
  if (!t) {
    return;
  }
  t->lr_scale = effective_lr_scale(*t, lr);
}

void mlx_ir_trainer_set_lr_scale(int64_t trainer, float lr_scale) {
  auto t = get_ir_trainer(trainer);
  if (!t) {
    return;
  }
  t->lr_scale = lr_scale;
}

void mlx_ir_trainer_set_qat(int64_t trainer, const char* mode) {
  auto t = get_ir_trainer(trainer);
  if (!t) {
    return;
  }
  try {
    t->qat_mode = parse_qat_mode(mode);
    t->cached_named_step_metadata_valid = false;
    t->cached_named_step_argnums.clear();
    t->cached_named_step_output_names.clear();
    t->cached_named_step_input_names.clear();
    t->cached_named_step_input_dtypes.clear();
    t->cached_named_step_input_shapes.clear();
    t->cached_named_step_signature.clear();
    t->compiled_named_step = nullptr;
    t->compiled_named_step_signature.clear();
    t->compiled_named_update_step = nullptr;
    t->compiled_named_update_step_signature.clear();
  } catch (const std::exception& e) {
    log_bridge_exception("mlx_ir_trainer_set_qat", e);
  } catch (...) {
    std::cerr << "[mlx_bridge] mlx_ir_trainer_set_qat unknown exception" << std::endl;
  }
}

void mlx_ir_trainer_destroy(int64_t trainer) {
  if (trainer <= 0) {
    return;
  }
  const size_t idx = static_cast<size_t>(trainer - 1);
  std::shared_ptr<mlx_ir::IRTrainer> owned;
  {
    std::lock_guard<std::recursive_mutex> lock(g_bridge_pool_mutex);
    if (idx >= g_ir_trainer_pool.size()) {
      return;
    }
    owned = std::move(g_ir_trainer_pool[idx]);
  }
  if (owned) {
    owned->flush();
  }
}

} // extern "C"
