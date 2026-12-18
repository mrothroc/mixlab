#ifndef MLX_IR_TRAINER_H
#define MLX_IR_TRAINER_H

#include "distributed_step.h"
#include "ir.h"

#include <mlx/mlx.h>
#include <mlx/random.h>
#include <mlx/distributed/distributed.h>

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <string>
#include <unordered_map>
#include <vector>

namespace mlx_ir {

enum class OptimizerKind : uint8_t {
  AdamW = 0,
  Muon = 1,
  SGD = 2,
  Lamb = 3,
  SGDCoupled = 4,
};

enum class QATMode : uint8_t {
  None = 0,
  Int8 = 1,
  Int6 = 2,
};

enum class ComputeDType : uint8_t {
  Float32 = 0,
  BFloat16 = 1,
};

enum class NewtonSchulzVariant : uint8_t {
  Fixed = 0,
  PolarExpress = 1,
};

enum class MuonNormalization : uint8_t {
  None = 0,
  RowL2 = 1,
  NorMuon = 2,
};

struct OptimizerGroupConfig {
  OptimizerKind kind = OptimizerKind::AdamW;
  float lr = 0.0f;
  float beta1 = 0.9f;
  float beta2 = 0.95f;
  float eps = 1e-8f;
  float weight_decay = 0.0f;
  float lamb_trust_ratio_cap = 0.0f;
  bool cautious_weight_decay = false;
  int cautious_weight_decay_activation_step = 0;
  int backend_steps = 5;
  NewtonSchulzVariant newton_schulz_variant = NewtonSchulzVariant::Fixed;
  bool nesterov = true;
  MuonNormalization muon_normalization = MuonNormalization::None;
};

struct WeightOptimizerSpec {
  uint32_t group_index = 0;
  bool decay = false;
  bool frozen = false;
  int muon_view = 0;
};

struct ModelBufferUpdate {
  size_t weight_index = 0;
  std::string output_name;
};

struct IRTrainer {
  IRTrainer();

  IRProgram program;

  std::vector<mlx::core::array> weights;
  std::vector<OptimizerGroupConfig> optimizer_groups;
  std::vector<WeightOptimizerSpec> weight_optimizers;
  std::vector<ModelBufferUpdate> model_buffer_updates;
  std::vector<mlx::core::array> adam_m;
  std::vector<mlx::core::array> adam_v;
  std::vector<uint8_t> has_adam_state;
  std::vector<mlx::core::array> muon_momentum;
  std::vector<uint8_t> has_muon_state;
  std::vector<mlx::core::array> muon_second_moment;
  std::vector<uint8_t> has_muon_second_moment_state;
  std::vector<mlx::core::array> sgd_momentum;
  std::vector<uint8_t> has_sgd_state;
  // step_count counts attempted training batches. optimizer_step_count counts
  // only atomically committed updates and drives optimizer bias correction.
  int step_count = 0;
  int optimizer_step_count = 0;
  uint64_t skipped_optimizer_steps = 0;
  uint64_t consecutive_skipped_optimizer_steps = 0;
  bool last_optimizer_step_skipped = false;
  uint64_t last_optimizer_loss_nonfinite = 0;
  uint64_t last_optimizer_gradient_nonfinite = 0;
  uint64_t last_optimizer_state_nonfinite = 0;
  uint64_t last_backward_trace_bad_edges = 0;
  int last_backward_trace_first_forward_bad_op = -1;
  int last_backward_trace_first_forward_bad_op_type = 0;
  int last_backward_trace_first_forward_bad_output = -1;
  int last_backward_trace_first_bad_op = -1;
  int last_backward_trace_first_bad_op_type = 0;
  int last_backward_trace_first_bad_input = -1;
  std::unordered_map<std::string, mlx::core::array> last_outputs;
  std::vector<mlx::core::array> last_grads;
  bool has_pending_step_ = false;
  mlx::core::array pending_loss_;
  std::unordered_map<std::string, mlx::core::array> pending_outputs_;
  int pending_step_index_ = 0;
  bool has_ready_step_ = false;
  mlx::core::array ready_loss_;
  std::unordered_map<std::string, mlx::core::array> ready_outputs_;
  int ready_step_index_ = 0;
  bool memory_safe_step_notice_logged_ = false;
  bool gated_delta_training_path_notice_logged_ = false;
  bool low_memory_update_notice_logged_ = false;
  bool cached_named_step_metadata_valid = false;
  // Additional scalar outputs retained with each training step. This keeps
  // telemetry readback off the forward path and avoids retaining logits.
  std::vector<std::string> training_step_extra_output_names;
  std::vector<int> cached_named_step_argnums;
  std::vector<std::string> cached_named_step_output_names;
  std::vector<std::string> cached_named_step_input_names;
  std::vector<TensorDesc::DType> cached_named_step_input_dtypes;
  std::vector<std::vector<int>> cached_named_step_input_shapes;
  std::string cached_named_step_signature;
  std::vector<mlx::core::array> cached_named_step_ordered_inputs;
  std::vector<mlx::core::array> cached_named_step_args;
  std::string cached_named_step_argument_layout_signature;
  uint64_t cached_named_step_argument_layout_rebuilds = 0;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> compiled_named_step;
  std::string compiled_named_step_signature;
  std::unordered_map<
      std::string,
      std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)>>
      compiled_named_step_cache;
  uint64_t compiled_named_step_cache_hits = 0;
  uint64_t compiled_named_step_cache_misses = 0;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> compiled_named_eval;
  std::string compiled_named_eval_signature;
  std::unordered_map<
      std::string,
      std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)>>
      compiled_named_eval_cache;
  uint64_t compiled_named_eval_cache_hits = 0;
  uint64_t compiled_named_eval_cache_misses = 0;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> compiled_categorical_sampler;
  std::string compiled_categorical_sampler_signature;
  std::unordered_map<
      std::string,
      std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)>>
      compiled_categorical_sampler_cache;
  uint64_t compiled_categorical_sampler_cache_hits = 0;
  uint64_t compiled_categorical_sampler_cache_misses = 0;
  bool compiled_categorical_sampler_disabled = false;
  bool compiled_categorical_sampler_fallback_logged = false;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> compiled_named_update_step;
  std::string compiled_named_update_step_signature;
  std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)> compiled_mamba3_optimizer_update;
  std::string compiled_mamba3_optimizer_update_signature;
  std::vector<std::function<std::vector<mlx::core::array>(const std::vector<mlx::core::array>&)>> compiled_mamba3_grad_chunks;
  std::string compiled_mamba3_grad_chunks_signature;
  bool compiled_mamba3_grad_chunks_disabled = false;
  bool compiled_mamba3_grad_chunks_fallback_logged = false;
  int adaptive_mamba3_grad_chunk_elements = 0;
  bool adaptive_mamba3_grad_chunk_fallback_logged = false;
  bool fused_mamba3_compiled_optimizer_update_disabled = false;
  bool fused_mamba3_compiled_optimizer_update_notice_logged = false;
  bool fused_mamba3_compiled_optimizer_update_fallback_logged = false;
  bool fused_mamba3_compiled_update_step_disabled = false;
  bool fused_mamba3_compiled_update_step_notice_logged = false;
  bool fused_mamba3_compiled_update_step_fallback_logged = false;
  bool fused_mamba3_compiled_step_disabled = false;
  bool fused_mamba3_compiled_step_notice_logged = false;
  bool fused_mamba3_compiled_step_fallback_logged = false;
  bool mamba3_single_backward_disabled = false;
  bool mamba3_single_backward_fallback_logged = false;

  bool distributed_context_active = false;
  bool local_accumulation_active = false;
  bool uses_staged_updates() const {
    return distributed_context_active || local_accumulation_active;
  }
  int distributed_rank = 0;
  int distributed_world_size = 1;
  std::optional<mlx::core::distributed::Group> distributed_group;
  size_t distributed_gradient_bucket_bytes = kDefaultGradientBucketBytes;
  GradientBucketPlan distributed_gradient_bucket_plan;
  int distributed_accumulation_steps = 1;
  int distributed_accumulation_position = 0;
  uint64_t distributed_microstep_count = 0;
  uint64_t last_distributed_total_us = 0;
  uint64_t last_distributed_compute_us = 0;
  uint64_t last_distributed_wait_us = 0;
  uint64_t last_distributed_collective_us = 0;
  uint64_t last_distributed_gradient_all_reduce_us = 0;
  uint64_t distributed_cycle_total_us = 0;
  uint64_t distributed_cycle_wait_us = 0;
  uint64_t distributed_cycle_collective_us = 0;
  uint64_t distributed_cycle_gradient_all_reduce_us = 0;
  double distributed_accumulated_denominator = 0.0;
  mlx::core::array distributed_accumulated_bad{false};
  bool distributed_test_pre_update_bad = false;
  std::vector<mlx::core::array> distributed_accumulated_gradients;
  float next_loss_normalizer = 1.0f;
  std::vector<std::string> last_step_stage_trace;

  float max_grad_norm = 0.0f;
  float lr_scale = 1.0f;
  float default_base_lr = 0.0f;
  QATMode qat_mode = QATMode::None;
  ComputeDType compute_dtype = ComputeDType::Float32;

  float step_named(const TensorMap& inputs);
  void submit_step(const TensorMap& inputs);
  float collect_loss();
  void flush();
  float evaluate(const mlx::core::array& tokens, const mlx::core::array& targets);
  float evaluate_named(const TensorMap& inputs);
  float evaluate_named_with_outputs(
      const TensorMap& inputs,
      const std::vector<std::string>& extra_output_names);
  std::vector<float> evaluate_per_token(const TensorMap& inputs);
  std::vector<int32_t> sample_categorical_output(
      const TensorMap& inputs,
      const std::string& output_name,
      int rows,
      int vocab,
      float temperature,
      uint64_t seed,
      bool allow_compile = true);
  float evaluate_lora_named(const TensorMap& inputs, int rank, int steps, float lr);
  float compute_mean_square_grads_named(const TensorMap& inputs, const std::string& output_name);
  mlx::core::array read_output(const std::string& output_name) const;
  mlx::core::array read_grad(int weight_idx) const;
  void set_training_step_extra_output_names(const std::vector<std::string>& output_names);
  void set_program(const IRProgram& new_program);
  void set_distributed_group(
      const mlx::core::distributed::Group& group,
      int rank,
      int world_size);
  void set_next_loss_normalizer(float loss_normalizer);
  void apply_optimizer_updates(const std::vector<mlx::core::array>& grads);
  void apply_weight_optimizer_update(size_t weight_index, const mlx::core::array& grad);
  void collect_weight_state_for_eval(size_t weight_index, std::vector<mlx::core::array>& eval_arrays) const;
};

std::unique_ptr<IRTrainer> create_ir_trainer(
    const IRProgram& program,
    const std::vector<mlx::core::array>& initial_weights,
    const std::vector<WeightOptimizerSpec>& weight_optimizers,
    const std::vector<OptimizerGroupConfig>& optimizer_groups,
    float max_grad_norm,
    float default_base_lr,
    int compute_dtype);

} // namespace mlx_ir

#endif
