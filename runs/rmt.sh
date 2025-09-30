#!/bin/bash 

set -x

# =============================================================================
# Debug config vars - adjust to avoid OOM
# =============================================================================
TRAIN_BATCH_SIZE=128                    # training batch size; reduce to avoid OOM
PPO_MINI_BATCH_SIZE=128                 # PPO mini batch size; <= TRAIN_BATCH_SIZE
PPO_MICRO_BATCH_SIZE_PER_GPU=1          # micro batch size per GPU; reduce to avoid OOM
MAX_SEQ_LENGTH=1024                     # max sequence length (SFT stage)
MAX_PROMPT_LEN=1024                     # max prompt length (RL stage)
MAX_RESPONSE_LEN=2048                   # max response length (RL stage)
INIT_BUDGET=800                         # initial token budget (RL stage)
MAX_TOKEN_LEN_PER_GPU=16384             # max tokens per GPU; reduce to avoid OOM
GPU_MEMORY_UTIL=0.7                     # GPU memory utilization
ROLLOUT_N=8                             # number of rollouts; reduce to avoid OOM
EXPERIMENT_NAME="run_rmt"

unset ROCR_VISIBLE_DEVICES

# =============================================================================
NNODES=2
N_GPUS_PER_NODE=8

# Train/val data paths
train_path="data/omni-math/train.parquet"
test_path="data/omni-math/test.parquet"
train_files="['$train_path']"
test_files="['$test_path']"

# Model paths
MODEL_PATH="Qwen/Qwen3-14B"
NON_THINK_MODEL_PATH="scripts/r1_distill_nonthink_template_only"

# Reward function path
REWARD_FUNCTION_PATH="verl/utils/reward_score/ntp_reward.py"

# Default checkpoint path for saving models
DEFAULT_CHECKPOINT_PATH="default_local_dir"

# =============================================================================


python3 -m verl.trainer.main_rmt \
    data.train_files="$train_files" \
    data.val_files="$test_files" \
    data.train_batch_size=$TRAIN_BATCH_SIZE \
    data.use_dynamic_sampling=True \
    data.max_prompt_length=$MAX_PROMPT_LEN \
    data.max_length=$MAX_SEQ_LENGTH \
    data.max_response_length=$MAX_RESPONSE_LEN \
    data.filter_overlong_prompts=True \
    data.truncation='error' \
    data.return_raw_input_ids=False \
    data.return_raw_chat=False \
    data.validate_on_difficulty=True \
    data.need_token_budget=True \
    data.init_budget=$INIT_BUDGET \
    data.decay_factor=0.2 \
    data.length_reward_max=1.0 \
    data.length_reward_weight=0.08 \
    actor_rollout_ref.model.path="$MODEL_PATH" \
    actor_rollout_ref.model.non_think_path="$NON_THINK_MODEL_PATH" \
    actor_rollout_ref.model.trust_remote_code=True \
    actor_rollout_ref.actor.optim.lr=1e-6 \
    actor_rollout_ref.actor.ntp_loss_reduce_factor=0.1 \
    actor_rollout_ref.actor.use_kl_loss=False \
    actor_rollout_ref.actor.kl_loss_coef=0.000 \
    actor_rollout_ref.actor.optim.lr_warmup_steps_ratio=0.02 \
    actor_rollout_ref.actor.ppo_mini_batch_size=$PPO_MINI_BATCH_SIZE \
    actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.actor.fsdp_config.param_offload=True \
    actor_rollout_ref.actor.fsdp_config.optimizer_offload=True \
    actor_rollout_ref.actor.kl_loss_type=low_var_kl \
    actor_rollout_ref.actor.entropy_coeff=0.001 \
    actor_rollout_ref.actor.ppo_max_token_len_per_gpu=$MAX_TOKEN_LEN_PER_GPU \
    actor_rollout_ref.actor.use_dynamic_bsz=True \
    actor_rollout_ref.model.use_remove_padding=True \
    actor_rollout_ref.model.enable_gradient_checkpointing=True \
    actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.rollout.tensor_model_parallel_size=2 \
    actor_rollout_ref.rollout.name=vllm \
    actor_rollout_ref.rollout.temperature=0.8 \
    actor_rollout_ref.rollout.gpu_memory_utilization=$GPU_MEMORY_UTIL \
    actor_rollout_ref.rollout.n=$ROLLOUT_N \
    actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU \
    actor_rollout_ref.ref.fsdp_config.param_offload=True \
    algorithm.adv_estimator=grpo \
    reward_model.enable=False \
    reward_model.micro_batch_size_per_gpu=$PPO_MICRO_BATCH_SIZE_PER_GPU \
    reward_model.reward_manager='batch' \
    custom_reward_function.path=$REWARD_FUNCTION_PATH \
    custom_reward_function.name=compute_score_batched \
    algorithm.kl_ctrl.kl_coef=0.00 \
    trainer.logger=['console'] \
    trainer.project_name='run_rmt' \
    trainer.val_before_train=False \
    trainer.experiment_name=$EXPERIMENT_NAME \
    trainer.n_gpus_per_node=$N_GPUS_PER_NODE \
    trainer.nnodes=$NNODES \
    trainer.save_freq=128 \
    trainer.test_freq=8 \
    trainer.balance_batch=False \
    trainer.log_val_generations=10 \
    trainer.default_local_dir=$DEFAULT_CHECKPOINT_PATH \
    trainer.total_epochs=20 $@