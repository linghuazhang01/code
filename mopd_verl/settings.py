"""Typed configuration for the multi-domain MOPD verl launcher."""

from __future__ import annotations

import math
import os
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Any

from mopd_verl.config_profiles import load_raw_config
from mopd_verl.token_category_loss import validate_token_category_loss
from mopd_verl.domain_gradient.control_selection_scoring import (
    FIXED_ONLINE_WEIGHT_MODE,
    LOSS_RATIO_ONLINE_WEIGHT_MODE,
    ONLINE_CONTROL_BUDGET_MODES,
    TOP_KL_STUDENT_ENTROPY_SELECTION_MODE,
    TOP_K_BUDGET_MODE,
    TOP_LOSS_SELECTION_MODE,
    validate_online_control_mode_contracts,
)
from mopd_verl.domain_gradient.control_selection_budget import (
    CONFIGURED_CANDIDATE_SCOPE,
    FULL_VOCABULARY_CANDIDATE_SCOPE,
    normalize_candidate_scope,
    normalize_top_p_by_domain,
    validate_candidate_scope_contract,
)
from mopd_verl.domain_budgeting_config import (
    DomainBudgetingConfig,
    parse_domain_budgeting_config,
    validate_domain_budgeting_config,
)
from mopd_verl.huggingface_checkpoint import HuggingFaceCheckpointConfig
from mopd_verl.teacher_performance_config import (
    TeacherPerformanceConfig,
    parse_teacher_performance,
)
from mopd_verl.region_dpo_config import (
    RegionDPOConfig,
    parse_region_dpo_config,
    validate_region_dpo_config,
    with_control_token_fallback,
)
from mopd_verl.topk_distill import (
    distill_loss_builder,
    uses_tip_full_vocab_loss,
    uses_topk_distill_loss,
)
from mopd_verl.token_baselines import (
    TOKEN_BASELINE_FIRE_OPD,
    TOKEN_BASELINE_TIP_TOPK32,
    configured_token_loss_name,
    token_baseline_method,
    validate_loss_variance_signal,
    validate_token_baseline_config,
)

DEFAULT_PAPER_EVAL_DATASETS = [
    "aime24",
    "aime25",
    "hmmt25_feb",
    "hmmt25_nov",
    "humaneval_plus",
    "mbpp_plus",
    "lcb",
]


@dataclass(frozen=True)
class DataConfig:
    train_files: list[str]
    val_files: list[str]
    domain_train_files: dict[str, list[str]] = field(default_factory=dict)
    domain_sampling_weights: dict[str, float] = field(default_factory=dict)
    domain_sampling_replacement: bool = True
    load_parquet_direct: bool = False
    train_batch_size: int = 1024
    val_batch_size: int | None = None
    max_prompt_length: int = 2048
    max_response_length: int = 16384
    filter_overlong_prompts: bool = True
    truncation: str = "error"
    shuffle: bool = True
    validation_shuffle: bool = False
    seed: int = 42
    return_raw_chat: bool = True
    enable_thinking: bool = False
    need_tools_kwargs: bool = False
    dataloader_num_workers: int | None = None


@dataclass(frozen=True)
class ModelConfig:
    student_path: str
    student_base_path: str | None
    math_teacher_path: str
    code_teacher_path: str
    if_teacher_path: str | None
    domain_teacher_paths: dict[str, str]
    reasoning_teacher_path: str | None
    primary_teacher_path: str
    secondary_teacher_path: str | None
    teacher_model_device: str = "cpu"
    attn_implementation: str = "flash_attention_2"
    use_remove_padding: bool = True
    gopd_reference_path: str | None = None


@dataclass(frozen=True)
class ActorConfig:
    learning_rate: str = "1e-5"
    lr_scheduler_type: str = "constant"
    lr_warmup_steps_ratio: float = 0.0
    only_reverse_kl_advantages: bool = True
    lambda_vals: float = 1.25
    multi_teacher_distill: bool = True
    distill_loss_builder: str = "auto"
    distill_mode: str = "chosen_token_reverse_kl"
    eopd_entropy_threshold: float = 0.8
    eopd_forward_kl_weight: float = 1.0
    eopd_topk_k: int = 16
    token_baseline_method: str = "none"
    token_baseline_retention_ratio: float = 0.5
    token_baseline_selection_mode: str = "topk"  # topk (highest scores) | sample | bottomk (complement of topk at 1 - ratio)
    token_baseline_normalize_weights: bool = True  # entropy baseline only: false = weight 1 on selected positions, 0 elsewhere (no per-response mean-one rescale)
    fire_opd_teacher_confidence_alpha: float = 1.0
    fire_opd_student_confusion_beta: float = 1.0
    fire_opd_trajectory_drop_ratio: float = 0.2
    fire_opd_filter_trajectories: bool = False
    tip_native_retention_ratio: float = 0.5
    tip_native_entropy_clip_quantile: float = 0.98
    tip_native_chunk_size: int = 512
    tip_native_temperature: float = 1.0
    topk_distill_enabled: bool = False
    topk_distill_kl_direction: str = "reverse"
    topk_distill_loss_by_domain: dict[str, dict[str, str]] = field(default_factory=dict)
    topk_distill_k: int = 8
    topk_distill_support_source: str = "teacher"
    topk_distill_tail_bucket: bool = True
    topk_distill_temperature: float = 1.0
    topk_distill_loss_weight: float = 1.0
    topk_distill_logprob_chunk_size: int = 16
    topk_distill_logprob_mode: str = "sparse"
    teacher_prefix_enabled: bool = False
    teacher_prefix_loss_region: str = "suffix_only"
    teacher_prefix_forward_kl_weight: float = 1.0
    ppo_mini_batch_size: int = 1024
    ppo_micro_batch_size_per_gpu: int = 1
    ppo_epochs: int = 1
    use_dynamic_bsz: bool = False
    use_kl_loss: bool = True
    kl_loss_coef: int = 0
    kl_loss_type: str = "low_var_kl"
    entropy_coeff: int = 0
    ppo_max_token_len_per_gpu: int = 32768
    gradient_checkpointing: bool = True
    param_offload: bool = False
    optimizer_offload: bool = False
    fsdp_size: int | None = None
    loss_agg_mode: str = "token-mean"


@dataclass(frozen=True)
class RolloutConfig:
    calculate_log_probs: bool = True
    log_prob_micro_batch_size_per_gpu: int = 4
    tensor_model_parallel_size: int = 4
    name: str = "vllm"
    mode: str = "sync"
    gpu_memory_utilization: float = 0.6
    enforce_eager: bool = False
    enable_chunked_prefill: bool = False
    n: int = 1
    max_num_batched_tokens: int = 32768
    max_model_len: int | None = None
    max_num_seqs: int = 64
    num_gpu_blocks_override: int | None = None
    do_sample: bool = True
    temperature: float = 1.0
    top_p: float = 1.0
    teacher_prefix_sampling_enabled: bool = False
    teacher_prefix_length: int = 1024
    teacher_prefix_dataset_key: str = "prefix"
    val_n: int = 1
    val_do_sample: bool = False
    val_temperature: float = 1.0
    val_top_p: float = 1.0
    seed: int = 42
    multi_turn_enable: bool = False
    multi_turn_tool_config_path: str | None = None
    multi_turn_max_assistant_turns: int | None = None
    multi_turn_max_user_turns: int | None = None
    multi_turn_max_parallel_calls: int = 1
    multi_turn_max_tool_response_length: int = 256
    multi_turn_tool_response_truncate_side: str = "middle"
    multi_turn_format: str = "hermes"
    multi_turn_tokenization_sanity_check_mode: str = "strict"


@dataclass(frozen=True)
class RolloutCorrectionConfig:
    rollout_is: str | None = "token"
    rollout_is_threshold: float = 5.0
    rollout_rs: str | None = "null"
    bypass_mode: bool = False


@dataclass(frozen=True)
class WorkerPoolPlacementConfig:
    process_on_nodes: list[int] | None = None
    n_gpus_per_node: int | None = None
    nnodes: int | None = None
    gpu_ids: list[int] | None = None


@dataclass(frozen=True)
class WorkerPlacementConfig:
    separate_ref_policy: bool = False
    share_ref_policy_gpus: bool = False
    actor_rollout: WorkerPoolPlacementConfig = field(
        default_factory=WorkerPoolPlacementConfig
    )
    ref_policy: WorkerPoolPlacementConfig = field(
        default_factory=WorkerPoolPlacementConfig
    )


@dataclass(frozen=True)
class AuditConfig:
    enabled: bool = False
    output_dir: str = "mopd_audit"
    domains: list[str] = field(default_factory=lambda: ["math", "code"])
    tensorboard_prefix: str = "mopd"
    tensorboard_layout: str = "domain_category"
    tensorboard_prune_mode: str = "none"
    loss_variance_signal: str = "opd_loss_token"
    max_samples_per_domain: int | None = None
    high_variance_cv_threshold: float = 1.0
    log_sample_level: bool = True
    log_sample_level_freq_steps: int = 1
    response_level_enabled: bool = False
    response_level_freq_steps: int = 1
    response_level_compression: str = "gzip"
    candidate_occurrence_log_enabled: bool = False
    candidate_occurrence_log_freq_steps: int = 1
    candidate_occurrence_reference_fraction: float = 0.01
    candidate_occurrence_log_compression: str = "gzip"
    log_validation_metrics: bool = True
    log_validation_metrics_freq_steps: int = 1
    tier2_window_size: int = 20
    calibration_bins: int = 10
    full_gradient_enabled: bool = False
    full_gradient_freq_steps: int = 1
    full_grad_training_parity_freq_steps: int = 1
    full_grad_training_parity_rel_l2_threshold: float = 1e-5
    full_gradient_train_max_samples_per_domain: int | None = None
    full_gradient_micro_batch_size_per_gpu: int = 1
    full_gradient_storage_dtype: str = "float32"
    execution_timing: str = "pre_update"
    full_gradient_direct_recompute_enabled: bool = True
    sequence_masked_target_enabled: bool = False
    sequence_masked_target_use_as_primary: bool = False
    sequence_replay_skip_non_target_domains: bool = False
    sequence_masked_target_closure_rel_l2_threshold: float = 0.02
    sample_gradient_enabled: bool = False
    sample_gradient_freq_steps: int = 1
    sample_gradient_norm_enabled: bool = True
    sample_gradient_cos_enabled: bool = False
    sample_gradient_cos_freq_steps: int = 1
    sample_gradient_backward_recompute_enabled: bool = True
    sample_gradient_backward_sync_enabled: bool = True
    sample_gradient_log_sample_level: bool = True
    sample_gradient_log_sample_level_freq_steps: int = 1
    full_gradient_offload_domain_gradients: bool = True
    token_gap_enabled: bool = True
    token_gap_freq_steps: int = 1
    token_gap_vocab_vector_enabled: bool = False
    token_gap_vocab_vector_freq_steps: int = 1
    token_gap_vocab_size: int | None = None
    vocab_per_occurrence_mean_vector_enabled: bool = True
    logp_vocab_per_occurrence_mean_vector_enabled: bool | None = None
    logp_abs_vocab_per_occurrence_mean_vector_enabled: bool | None = None
    entropy_vocab_per_occurrence_mean_vector_enabled: bool | None = None
    entropy_enabled: bool = True
    entropy_freq_steps: int = 1
    entropy_vocab_vector_enabled: bool = False
    entropy_vocab_vector_freq_steps: int = 1
    topk_teacher_student_cross_entropy_vocab_enabled: bool = False
    topk_teacher_student_cross_entropy_vocab_freq_steps: int = 1
    topk_teacher_student_cross_entropy_k: int = 32
    topk_teacher_student_cross_entropy_include_tail: bool = False
    topk_teacher_student_cross_entropy_temperature: float = 1.0
    logp_vector_enabled: bool = False
    logp_vector_freq_steps: int = 1
    logp_abs_vector_enabled: bool = False
    logp_abs_vector_freq_steps: int = 1
    token_gradient_enabled: bool = False
    token_gradient_freq_steps: int = 10
    token_gradient_tail_enabled: bool = True
    token_gradient_tail_fraction: float = 0.10
    token_gradient_tail_min_tokens: int = 1
    token_gradient_gap_selection_enabled: bool = True
    token_gradient_gap_abs_selection_enabled: bool = True
    token_gradient_loss_abs_selection_enabled: bool = True
    token_gradient_top_k: int | None = 100
    token_gradient_top_p_enabled: bool = False
    token_gradient_top_p: float = 0.10
    token_gradient_log_tokens_jsonl_enabled: bool = True
    token_gradient_strict_grad_restore: bool = False
    token_gradient_backward_recompute_enabled: bool = True
    token_gradient_backward_sync_enabled: bool = True
    dynamic_domain_loss_weighting_enabled: bool = False
    dynamic_domain_loss_weighting_freq_steps: int = 10
    dynamic_domain_loss_weighting_signal_source: str = "gradient_norm"
    dynamic_domain_loss_weighting_ema_beta: float = 0.90
    dynamic_domain_loss_weighting_weight_ema_beta: float = 0.90
    dynamic_domain_loss_weighting_alpha: float = 0.50
    dynamic_domain_loss_weighting_min: float = 1.0 / 3.0
    dynamic_domain_loss_weighting_max: float = 3.0
    control_token_loss_weighting_enabled: bool = False
    control_token_loss_weight: float = 1.0
    # Weight of every valid position whose ID is NOT in domain_control_token_ids (fixed weighting only).
    # 1.0 = standard; 0.0 with control_token_loss_weight 1.0 trains only the listed tokens.
    control_token_other_weight: float = 1.0
    # Answer-state, sign-aware gating of fixed control weighting (mopd_verl/domain_gradient/answer_state.py, 2026-12-02):
    # every candidate answer is verified, each pool position gets the direction its state wants (+1 / -1), and ×W is kept
    # only where the teacher's push on the sampled token (A = teacher - student logp) agrees. "post": positions after the
    # first candidate; "all": also positions before it (by the outcome of the first candidate). Brake IDs = reflection
    # role; the stop token = stop role; every other pool ID = concluding role.
    answer_state_scope: str = "off"
    # "roles": the reflection / concluding / stop table above; "next_outcome": every pool token is reasoning and is judged
    # by the answer it leads to (next right -> more, next wrong or none -> less, after a right answer -> less).
    answer_state_rule: str = "roles"
    domain_answer_state_brake_token_ids: dict[str, list[int]] = field(default_factory=dict)
    answer_state_code_candidates: str = "complete"
    answer_state_stop_token_id: int = 151645
    answer_state_reward_workers: int = 32
    answer_state_batch_timeout_seconds: float = 300.0
    # Brake window (M2), adaptive control weight (M3) and brake monitor (M4), mopd_verl/domain_gradient/brake_window.py
    # (2026-12-15, analysis/brake-neighborhood-20261215). All need fixed per-domain control weighting except the monitor.
    # M2: positions +1..+brake_window_length after an anchor (brake) token that are not pool positions get
    # brake_window_weight (None = control_token_loss_weight); with brake_window_prose_only anchors inside ``` fences
    # (brake_window_fence_token_ids) open no window.
    brake_window_enabled: bool = False
    domain_brake_window_anchor_token_ids: dict[str, list[int]] = field(default_factory=dict)
    brake_window_length: int = 3
    brake_window_weight: float | None = None
    brake_window_prose_only: bool = False
    brake_window_fence_token_ids: list[int] = field(default_factory=lambda: [41233, 54275, 73594])
    # M3: per domain and step, pool (and window) weight = clip(mean(-A | group) / mean(-A | other), min, max),
    # A = teacher - student log-prob of the sampled token (a per-position reverse-KL ratio).
    adaptive_control_weight_enabled: bool = False
    adaptive_control_weight_min: float = 1.0
    adaptive_control_weight_max: float = 4.0
    # M4: brake rate, A and entropies around the brake (anchor) tokens per step -> metrics + <audit>/brake_monitor.jsonl.
    brake_monitor_enabled: bool = False
    # Paper method and its same-count ablations (mopd_verl/domain_gradient/gated_window.py, 2026-12-23): window
    # starting at every brake token and extending gated_window_radius positions forward, positions with student entropy >= tau x step mean get
    # gated_window_weight, all weights mean one per domain over the whole step.
    # gated_window_selection: gate | global_topk | push_topk | window_random (the last three use the rule's own K).
    gated_window_enabled: bool = False
    gated_window_selection: str = "gate"
    # Default: 0 <= t-b <= radius. Explicit before and both controls also include the anchor.
    gated_window_side: str = "after"
    domain_gated_window_anchor_token_ids: dict[str, list[int]] = field(default_factory=dict)
    domain_gated_window_push_token_ids: dict[str, list[int]] = field(default_factory=dict)
    domain_gated_window_tau: dict[str, float] = field(default_factory=dict)
    gated_window_radius: int = 8
    gated_window_weight: float = 2.0
    gated_window_random_seed: int = 42
    control_token_ids: list[int] = field(default_factory=list)
    domain_control_token_ids: dict[str, list[int]] = field(default_factory=dict)
    control_token_candidate_ids: list[int] = field(default_factory=list)
    domain_control_token_candidate_ids: dict[str, list[int]] = field(
        default_factory=dict
    )
    domain_control_token_candidate_groups: dict[str, dict[str, list[int]]] = field(
        default_factory=dict
    )
    control_token_online_candidate_scope: str = CONFIGURED_CANDIDATE_SCOPE
    control_token_online_candidate_vocab_size: int | None = None
    control_token_normalize_per_domain: bool = False
    control_token_online_selection_enabled: bool = False
    control_token_online_selection_unit: str = "token_id"
    control_token_online_selection_timing: str = "next_step"
    control_token_tail_top_p: float = 0.0
    control_token_tail_top_p_by_domain: dict[str, float] = field(default_factory=dict)
    control_token_tail_weight: float = 1.0
    control_token_tail_selection_mode: str = "bottom_loss"
    token_taxonomy_version: str = "legacy"
    token_taxonomy_artifact_sha256: str = ""
    structure_token_loss_weighting_enabled: bool = False
    structure_token_loss_weight: float = 1.0
    structure_token_position_profile: str = "none"
    versioned_cs_selection_mode_by_domain: dict[str, str] = field(
        default_factory=dict
    )
    code_cs_position_gate_enabled: bool | None = None
    domain_structure_token_ids: dict[str, list[int]] = field(default_factory=dict)
    control_token_online_audit_interval_steps: int = 3
    control_token_online_window_steps: int = 3
    control_token_online_min_mean_occurrences_per_step: float = 20.0
    control_token_online_strict_occurrence_gate: bool = False
    control_token_online_top_k: int = 30
    control_token_online_top_k_per_group: int | None = None
    control_token_online_budget_mode: str = TOP_K_BUDGET_MODE
    control_token_online_top_p: float = 1.0
    control_token_online_top_p_by_domain: dict[str, float] = field(default_factory=dict)
    control_token_online_selection_mode: str = TOP_LOSS_SELECTION_MODE
    control_token_online_weight_mode: str = FIXED_ONLINE_WEIGHT_MODE
    control_token_online_selection_mode_by_domain: dict[str, str] = field(
        default_factory=dict
    )
    control_token_online_weight_mode_by_domain: dict[str, str] = field(
        default_factory=dict
    )
    control_token_loss_ratio_alpha: float = 1.0
    control_token_adaptive_neighborhood_enabled: bool = False
    control_token_adaptive_neighborhood_max_distance: int = 8
    control_token_adaptive_neighborhood_epsilon: float = 1e-8
    control_token_adaptive_neighborhood_relative_loss_clip_max: float = 1.5
    control_token_adaptive_neighborhood_relative_loss_threshold: float = 0.30
    control_token_adaptive_neighborhood_strict_threshold: bool = False
    control_token_adaptive_neighborhood_min_far_tokens: int = 1
    control_token_phase_gate_enabled: bool = False
    control_token_span_weighting_enabled: bool = False
    control_token_phase_gate_window_steps: int = 5
    control_token_phase_gate_ema_beta: float = 0.90
    control_token_phase_gate_temperature: float = 0.10
    control_token_phase_gate_initial: float = 0.80
    control_token_span_length: int = 16
    control_token_span_decay_tau: float = 8.0
    control_token_speed_weighting_enabled: bool = False
    control_token_speed_window_steps: int = 5
    control_token_speed_ema_beta: float = 0.80
    control_token_speed_update_interval_steps: int = 2
    control_token_speed_initial_weight: float = 3.0
    control_token_speed_min_occurrences: int = 128
    control_token_speed_weight_knots: list[list[float]] = field(
        default_factory=lambda: [
            [-0.0025, 0.0],
            [0.0, 0.2],
            [0.005, 2.0],
            [0.010, 3.0],
            [0.015, 4.0],
        ]
    )
    all_domain_shared_token_loss_weighting_enabled: bool = False
    all_domain_shared_token_loss_weight: float = 1.0
    all_domain_shared_token_selection_mode: str = "per_step_mean_abs_loss"
    all_domain_shared_token_top_k: int | None = 100
    gradient_fingerprint_enabled: bool = False
    gradient_fingerprint_freq_steps: int = 1


@dataclass(frozen=True)
class PaperEvalConfig:
    enabled: bool = False
    script_path: str | None = None
    model_path: str | None = None
    output_dir: str = "paper_eval"
    datasets: list[str] = field(
        default_factory=lambda: list(DEFAULT_PAPER_EVAL_DATASETS)
    )
    run_on_initial_validation: bool = True
    evaluate_current_checkpoint: bool = True
    fail_on_error: bool = False
    timeout_seconds: int = 0


@dataclass(frozen=True)
class TrainerConfig:
    project_name: str = "on-policy-distillation"
    experiment_name: str = "Qwen3-4B-Non-Thinking-Multi-Teacher-Distill-ExOPD"
    seed: int = 42
    logger: str = '["console","wandb"]'
    n_gpus_per_node: int = 8
    nnodes: int = 1
    save_freq: int = 50
    default_local_dir: str = (
        "checkpoints/Qwen3-4B-Non-Thinking-Multi-Teacher-Distill-ExOPD"
    )
    test_freq: int = 10
    total_epochs: int = 3
    total_training_steps: int | None = None
    max_actor_ckpt_to_keep: int | None = None
    max_critic_ckpt_to_keep: int | None = None
    critic_warmup: int = 0
    val_before_train: bool = True
    log_val_generations: int = 10
    # Rule-based rewards only feed advantages/metrics read at the adv stage, so
    # scoring them in a Ray task overlaps CPU scoring with the GPU log-prob work.
    launch_reward_fn_async: bool = True


@dataclass(frozen=True)
class RayInitConfig:
    include_dashboard: bool | None = None
    num_cpus: int | None = None


@dataclass(frozen=True)
class RayKwargsConfig:
    ray_init: RayInitConfig = field(default_factory=RayInitConfig)


@dataclass(frozen=True)
class RuntimeConfig:
    # Kept for YAML compatibility; the launcher uses PYTHON or sys.executable.
    python_bin: str = "python3"
    verl_module: str = "verl.trainer.main_ppo"
    wandb_mode: str = "online"
    wandb_entity: str | None = None
    wandb_run_id: str | None = None
    wandb_resume: str | None = None
    env_file: str | None = None
    used_model: str = "no_api"
    slurm_allocation_gpus: int | None = None
    cuda_visible_devices: str | None = None

    def __post_init__(self) -> None:
        if self.wandb_run_id is not None:
            if not self.wandb_run_id.strip():
                raise ValueError("runtime.wandb_run_id must be non-empty.")
            if len(self.wandb_run_id) > 64:
                raise ValueError("runtime.wandb_run_id must not exceed 64 characters.")
        if self.wandb_resume not in {None, "allow", "must", "never", "auto"}:
            raise ValueError(
                "runtime.wandb_resume must be one of: allow, must, never, "
                "auto, or null."
            )
        if self.wandb_resume == "must" and self.wandb_run_id is None:
            raise ValueError(
                "runtime.wandb_run_id is required when " "runtime.wandb_resume=must."
            )
        if self.slurm_allocation_gpus is not None and self.slurm_allocation_gpus <= 0:
            raise ValueError("runtime.slurm_allocation_gpus must be positive.")
        if self.cuda_visible_devices is not None:
            gpu_ids = [part.strip() for part in self.cuda_visible_devices.split(",")]
            if not gpu_ids or any(not part.isdigit() for part in gpu_ids):
                raise ValueError(
                    "runtime.cuda_visible_devices must be comma-separated "
                    "non-negative integer GPU IDs."
                )
            if len(gpu_ids) != len(set(gpu_ids)):
                raise ValueError(
                    "runtime.cuda_visible_devices must not contain duplicate GPU IDs."
                )


@dataclass(frozen=True)
class MOPDConfig:
    data: DataConfig
    model: ModelConfig
    actor: ActorConfig = field(default_factory=ActorConfig)
    rollout: RolloutConfig = field(default_factory=RolloutConfig)
    teacher_performance: TeacherPerformanceConfig = field(
        default_factory=TeacherPerformanceConfig
    )
    rollout_correction: RolloutCorrectionConfig = field(
        default_factory=RolloutCorrectionConfig
    )
    worker_placement: WorkerPlacementConfig = field(
        default_factory=WorkerPlacementConfig
    )
    audit: AuditConfig = field(default_factory=AuditConfig)
    region_dpo: RegionDPOConfig = field(default_factory=RegionDPOConfig)
    domain_budgeting: DomainBudgetingConfig = field(
        default_factory=DomainBudgetingConfig
    )
    paper_eval: PaperEvalConfig = field(default_factory=PaperEvalConfig)
    huggingface_checkpoint: HuggingFaceCheckpointConfig = field(
        default_factory=HuggingFaceCheckpointConfig
    )
    trainer: TrainerConfig = field(default_factory=TrainerConfig)
    ray_kwargs: RayKwargsConfig = field(default_factory=RayKwargsConfig)
    runtime: RuntimeConfig = field(default_factory=RuntimeConfig)
    extra_overrides: list[str] = field(default_factory=list)


def _expect_mapping(value: Any, key: str) -> dict[str, Any]:
    if not isinstance(value, dict):
        raise ValueError(f"Expected '{key}' to be a mapping.")
    return value


def _string_list(value: Any, key: str) -> list[str]:
    if isinstance(value, str):
        return [value]
    if isinstance(value, list) and all(isinstance(item, str) for item in value):
        return value
    raise ValueError(f"Expected '{key}' to be a string or a list of strings.")


def _float_mapping(value: Any, key: str) -> dict[str, float]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected '{key}' to be a mapping.")
    output: dict[str, float] = {}
    for item_key, item_value in value.items():
        numeric = float(item_value)
        if numeric <= 0:
            raise ValueError(f"Expected '{key}.{item_key}' to be positive.")
        output[str(item_key)] = numeric
    return output


def _string_mapping(value: Any, key: str) -> dict[str, str]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected '{key}' to be a mapping.")
    output: dict[str, str] = {}
    for item_key, item_value in value.items():
        if item_value is None:
            continue
        output[str(item_key)] = str(item_value)
    return output


def _string_list_mapping(value: Any, key: str) -> dict[str, list[str]]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise ValueError(f"Expected '{key}' to be a mapping.")
    output: dict[str, list[str]] = {}
    for item_key, item_value in value.items():
        output[str(item_key)] = _string_list(item_value, f"{key}.{item_key}")
    return output


def _optional_positive_int(value: Any, key: str) -> int | None:
    if value is None:
        return None
    numeric = int(value)
    if numeric <= 0:
        raise ValueError(f"Expected '{key}' to be positive.")
    return numeric


def _optional_positive_int_list(value: Any, key: str) -> list[int] | None:
    if value is None:
        return None
    if not isinstance(value, list):
        raise ValueError(f"Expected '{key}' to be a list of positive integers or null.")
    if not value:
        raise ValueError(f"Expected '{key}' to be non-empty when provided.")
    output: list[int] = []
    for index, item in enumerate(value):
        numeric = _optional_positive_int(item, f"{key}[{index}]")
        if numeric is None:
            raise ValueError(f"Expected '{key}[{index}]' to be a positive integer.")
        output.append(numeric)
    return output


def _worker_pool_placement(value: Any, key: str) -> WorkerPoolPlacementConfig:
    raw = _expect_mapping(value or {}, key)
    gpu_ids = raw.get("gpu_ids")
    if gpu_ids is not None and (
        not isinstance(gpu_ids, list)
        or not gpu_ids
        or any(type(item) is not int or item < 0 for item in gpu_ids)
        or len(set(gpu_ids)) != len(gpu_ids)
    ):
        raise ValueError(f"{key}.gpu_ids must contain distinct non-negative integers.")
    return WorkerPoolPlacementConfig(
        process_on_nodes=_optional_positive_int_list(
            raw.get("process_on_nodes"), f"{key}.process_on_nodes"
        ),
        n_gpus_per_node=_optional_positive_int(
            raw.get("n_gpus_per_node"), f"{key}.n_gpus_per_node"
        ),
        nnodes=_optional_positive_int(raw.get("nnodes"), f"{key}.nnodes"),
        gpu_ids=gpu_ids,
    )


def _worker_placement(value: Any) -> WorkerPlacementConfig:
    raw = _expect_mapping(value or {}, "worker_placement")
    placement = WorkerPlacementConfig(
        separate_ref_policy=bool(
            raw.get("separate_ref_policy", WorkerPlacementConfig.separate_ref_policy)
        ),
        share_ref_policy_gpus=bool(raw.get("share_ref_policy_gpus", False)),
        actor_rollout=_worker_pool_placement(
            raw.get("actor_rollout"), "worker_placement.actor_rollout"
        ),
        ref_policy=_worker_pool_placement(
            raw.get("ref_policy"), "worker_placement.ref_policy"
        ),
    )
    if placement.actor_rollout.gpu_ids is not None:
        raise ValueError("Actor GPU visibility must be set through runtime.cuda_visible_devices.")
    if placement.share_ref_policy_gpus:
        if not placement.separate_ref_policy or placement.ref_policy.gpu_ids is None:
            raise ValueError(
                "Shared ref GPUs require separate_ref_policy=true and explicit ref_policy.gpu_ids."
            )
    elif placement.ref_policy.gpu_ids is not None:
        raise ValueError("ref_policy.gpu_ids requires share_ref_policy_gpus=true.")
    return placement


def _optional_string(value: Any, key: str) -> str | None:
    if value is None:
        return None
    if isinstance(value, str):
        return value
    raise ValueError(f"Expected '{key}' to be a string or null.")


def _same_model_path(left: Any, right: Any) -> bool:
    if left is None or right is None:
        return False
    return os.path.normcase(os.path.normpath(str(left))) == os.path.normcase(
        os.path.normpath(str(right))
    )


def _validate_answer_state(audit: "AuditConfig") -> None:
    """Answer-state rules A/B run only on fixed per-domain control weighting (answer_state.py)."""

    from mopd_verl.domain_gradient.answer_state import CODE_CANDIDATE_MODES, RULES, SCOPES

    if not isinstance(audit.answer_state_scope, str) or audit.answer_state_scope not in SCOPES:
        raise ValueError(f"audit.answer_state_scope must be one of {SCOPES} (quote 'off': bare off is a YAML boolean).")
    if audit.answer_state_rule not in RULES:
        raise ValueError(f"audit.answer_state_rule must be one of {RULES}.")
    if audit.answer_state_code_candidates not in CODE_CANDIDATE_MODES:
        raise ValueError(f"audit.answer_state_code_candidates must be one of {CODE_CANDIDATE_MODES}.")
    if audit.answer_state_scope == "off":
        if audit.domain_answer_state_brake_token_ids:
            raise ValueError("Answer-state brake IDs are set but answer_state_scope is off.")
        return
    if not (
        audit.control_token_loss_weighting_enabled
        and audit.domain_control_token_ids
        and not audit.control_token_ids
    ):
        raise ValueError("Answer-state rules need fixed per-domain control weighting (domain_control_token_ids).")
    if (
        audit.control_token_online_selection_enabled
        or audit.control_token_speed_weighting_enabled
        or audit.control_token_phase_gate_enabled
        or audit.control_token_span_weighting_enabled
        or audit.control_token_adaptive_neighborhood_enabled
    ):
        raise ValueError("Answer-state rules support only fixed control weighting (no online/speed/phase/span/adaptive).")
    if audit.answer_state_reward_workers < 1 or not audit.answer_state_batch_timeout_seconds > 0:
        raise ValueError("audit.answer_state_reward_workers must be >= 1 and the batch timeout positive.")
    if audit.answer_state_rule == "next_outcome":
        if audit.domain_answer_state_brake_token_ids:
            raise ValueError("answer_state_rule next_outcome treats every pool token alike; do not set brake IDs.")
        return
    missing = set(audit.domain_control_token_ids) - set(audit.domain_answer_state_brake_token_ids)
    if missing:
        raise ValueError(f"Answer-state gating needs brake (reflection) IDs for every pooled domain; missing {sorted(missing)}.")
    for domain, ids in audit.domain_answer_state_brake_token_ids.items():
        extra = set(int(i) for i in ids) - set(audit.domain_control_token_ids.get(domain, ()))
        if extra:
            raise ValueError(f"answer-state brake IDs not in the {domain!r} control pool: {sorted(extra)[:10]}")


def _validate_brake_window(audit: "AuditConfig") -> None:
    """Brake window (M2) / adaptive weight (M3) / monitor (M4), brake_window.py."""

    uses_anchor = audit.brake_window_enabled or audit.brake_monitor_enabled
    if audit.domain_brake_window_anchor_token_ids and not uses_anchor:
        raise ValueError("Brake-window anchor IDs are set but neither brake_window_enabled nor brake_monitor_enabled is on.")
    if uses_anchor and not audit.domain_brake_window_anchor_token_ids:
        raise ValueError("brake_window_enabled / brake_monitor_enabled need domain_brake_window_anchor_token_ids.")
    if audit.brake_window_length < 1:
        raise ValueError("audit.brake_window_length must be >= 1.")
    if audit.brake_window_weight is not None and not (
        math.isfinite(audit.brake_window_weight) and audit.brake_window_weight >= 0.0
    ):
        raise ValueError("audit.brake_window_weight must be finite and non-negative.")
    if audit.brake_window_prose_only and not audit.brake_window_enabled:
        raise ValueError("brake_window_prose_only needs brake_window_enabled.")
    low, high = audit.adaptive_control_weight_min, audit.adaptive_control_weight_max
    if not (math.isfinite(low) and math.isfinite(high) and 0.0 <= low <= high):
        raise ValueError("audit.adaptive_control_weight_min/max must be finite with 0 <= min <= max.")
    if not (audit.brake_window_enabled or audit.adaptive_control_weight_enabled):
        return
    if not (
        audit.control_token_loss_weighting_enabled
        and audit.domain_control_token_ids
        and not audit.control_token_ids
    ):
        raise ValueError("Brake window / adaptive weight need fixed per-domain control weighting (domain_control_token_ids).")
    if (
        audit.control_token_online_selection_enabled
        or audit.control_token_speed_weighting_enabled
        or audit.control_token_phase_gate_enabled
        or audit.control_token_span_weighting_enabled
        or audit.control_token_adaptive_neighborhood_enabled
        or audit.answer_state_scope != "off"
    ):
        raise ValueError(
            "Brake window / adaptive weight support only fixed control weighting (no online/speed/phase/span/adaptive "
            "neighbourhood/answer-state)."
        )
    for domain in audit.domain_brake_window_anchor_token_ids:
        if domain not in audit.domain_control_token_ids:
            raise ValueError(f"Brake-window anchor domain {domain!r} has no control pool.")


def load_config(path: str | Path) -> MOPDConfig:
    root = load_raw_config(path)

    data_raw = _expect_mapping(root.get("data", {}), "data")
    model_raw = _expect_mapping(root.get("model", {}), "model")
    paper_eval_raw = _expect_mapping(root.get("paper_eval", {}), "paper_eval")
    huggingface_checkpoint_raw = _expect_mapping(
        root.get("huggingface_checkpoint", {}), "huggingface_checkpoint"
    )
    domain_budgeting_raw = _expect_mapping(
        root.get("domain_budgeting", {}), "domain_budgeting"
    )
    domain_train_files = _string_list_mapping(
        data_raw.get("domain_train_files"), "data.domain_train_files"
    )
    train_files = (
        _string_list(data_raw.get("train_files"), "data.train_files")
        if data_raw.get("train_files") is not None
        else [file_path for files in domain_train_files.values() for file_path in files]
    )
    if not train_files:
        raise ValueError(
            "Expected 'data.train_files' or 'data.domain_train_files' to contain at least one file."
        )

    data = DataConfig(
        train_files=train_files,
        val_files=_string_list(data_raw.get("val_files"), "data.val_files"),
        domain_train_files=domain_train_files,
        domain_sampling_weights=_float_mapping(
            data_raw.get("domain_sampling_weights"), "data.domain_sampling_weights"
        ),
        domain_sampling_replacement=bool(
            data_raw.get(
                "domain_sampling_replacement", DataConfig.domain_sampling_replacement
            )
        ),
        load_parquet_direct=bool(
            data_raw.get("load_parquet_direct", DataConfig.load_parquet_direct)
        ),
        train_batch_size=int(
            data_raw.get("train_batch_size", DataConfig.train_batch_size)
        ),
        val_batch_size=(
            None
            if data_raw.get("val_batch_size") is None
            else int(data_raw["val_batch_size"])
        ),
        max_prompt_length=int(
            data_raw.get("max_prompt_length", DataConfig.max_prompt_length)
        ),
        max_response_length=int(
            data_raw.get("max_response_length", DataConfig.max_response_length)
        ),
        filter_overlong_prompts=bool(data_raw.get("filter_overlong_prompts", True)),
        truncation=str(data_raw.get("truncation", DataConfig.truncation)),
        shuffle=bool(data_raw.get("shuffle", True)),
        validation_shuffle=bool(
            data_raw.get("validation_shuffle", DataConfig.validation_shuffle)
        ),
        seed=int(data_raw.get("seed", DataConfig.seed)),
        return_raw_chat=bool(data_raw.get("return_raw_chat", True)),
        enable_thinking=bool(data_raw.get("enable_thinking", False)),
        need_tools_kwargs=bool(data_raw.get("need_tools_kwargs", False)),
        dataloader_num_workers=(
            None
            if data_raw.get("dataloader_num_workers") is None
            else int(data_raw["dataloader_num_workers"])
        ),
    )
    primary_teacher_raw = model_raw.get(
        "primary_teacher_path",
        model_raw.get("reasoning_teacher_path", model_raw.get("math_teacher_path")),
    )
    if primary_teacher_raw is None:
        raise ValueError(
            "Expected 'model.primary_teacher_path', 'model.reasoning_teacher_path', "
            "or 'model.math_teacher_path'."
        )
    secondary_teacher_raw = model_raw.get(
        "secondary_teacher_path",
        model_raw.get("code_teacher_path", primary_teacher_raw),
    )
    code_teacher_raw = model_raw.get(
        "code_teacher_path",
        (
            secondary_teacher_raw
            if secondary_teacher_raw is not None
            else primary_teacher_raw
        ),
    )
    if _same_model_path(secondary_teacher_raw, primary_teacher_raw):
        secondary_teacher_raw = (
            None
            if _same_model_path(code_teacher_raw, primary_teacher_raw)
            else code_teacher_raw
        )
    teacher_model_device = str(model_raw.get("teacher_model_device", "cpu")).lower()
    if teacher_model_device == "cuda":
        teacher_model_device = "gpu"
    if teacher_model_device not in {"cpu", "gpu"}:
        raise ValueError(
            "Expected model.teacher_model_device to be one of: 'cpu', 'gpu', or 'cuda'."
        )
    attn_implementation_raw = model_raw.get(
        "attn_implementation",
        ModelConfig.attn_implementation,
    )
    if (
        not isinstance(attn_implementation_raw, str)
        or not attn_implementation_raw.strip()
    ):
        raise ValueError("Expected model.attn_implementation to be a non-empty string.")
    attn_implementation = attn_implementation_raw.strip()
    math_teacher_path = str(model_raw.get("math_teacher_path", primary_teacher_raw))
    code_teacher_path = str(code_teacher_raw)
    if_teacher_raw = model_raw.get("if_teacher_path")
    if_teacher_path = None if if_teacher_raw is None else str(if_teacher_raw)
    domain_teacher_paths = _string_mapping(
        model_raw.get("domain_teacher_paths", model_raw.get("teacher_paths")),
        "model.domain_teacher_paths",
    )
    if not domain_teacher_paths:
        domain_teacher_paths = {
            "math": math_teacher_path,
            "code": code_teacher_path,
        }
        if if_teacher_path is not None:
            domain_teacher_paths["if"] = if_teacher_path
    else:
        domain_teacher_paths.setdefault("math", math_teacher_path)
        domain_teacher_paths.setdefault("code", code_teacher_path)
        if if_teacher_path is not None:
            domain_teacher_paths.setdefault("if", if_teacher_path)
    legacy_student_base_raw = model_raw.get(
        "student_base_path",
        model_raw["student_path"],
    )
    gopd_reference_raw = model_raw.get(
        "gopd_reference_path",
        legacy_student_base_raw,
    )
    model = ModelConfig(
        student_path=str(model_raw["student_path"]),
        student_base_path=(
            None if legacy_student_base_raw is None else str(legacy_student_base_raw)
        ),
        gopd_reference_path=(
            None if gopd_reference_raw is None else str(gopd_reference_raw)
        ),
        math_teacher_path=math_teacher_path,
        code_teacher_path=code_teacher_path,
        if_teacher_path=if_teacher_path,
        domain_teacher_paths=domain_teacher_paths,
        reasoning_teacher_path=(
            None
            if model_raw.get("reasoning_teacher_path") is None
            else str(model_raw["reasoning_teacher_path"])
        ),
        primary_teacher_path=str(primary_teacher_raw),
        secondary_teacher_path=(
            None if secondary_teacher_raw is None else str(secondary_teacher_raw)
        ),
        teacher_model_device=teacher_model_device,
        attn_implementation=attn_implementation,
        use_remove_padding=bool(model_raw.get("use_remove_padding", True)),
    )
    actor = ActorConfig(**_expect_mapping(root.get("actor", {}), "actor"))
    validate_token_category_loss(actor)
    rollout = RolloutConfig(**_expect_mapping(root.get("rollout", {}), "rollout"))
    teacher_performance = parse_teacher_performance(
        _expect_mapping(root.get("teacher_performance", {}), "teacher_performance")
    )
    rollout_correction = RolloutCorrectionConfig(
        **_expect_mapping(root.get("rollout_correction", {}), "rollout_correction")
    )
    worker_placement = _worker_placement(root.get("worker_placement", {}))
    trainer = TrainerConfig(**_expect_mapping(root.get("trainer", {}), "trainer"))
    audit = AuditConfig(**_expect_mapping(root.get("audit", {}), "audit"))
    from mopd_verl.domain_gradient.occurrence_config import (
        uses_current_step_selection,
        uses_versioned_next_step_selection,
        validate_occurrence_config,
    )

    validate_occurrence_config(audit, actor)
    if uses_current_step_selection(audit) or uses_versioned_next_step_selection(audit):
        from mopd_verl.domain_gradient.occurrence_config import validate_occurrence_actor

        validate_occurrence_actor(actor)
        if actor.ppo_mini_batch_size != data.train_batch_size * rollout.n:
            raise ValueError(
                "token selection requires exactly one full actor minibatch"
            )
    region_dpo = with_control_token_fallback(
        parse_region_dpo_config(root.get("region_dpo", {})),
        control_token_ids=audit.control_token_ids,
        domain_control_token_ids=audit.domain_control_token_ids,
    )
    validate_region_dpo_config(
        region_dpo,
        max_response_length=data.max_response_length,
    )
    if region_dpo.enabled and (
        uses_current_step_selection(audit) or uses_versioned_next_step_selection(audit)
    ):
        raise ValueError("current-step/versioned selection does not support region_dpo")
    domain_budgeting = parse_domain_budgeting_config(domain_budgeting_raw)
    normalized_loss_builder = distill_loss_builder(actor)
    topk_distillation_active = uses_topk_distill_loss(actor)
    effective_online_selection_modes, effective_online_weight_modes = (
        validate_online_control_mode_contracts(
            audit.domains,
            selection_mode=audit.control_token_online_selection_mode,
            weight_mode=audit.control_token_online_weight_mode,
            selection_mode_by_domain=(
                audit.control_token_online_selection_mode_by_domain
            ),
            weight_mode_by_domain=audit.control_token_online_weight_mode_by_domain,
            interval=audit.control_token_online_audit_interval_steps,
            window=audit.control_token_online_window_steps,
            loss_ratio_alpha=audit.control_token_loss_ratio_alpha,
            control_token_weight=audit.control_token_loss_weight,
        )
    )
    online_candidate_scope = normalize_candidate_scope(
        audit.control_token_online_candidate_scope
    )
    validate_token_baseline_config(
        actor,
        uses_topk_distillation=topk_distillation_active,
    )
    if audit.enabled:
        # Same name the trainer attaches to every batch; launch.py turns
        # rollout teacher-prefix sampling on in the policy loss as well.
        validate_loss_variance_signal(
            audit.loss_variance_signal,
            configured_token_loss_name(
                replace(
                    actor,
                    teacher_prefix_enabled=(
                        actor.teacher_prefix_enabled
                        or rollout.teacher_prefix_sampling_enabled
                    ),
                )
            ),
        )
    if token_baseline_method(actor) in {
        TOKEN_BASELINE_TIP_TOPK32,
        TOKEN_BASELINE_FIRE_OPD,
    }:
        expected_ppo_batch = data.train_batch_size * rollout.n
        if actor.ppo_epochs != 1:
            raise ValueError(
                "Batch-scoped TIP/FiRe scoring requires actor.ppo_epochs=1."
            )
        if actor.ppo_mini_batch_size != expected_ppo_batch:
            raise ValueError(
                "Batch-scoped TIP/FiRe scoring requires one optimizer "
                "mini-batch covering the rollout batch: expected "
                f"actor.ppo_mini_batch_size={expected_ppo_batch}, got "
                f"{actor.ppo_mini_batch_size}."
            )
    if uses_tip_full_vocab_loss(actor):
        expected_ppo_batch = data.train_batch_size
        if actor.topk_distill_enabled:
            raise ValueError("Native TIP cannot enable Top-K distillation.")
        if actor.multi_teacher_distill:
            raise ValueError(
                "Native TIP currently supports one colocated teacher; "
                "actor.multi_teacher_distill must be false."
            )
        if token_baseline_method(actor) != "none":
            raise ValueError(
                "Native TIP owns its full-vocabulary selector; "
                "actor.token_baseline_method must be 'none'."
            )
        if actor.use_kl_loss:
            raise ValueError("Native TIP requires actor.use_kl_loss=false.")
        if actor.ppo_epochs != 1:
            raise ValueError("Native TIP requires actor.ppo_epochs=1.")
        if actor.ppo_mini_batch_size != expected_ppo_batch:
            raise ValueError(
                "Native TIP requires one optimizer mini-batch covering all "
                f"prompt groups before rollout repetition ({expected_ppo_batch})."
            )
        if actor.ppo_micro_batch_size_per_gpu != 1:
            raise ValueError(
                "Native TIP currently requires " "actor.ppo_micro_batch_size_per_gpu=1."
            )
        if actor.use_dynamic_bsz:
            raise ValueError("Native TIP does not support dynamic micro-batches.")
        if not actor.param_offload or not actor.optimizer_offload:
            raise ValueError(
                "Native TIP requires actor param and optimizer offload so the "
                "colocated teacher and student run sequentially."
            )
        if model.teacher_model_device != "cpu":
            raise ValueError("Native TIP requires model.teacher_model_device=cpu.")
        if model.use_remove_padding:
            raise ValueError(
                "Native TIP currently requires model.use_remove_padding=false."
            )
        if rollout.mode != "sync":
            raise ValueError("Native TIP currently requires synchronous rollout.")
        if rollout.calculate_log_probs:
            raise ValueError(
                "Native TIP does not consume rollout log probabilities; set "
                "rollout.calculate_log_probs=false."
            )
        if rollout.teacher_prefix_sampling_enabled or rollout.multi_turn_enable:
            raise ValueError(
                "Native TIP currently supports plain single-turn student rollouts."
            )
        if rollout_correction.rollout_is not in {None, "null", "none"}:
            raise ValueError("Native TIP does not use rollout importance sampling.")
        if worker_placement.separate_ref_policy:
            raise ValueError(
                "Native TIP requires worker_placement.separate_ref_policy=false."
            )
        actor_world_size = trainer.n_gpus_per_node * trainer.nnodes
        repeated_batch_size = data.train_batch_size * rollout.n
        if repeated_batch_size % actor_world_size:
            raise ValueError(
                "Native TIP rollout batch must divide evenly across actor GPUs."
            )
        if not 0.0 < actor.tip_native_retention_ratio <= 1.0:
            raise ValueError("actor.tip_native_retention_ratio must be in (0, 1].")
        if not 0.0 < actor.tip_native_entropy_clip_quantile <= 1.0:
            raise ValueError(
                "actor.tip_native_entropy_clip_quantile must be in (0, 1]."
            )
        if actor.tip_native_chunk_size < 1:
            raise ValueError("actor.tip_native_chunk_size must be positive.")
        if actor.tip_native_temperature <= 0.0:
            raise ValueError("actor.tip_native_temperature must be positive.")
        if audit.enabled or region_dpo.enabled or domain_budgeting.enabled:
            raise ValueError(
                "Native TIP's dedicated trainer does not run audit, Region-DPO, "
                "or dynamic domain-budgeting side paths; disable them."
            )
    if (
        audit.control_token_online_selection_enabled
        and any(
            mode == TOP_KL_STUDENT_ENTROPY_SELECTION_MODE
            for _, mode in effective_online_selection_modes
        )
        and not topk_distillation_active
    ):
        raise ValueError(
            "top_kl_student_entropy requires an active Top-K distillation loss."
        )
    if normalized_loss_builder == "eopd":
        if rollout_correction.rollout_is not in {None, "null", "none"}:
            raise ValueError(
                "Paper-native EOPD requires rollout_correction.rollout_is=null."
            )
        if actor.eopd_topk_k < 1:
            raise ValueError("actor.eopd_topk_k must be positive for EOPD.")
        if (
            not math.isfinite(actor.eopd_entropy_threshold)
            or actor.eopd_entropy_threshold < 0.0
        ):
            raise ValueError(
                "actor.eopd_entropy_threshold must be finite and non-negative."
            )
        if (
            not math.isfinite(actor.eopd_forward_kl_weight)
            or actor.eopd_forward_kl_weight < 0.0
        ):
            raise ValueError(
                "actor.eopd_forward_kl_weight must be finite and non-negative."
            )
    if normalized_loss_builder in {"gopd", "exopd"}:
        if model.gopd_reference_path is None:
            raise ValueError(
                "G-OPD/ExOPD requires model.gopd_reference_path (or legacy "
                "model.student_base_path) to point to a frozen reference."
            )
        if not math.isfinite(actor.lambda_vals) or actor.lambda_vals < 0.0:
            raise ValueError(
                "G-OPD requires actor.lambda_vals to be finite and non-negative."
            )
        if normalized_loss_builder == "exopd" and actor.lambda_vals <= 1.0:
            raise ValueError(
                "ExOPD is the reward-extrapolation regime and requires "
                "actor.lambda_vals > 1."
            )
        if actor.topk_distill_enabled:
            raise ValueError(
                "G-OPD/ExOPD is a chosen-token objective and cannot enable "
                "actor.topk_distill_enabled."
            )
    if not 0.0 < audit.token_gradient_tail_fraction <= 1.0:
        raise ValueError("audit.token_gradient_tail_fraction must be in (0, 1].")
    if audit.token_gradient_tail_min_tokens < 1:
        raise ValueError("audit.token_gradient_tail_min_tokens must be at least 1.")
    if not 0.0 <= audit.token_gradient_top_p <= 1.0:
        raise ValueError("audit.token_gradient_top_p must be in [0, 1].")
    if (
        audit.token_gradient_enabled
        and (audit.token_gradient_tail_enabled or audit.token_gradient_top_p_enabled)
        and not audit.token_gradient_loss_abs_selection_enabled
    ):
        raise ValueError(
            "Loss-ranked token-gradient statistics require "
            "audit.token_gradient_loss_abs_selection_enabled=true."
        )
    if not 0.0 <= audit.dynamic_domain_loss_weighting_ema_beta < 1.0:
        raise ValueError(
            "audit.dynamic_domain_loss_weighting_ema_beta must be in [0, 1)."
        )
    if not 0.0 <= audit.dynamic_domain_loss_weighting_weight_ema_beta < 1.0:
        raise ValueError(
            "audit.dynamic_domain_loss_weighting_weight_ema_beta must be " "in [0, 1)."
        )
    if audit.dynamic_domain_loss_weighting_signal_source not in {
        "gradient_norm",
        "domain_gradient_projection_share",
    }:
        raise ValueError(
            "audit.dynamic_domain_loss_weighting_signal_source must be "
            "'gradient_norm' or 'domain_gradient_projection_share'."
        )
    if audit.dynamic_domain_loss_weighting_alpha < 0.0:
        raise ValueError(
            "audit.dynamic_domain_loss_weighting_alpha must be non-negative."
        )
    if (
        audit.dynamic_domain_loss_weighting_min <= 0.0
        or audit.dynamic_domain_loss_weighting_min > 1.0
        or audit.dynamic_domain_loss_weighting_max < 1.0
    ):
        raise ValueError(
            "Dynamic domain loss weight bounds must be positive and contain " "1.0."
        )
    if (
        not math.isfinite(audit.control_token_loss_weight)
        or audit.control_token_loss_weight < 0.0
    ):
        raise ValueError(
            "audit.control_token_loss_weight must be finite and non-negative."
        )
    if (
        not math.isfinite(audit.control_token_other_weight)
        or audit.control_token_other_weight < 0.0
    ):
        raise ValueError(
            "audit.control_token_other_weight must be finite and non-negative."
        )
    if audit.control_token_other_weight != 1.0:
        if not (
            audit.control_token_loss_weighting_enabled
            and audit.domain_control_token_ids
            and not audit.control_token_ids
        ):
            raise ValueError(
                "audit.control_token_other_weight != 1 requires fixed per-domain "
                "Control weighting (domain_control_token_ids, no shared control_token_ids)."
            )
        if (
            audit.control_token_online_selection_enabled
            or audit.control_token_speed_weighting_enabled
            or audit.control_token_phase_gate_enabled
            or audit.control_token_span_weighting_enabled
            or audit.control_token_adaptive_neighborhood_enabled
            or audit.control_token_normalize_per_domain
        ):
            raise ValueError(
                "audit.control_token_other_weight != 1 supports only fixed weighting "
                "without online selection, speed/phase/span/adaptive weighting or "
                "per-domain normalisation."
            )
        if audit.control_token_other_weight == 0.0 and audit.control_token_loss_weight == 0.0:
            raise ValueError("control_token_loss_weight and control_token_other_weight cannot both be 0.")
    _validate_answer_state(audit)
    _validate_brake_window(audit)
    from mopd_verl.domain_gradient.gated_window import validate_gated_window

    validate_gated_window(audit, actor, step_batch_size=data.train_batch_size * rollout.n)
    if audit.gated_window_enabled and domain_budgeting.enabled:
        raise ValueError("Gated window weighting cannot be combined with domain budgeting.")
    if (
        audit.control_token_loss_weighting_enabled
        and not audit.control_token_ids
        and not audit.domain_control_token_ids
        and not (
            audit.control_token_online_selection_enabled
            and (
                online_candidate_scope == FULL_VOCABULARY_CANDIDATE_SCOPE
                or audit.control_token_candidate_ids
                or audit.domain_control_token_candidate_ids
                or audit.domain_control_token_candidate_groups
            )
        )
    ):
        raise ValueError(
            "Fixed Control-token IDs or online candidate IDs must be "
            "non-empty when Control-token loss weighting is enabled."
        )
    if audit.control_token_ids and audit.domain_control_token_ids:
        raise ValueError(
            "Configure either audit.control_token_ids or "
            "audit.domain_control_token_ids, not both."
        )
    unknown_control_domains = set(audit.domain_control_token_ids) - set(audit.domains)
    if unknown_control_domains:
        raise ValueError(
            "audit.domain_control_token_ids contains unknown domains: "
            + ", ".join(sorted(unknown_control_domains))
        )
    if any(not token_ids for token_ids in audit.domain_control_token_ids.values()):
        raise ValueError("audit.domain_control_token_ids entries must be non-empty.")
    if any(token_id < 0 for token_id in audit.control_token_candidate_ids):
        raise ValueError("audit.control_token_candidate_ids must be non-negative.")
    if len(audit.control_token_candidate_ids) != len(
        set(audit.control_token_candidate_ids)
    ):
        raise ValueError(
            "audit.control_token_candidate_ids must not contain duplicates."
        )
    domain_candidates = audit.domain_control_token_candidate_ids
    domain_candidate_groups = audit.domain_control_token_candidate_groups
    candidate_source_count = sum(
        bool(value)
        for value in (
            audit.control_token_candidate_ids,
            domain_candidates,
            domain_candidate_groups,
        )
    )
    if candidate_source_count > 1:
        raise ValueError(
            "Configure either audit.control_token_candidate_ids or "
            "audit.domain_control_token_candidate_ids or "
            "audit.domain_control_token_candidate_groups, not more than one."
        )
    if audit.control_token_online_selection_enabled:
        validate_candidate_scope_contract(
            online_candidate_scope,
            candidate_source_count=candidate_source_count,
            selection_modes=tuple(mode for _, mode in effective_online_selection_modes),
            candidate_vocab_size=audit.control_token_online_candidate_vocab_size,
            top_k_per_group=audit.control_token_online_top_k_per_group,
            require_full_vocab_size=False,
        )
    if domain_candidates and set(domain_candidates) != set(audit.domains):
        raise ValueError(
            "audit.domain_control_token_candidate_ids keys must exactly "
            "match audit.domains."
        )
    if any(not token_ids for token_ids in domain_candidates.values()):
        raise ValueError(
            "audit.domain_control_token_candidate_ids entries must be " "non-empty."
        )
    if any(
        token_id < 0
        for token_ids in domain_candidates.values()
        for token_id in token_ids
    ):
        raise ValueError(
            "audit.domain_control_token_candidate_ids must be non-negative."
        )
    if any(
        len(token_ids) != len(set(token_ids))
        for token_ids in domain_candidates.values()
    ):
        raise ValueError(
            "audit.domain_control_token_candidate_ids entries must not "
            "contain duplicates."
        )
    if domain_candidate_groups and set(domain_candidate_groups) != set(audit.domains):
        raise ValueError(
            "audit.domain_control_token_candidate_groups keys must exactly "
            "match audit.domains."
        )
    if any(not groups for groups in domain_candidate_groups.values()):
        raise ValueError(
            "audit.domain_control_token_candidate_groups entries must contain "
            "at least one group."
        )
    if any(
        not token_ids
        for groups in domain_candidate_groups.values()
        for token_ids in groups.values()
    ):
        raise ValueError(
            "audit.domain_control_token_candidate_groups group entries must be "
            "non-empty."
        )
    if any(
        token_id < 0
        for groups in domain_candidate_groups.values()
        for token_ids in groups.values()
        for token_id in token_ids
    ):
        raise ValueError(
            "audit.domain_control_token_candidate_groups must be non-negative."
        )
    if any(
        len(token_ids) != len(set(token_ids))
        for groups in domain_candidate_groups.values()
        for token_ids in groups.values()
    ):
        raise ValueError(
            "audit.domain_control_token_candidate_groups group entries must not "
            "contain duplicates."
        )
    for domain, groups in domain_candidate_groups.items():
        flattened = [
            token_id for token_ids in groups.values() for token_id in token_ids
        ]
        if len(flattened) != len(set(flattened)):
            raise ValueError(
                "audit.domain_control_token_candidate_groups groups must be "
                f"disjoint within domain {domain!r}."
            )
    if (
        audit.control_token_online_audit_interval_steps < 1
        or audit.control_token_online_window_steps < 1
        or audit.control_token_online_top_k < 1
    ):
        raise ValueError(
            "Online Control audit interval, window, and Top-K must be positive."
        )
    if audit.control_token_online_budget_mode not in ONLINE_CONTROL_BUDGET_MODES:
        allowed = ", ".join(sorted(ONLINE_CONTROL_BUDGET_MODES))
        raise ValueError(
            "audit.control_token_online_budget_mode must be one of: " f"{allowed}."
        )
    if (
        not math.isfinite(audit.control_token_online_top_p)
        or not 0.0 < audit.control_token_online_top_p <= 1.0
    ):
        raise ValueError(
            "audit.control_token_online_top_p must be finite and in (0, 1]."
        )
    normalize_top_p_by_domain(
        audit.domains,
        audit.control_token_online_top_p_by_domain,
    )
    if (
        domain_candidate_groups
        and audit.control_token_online_budget_mode == TOP_K_BUDGET_MODE
    ):
        if (
            audit.control_token_online_top_k_per_group is None
            or audit.control_token_online_top_k_per_group < 1
        ):
            raise ValueError(
                "Grouped online Control selection requires a positive "
                "audit.control_token_online_top_k_per_group."
            )
        expected_top_ks = {
            audit.control_token_online_top_k_per_group * len(groups)
            for groups in domain_candidate_groups.values()
        }
        if expected_top_ks != {audit.control_token_online_top_k}:
            raise ValueError(
                "audit.control_token_online_top_k must equal per-group K times "
                "the number of groups in every domain."
            )
    elif audit.control_token_online_top_k_per_group is not None:
        raise ValueError(
            "audit.control_token_online_top_k_per_group requires grouped "
            "Top-K selection."
        )
    if (
        any(
            weight_mode == LOSS_RATIO_ONLINE_WEIGHT_MODE
            for _, weight_mode in effective_online_weight_modes
        )
        and audit.control_token_loss_weight < 1.0
    ):
        raise ValueError(
            "Loss-ratio weighting uses audit.control_token_loss_weight as its "
            "maximum and requires it to be at least 1."
        )
    if (
        not math.isfinite(audit.control_token_online_min_mean_occurrences_per_step)
        or audit.control_token_online_min_mean_occurrences_per_step < 0.0
    ):
        raise ValueError(
            "Online Control minimum mean occurrences must be finite and "
            "non-negative."
        )
    if audit.control_token_online_selection_enabled:
        if not audit.control_token_loss_weighting_enabled:
            raise ValueError(
                "Online Control selection requires Control-token loss "
                "weighting to be enabled."
            )
        if audit.control_token_ids or audit.domain_control_token_ids:
            raise ValueError(
                "Online Control selection cannot be combined with fixed "
                "Control-token IDs."
            )
        if (
            audit.control_token_speed_weighting_enabled
            or audit.control_token_phase_gate_enabled
            or audit.control_token_span_weighting_enabled
        ):
            raise ValueError(
                "Online Control selection is mutually exclusive with speed, "
                "phase-gate, and successor-span weighting."
            )
    if (
        audit.control_token_adaptive_neighborhood_max_distance < 1
        or audit.control_token_adaptive_neighborhood_min_far_tokens < 1
    ):
        raise ValueError(
            "Adaptive-neighborhood distance and min_far_tokens must be positive."
        )
    if (
        not math.isfinite(audit.control_token_adaptive_neighborhood_epsilon)
        or audit.control_token_adaptive_neighborhood_epsilon <= 0.0
    ):
        raise ValueError(
            "audit.control_token_adaptive_neighborhood_epsilon must be positive."
        )
    adaptive_clip = audit.control_token_adaptive_neighborhood_relative_loss_clip_max
    adaptive_threshold = (
        audit.control_token_adaptive_neighborhood_relative_loss_threshold
    )
    if not all(math.isfinite(value) for value in (adaptive_clip, adaptive_threshold)):
        raise ValueError("Adaptive-neighborhood relative-loss bounds must be finite.")
    if not 0.0 <= adaptive_threshold <= adaptive_clip:
        raise ValueError("Adaptive-neighborhood threshold must be in [0, clip_max].")
    if audit.control_token_adaptive_neighborhood_enabled:
        if audit.token_gradient_enabled:
            raise ValueError(
                "Per-token adaptive neighborhoods cannot be combined with "
                "token-gradient replay because the diagnostic ranking does "
                "not reconstruct the adaptive multiplier."
            )
        if not audit.control_token_online_selection_enabled and set(
            audit.domain_control_token_ids
        ) != set(audit.domains):
            raise ValueError(
                "Adaptive-neighborhood control requires fixed "
                "domain_control_token_ids that exactly match audit.domains or "
                "an enabled online selector."
            )
        if (
            not audit.control_token_loss_weighting_enabled
            or audit.control_token_loss_weight < 1.0
        ):
            raise ValueError(
                "Adaptive-neighborhood control requires enabled fixed "
                "Control-token weighting with weight at least 1."
            )
        if (
            audit.control_token_ids
            or audit.control_token_speed_weighting_enabled
            or audit.control_token_phase_gate_enabled
            or audit.control_token_span_weighting_enabled
            or audit.all_domain_shared_token_loss_weighting_enabled
        ):
            raise ValueError(
                "Adaptive-neighborhood control is mutually exclusive with "
                "global IDs, speed, phase, span, and shared-token modes."
            )
        if audit.control_token_online_selection_enabled and any(
            weight_mode != FIXED_ONLINE_WEIGHT_MODE
            for _, weight_mode in effective_online_weight_modes
        ):
            raise ValueError(
                "Adaptive-neighborhood online selection requires fixed online "
                "Control-token weights."
            )
        if not actor.topk_distill_enabled:
            raise ValueError(
                "Per-token adaptive neighborhoods require Top-K distillation."
            )
        if normalized_loss_builder != "topk_kl":
            raise ValueError(
                "Per-token adaptive neighborhoods currently require the "
                "topk_kl loss builder."
            )
        if region_dpo.enabled:
            raise ValueError(
                "Per-token adaptive neighborhoods do not support Region-DPO."
            )
        if actor.entropy_coeff != 0 or actor.kl_loss_coef != 0:
            raise ValueError(
                "Per-token adaptive neighborhoods require zero entropy and KL "
                "auxiliary coefficients so the gated configured loss is exact."
            )
        if actor.teacher_prefix_enabled:
            raise ValueError(
                "Per-token adaptive neighborhoods do not support teacher-prefix loss."
            )
        expected_adaptive_batch = data.train_batch_size * rollout.n
        if (
            actor.ppo_epochs != 1
            or actor.ppo_mini_batch_size != expected_adaptive_batch
        ):
            raise ValueError(
                "Per-token adaptive neighborhoods require one optimizer "
                "mini-batch covering the complete rollout step and one PPO "
                "epoch: expected actor.ppo_mini_batch_size="
                f"{expected_adaptive_batch} and actor.ppo_epochs=1."
            )
    if not 0.0 <= audit.control_token_phase_gate_ema_beta < 1.0:
        raise ValueError("audit.control_token_phase_gate_ema_beta must be in [0, 1).")
    if audit.control_token_phase_gate_window_steps < 1:
        raise ValueError(
            "audit.control_token_phase_gate_window_steps must be positive."
        )
    if audit.control_token_phase_gate_temperature <= 0.0:
        raise ValueError("audit.control_token_phase_gate_temperature must be positive.")
    if not 0.0 <= audit.control_token_phase_gate_initial <= 1.0:
        raise ValueError("audit.control_token_phase_gate_initial must be in [0, 1].")
    if audit.control_token_span_length < 0:
        raise ValueError("audit.control_token_span_length must be non-negative.")
    if audit.control_token_span_decay_tau <= 0.0:
        raise ValueError("audit.control_token_span_decay_tau must be positive.")
    if audit.control_token_speed_window_steps < 1:
        raise ValueError("audit.control_token_speed_window_steps must be positive.")
    if not 0.0 <= audit.control_token_speed_ema_beta < 1.0:
        raise ValueError("audit.control_token_speed_ema_beta must be in [0, 1).")
    if audit.control_token_speed_update_interval_steps < 1:
        raise ValueError(
            "audit.control_token_speed_update_interval_steps must be positive."
        )
    if audit.control_token_speed_initial_weight < 0.0:
        raise ValueError(
            "audit.control_token_speed_initial_weight must be non-negative."
        )
    if audit.control_token_speed_min_occurrences < 1:
        raise ValueError("audit.control_token_speed_min_occurrences must be positive.")
    if len(audit.control_token_speed_weight_knots) < 2:
        raise ValueError(
            "audit.control_token_speed_weight_knots requires at least two knots."
        )
    prior_speed: float | None = None
    for knot in audit.control_token_speed_weight_knots:
        if len(knot) != 2:
            raise ValueError(
                "Each audit.control_token_speed_weight_knots entry must contain "
                "exactly [speed, weight]."
            )
        speed, weight = float(knot[0]), float(knot[1])
        if not math.isfinite(speed) or not math.isfinite(weight):
            raise ValueError("audit.control_token_speed_weight_knots must be finite.")
        if weight < 0.0:
            raise ValueError(
                "audit.control_token_speed_weight_knots weights must be "
                "non-negative."
            )
        if prior_speed is not None and speed <= prior_speed:
            raise ValueError(
                "audit.control_token_speed_weight_knots speeds must be "
                "strictly increasing."
            )
        prior_speed = speed
    if audit.control_token_speed_weighting_enabled and (
        not audit.control_token_loss_weighting_enabled
        or not audit.domain_control_token_ids
    ):
        raise ValueError(
            "Control-token speed weighting requires enabled domain-specific "
            "control-token loss weighting."
        )
    if (
        audit.control_token_speed_weighting_enabled
        and audit.control_token_phase_gate_enabled
    ):
        raise ValueError(
            "Control-token speed weighting and phase gating are mutually " "exclusive."
        )
    if audit.control_token_phase_gate_enabled and (
        not audit.control_token_loss_weighting_enabled
        or not audit.domain_control_token_ids
        or audit.control_token_span_length < 1
    ):
        raise ValueError(
            "Control-token phase gating requires enabled domain-specific "
            "control weighting and a positive span length."
        )
    if (
        audit.control_token_span_weighting_enabled
        and not audit.control_token_phase_gate_enabled
    ):
        raise ValueError(
            "Successor-span weighting requires control-token phase gating."
        )
    if audit.all_domain_shared_token_loss_weight < 1.0:
        raise ValueError(
            "audit.all_domain_shared_token_loss_weight must be at least 1.0."
        )
    if audit.all_domain_shared_token_selection_mode not in {
        "per_step_mean_abs_loss",
        "cumulative_abs_loss",
    }:
        raise ValueError(
            "audit.all_domain_shared_token_selection_mode must be "
            "'per_step_mean_abs_loss' or 'cumulative_abs_loss'."
        )
    if (
        audit.all_domain_shared_token_top_k is not None
        and audit.all_domain_shared_token_top_k < 1
    ):
        raise ValueError(
            "audit.all_domain_shared_token_top_k must be null or at least 1."
        )
    if audit.all_domain_shared_token_loss_weighting_enabled and len(audit.domains) < 2:
        raise ValueError(
            "All-domain shared-token loss weighting requires at least two "
            "audit domains."
        )
    retired_gradient_modes = [
        name
        for name, enabled in (
            ("audit.sample_gradient_enabled", audit.sample_gradient_enabled),
        )
        if enabled
    ]
    if retired_gradient_modes:
        raise ValueError(
            "The clean domain-gradient rebuild retired nested sample backward "
            f"replay. Disable: {', '.join(retired_gradient_modes)}."
        )

    if data.dataloader_num_workers is not None and data.dataloader_num_workers < 0:
        raise ValueError("data.dataloader_num_workers must be non-negative.")
    validate_domain_budgeting_config(
        domain_budgeting,
        data=data,
        model=model,
        actor=actor,
        rollout=rollout,
        audit=audit,
        trainer=trainer,
    )

    return MOPDConfig(
        data=data,
        model=model,
        actor=actor,
        rollout=rollout,
        teacher_performance=teacher_performance,
        rollout_correction=rollout_correction,
        worker_placement=worker_placement,
        audit=audit,
        region_dpo=region_dpo,
        domain_budgeting=domain_budgeting,
        paper_eval=PaperEvalConfig(
            enabled=bool(paper_eval_raw.get("enabled", PaperEvalConfig.enabled)),
            script_path=_optional_string(
                paper_eval_raw.get("script_path"), "paper_eval.script_path"
            ),
            model_path=_optional_string(
                paper_eval_raw.get("model_path"), "paper_eval.model_path"
            ),
            output_dir=str(
                paper_eval_raw.get("output_dir", PaperEvalConfig.output_dir)
            ),
            datasets=_string_list(
                paper_eval_raw.get("datasets", DEFAULT_PAPER_EVAL_DATASETS),
                "paper_eval.datasets",
            ),
            run_on_initial_validation=bool(
                paper_eval_raw.get(
                    "run_on_initial_validation",
                    PaperEvalConfig.run_on_initial_validation,
                )
            ),
            evaluate_current_checkpoint=bool(
                paper_eval_raw.get(
                    "evaluate_current_checkpoint",
                    PaperEvalConfig.evaluate_current_checkpoint,
                )
            ),
            fail_on_error=bool(
                paper_eval_raw.get("fail_on_error", PaperEvalConfig.fail_on_error)
            ),
            timeout_seconds=int(
                paper_eval_raw.get("timeout_seconds", PaperEvalConfig.timeout_seconds)
            ),
        ),
        huggingface_checkpoint=HuggingFaceCheckpointConfig.from_mapping(
            huggingface_checkpoint_raw
        ),
        trainer=trainer,
        ray_kwargs=RayKwargsConfig(
            ray_init=RayInitConfig(
                **_expect_mapping(
                    root.get("ray_kwargs", {}).get("ray_init", {}), "ray_init"
                )
            )
        ),
        runtime=RuntimeConfig(**_expect_mapping(root.get("runtime", {}), "runtime")),
        extra_overrides=_string_list(
            root.get("extra_overrides", []), "extra_overrides"
        ),
    )
