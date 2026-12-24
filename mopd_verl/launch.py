"""Build and run config-driven multi-domain OPD commands."""

from __future__ import annotations

import argparse
import datetime
import os
import shlex
import subprocess
import sys
from collections.abc import Mapping, Sequence
from pathlib import Path

from mopd_verl.reproducibility import GLOBAL_SEED_ENV, PYTHON_HASH_SEED_ENV
from mopd_verl.settings import MOPDConfig, WorkerPoolPlacementConfig, load_config
from mopd_verl.teacher_performance_config import teacher_performance_overrides


def _bool(value: bool) -> str:
    return "True" if value else "False"


def _hydra_list(values: Sequence[str]) -> str:
    quoted = ", ".join(f"'{value}'" for value in values)
    return f"[{quoted}]"


def _hydra_int_list(values: Sequence[int]) -> str:
    return "[" + ", ".join(str(int(value)) for value in values) + "]"


def _hydra_int_list_dict(values: Mapping[str, Sequence[int]]) -> str:
    items = ", ".join(
        f"{key}: {_hydra_int_list(token_ids)}" for key, token_ids in values.items()
    )
    return "{" + items + "}"


def _hydra_nested_int_list_dict(
    values: Mapping[str, Mapping[str, Sequence[int]]],
) -> str:
    items = ", ".join(
        f"{domain}: {_hydra_int_list_dict(groups)}" for domain, groups in values.items()
    )
    return "{" + items + "}"


def _hydra_float_pair_list(values: Sequence[Sequence[float]]) -> str:
    pairs = ", ".join(f"[{float(pair[0]):g}, {float(pair[1]):g}]" for pair in values)
    return "[" + pairs + "]"


def _hydra_float_dict(values: Mapping[str, float]) -> str:
    items = ", ".join(f"{key}: {float(value):g}" for key, value in values.items())
    return "{" + items + "}"


def _hydra_string_dict(values: Mapping[str, str]) -> str:
    items = ", ".join(f"{key}: '{value}'" for key, value in values.items())
    return "{" + items + "}"


def _hydra_list_dict(values: Mapping[str, Sequence[str]]) -> str:
    items = ", ".join(
        f"{key}: {_hydra_list(file_paths)}" for key, file_paths in values.items()
    )
    return "{" + items + "}"


def _hydra_scalar(value: object) -> str:
    if value is None:
        return "null"
    return str(value)


def _hydra_string(value: str) -> str:
    escaped = value.replace("\\", "\\\\").replace("'", "\\'")
    return f"'{escaped}'"


def _rollout_multiturn_overrides(config: MOPDConfig) -> list[str]:
    rollout = config.rollout
    if not rollout.multi_turn_enable and rollout.multi_turn_tool_config_path is None:
        return []

    overrides = [
        f"actor_rollout_ref.rollout.multi_turn.enable={str(rollout.multi_turn_enable).lower()}",
        f"actor_rollout_ref.rollout.multi_turn.max_parallel_calls={rollout.multi_turn_max_parallel_calls}",
        f"actor_rollout_ref.rollout.multi_turn.max_tool_response_length={rollout.multi_turn_max_tool_response_length}",
        "actor_rollout_ref.rollout.multi_turn.tool_response_truncate_side="
        f"{rollout.multi_turn_tool_response_truncate_side}",
        f"actor_rollout_ref.rollout.multi_turn.format={rollout.multi_turn_format}",
        "actor_rollout_ref.rollout.multi_turn.tokenization_sanity_check_mode="
        f"{rollout.multi_turn_tokenization_sanity_check_mode}",
    ]
    if rollout.multi_turn_tool_config_path is not None:
        overrides.append(
            f"actor_rollout_ref.rollout.multi_turn.tool_config_path={rollout.multi_turn_tool_config_path}"
        )
    if rollout.multi_turn_max_assistant_turns is not None:
        overrides.append(
            f"actor_rollout_ref.rollout.multi_turn.max_assistant_turns={rollout.multi_turn_max_assistant_turns}"
        )
    if rollout.multi_turn_max_user_turns is not None:
        overrides.append(
            f"actor_rollout_ref.rollout.multi_turn.max_user_turns={rollout.multi_turn_max_user_turns}"
        )
    return overrides


def _worker_pool_overrides(prefix: str, pool: WorkerPoolPlacementConfig) -> list[str]:
    overrides = []
    if pool.process_on_nodes is not None:
        overrides.append(
            f"{prefix}.process_on_nodes={_hydra_int_list(pool.process_on_nodes)}"
        )
    if pool.n_gpus_per_node is not None:
        overrides.append(f"{prefix}.n_gpus_per_node={pool.n_gpus_per_node}")
    if pool.nnodes is not None:
        overrides.append(f"{prefix}.nnodes={pool.nnodes}")
    if pool.gpu_ids is not None:
        overrides.append(f"{prefix}.gpu_ids={_hydra_int_list(pool.gpu_ids)}")
    return overrides


def _worker_placement_overrides(config: MOPDConfig) -> list[str]:
    placement = config.worker_placement
    pool_overrides = [
        *_worker_pool_overrides(
            "+actor_rollout_ref.worker_placement.actor_rollout",
            placement.actor_rollout,
        ),
        *_worker_pool_overrides(
            "+actor_rollout_ref.worker_placement.ref_policy",
            placement.ref_policy,
        ),
    ]
    if not placement.separate_ref_policy and not pool_overrides:
        return []
    return [
        "+actor_rollout_ref.worker_placement.separate_ref_policy="
        f"{str(placement.separate_ref_policy).lower()}",
        *(
            ["+actor_rollout_ref.worker_placement.share_ref_policy_gpus=true"]
            if placement.share_ref_policy_gpus else []
        ),
        *pool_overrides,
    ]


def _region_dpo_overrides(config: MOPDConfig) -> list[str]:
    region = config.region_dpo
    if not region.enabled:
        return []
    overrides = [
        "+mopd_region_dpo.enabled=true",
        "+mopd_region_dpo.points_per_rollout=" f"{region.points_per_rollout}",
        "+mopd_region_dpo.branches_per_point=" f"{region.branches_per_point}",
        f"+mopd_region_dpo.max_new_tokens={region.max_new_tokens}",
        f"+mopd_region_dpo.min_reward_margin={region.min_reward_margin}",
        "+mopd_region_dpo.selection_strategy=" f"{region.selection_strategy}",
        f"+mopd_region_dpo.seed={region.seed}",
        "actor_rollout_ref.actor.policy_loss.region_dpo_enabled=true",
        "actor_rollout_ref.actor.policy_loss.region_dpo_beta=" f"{region.beta}",
        "actor_rollout_ref.actor.policy_loss.region_dpo_loss_weight="
        f"{region.loss_weight}",
    ]
    if region.control_token_ids:
        overrides.append(
            "+mopd_region_dpo.control_token_ids="
            f"{_hydra_int_list(region.control_token_ids)}"
        )
    if region.domain_control_token_ids:
        overrides.append(
            "+mopd_region_dpo.domain_control_token_ids="
            f"{_hydra_int_list_dict(region.domain_control_token_ids)}"
        )
    return overrides


def _audit_overrides(config: MOPDConfig) -> list[str]:
    audit = config.audit
    if not audit.enabled:
        return []

    return [
        f"+mopd_audit.enabled={str(audit.enabled).lower()}",
        f"+mopd_audit.output_dir={audit.output_dir}",
        f"+mopd_audit.domains={_hydra_list(audit.domains)}",
        f"+mopd_audit.tensorboard_prefix={audit.tensorboard_prefix}",
        f"+mopd_audit.tensorboard_layout={audit.tensorboard_layout}",
        f"+mopd_audit.tensorboard_prune_mode={audit.tensorboard_prune_mode}",
        f"+mopd_audit.loss_variance_signal={audit.loss_variance_signal}",
        f"+mopd_audit.max_samples_per_domain={_hydra_scalar(audit.max_samples_per_domain)}",
        f"+mopd_audit.high_variance_cv_threshold={audit.high_variance_cv_threshold}",
        f"+mopd_audit.log_sample_level={str(audit.log_sample_level).lower()}",
        f"+mopd_audit.log_sample_level_freq_steps={audit.log_sample_level_freq_steps}",
        f"+mopd_audit.response_level_enabled={str(audit.response_level_enabled).lower()}",
        f"+mopd_audit.response_level_freq_steps={audit.response_level_freq_steps}",
        f"+mopd_audit.response_level_compression={audit.response_level_compression}",
        "+mopd_audit.candidate_occurrence_log_enabled="
        f"{str(audit.candidate_occurrence_log_enabled).lower()}",
        "+mopd_audit.candidate_occurrence_log_freq_steps="
        f"{audit.candidate_occurrence_log_freq_steps}",
        "+mopd_audit.candidate_occurrence_reference_fraction="
        f"{audit.candidate_occurrence_reference_fraction}",
        "+mopd_audit.candidate_occurrence_log_compression="
        f"{audit.candidate_occurrence_log_compression}",
        f"+mopd_audit.log_validation_metrics={str(audit.log_validation_metrics).lower()}",
        f"+mopd_audit.log_validation_metrics_freq_steps={audit.log_validation_metrics_freq_steps}",
        f"+mopd_audit.tier2_window_size={audit.tier2_window_size}",
        f"+mopd_audit.calibration_bins={audit.calibration_bins}",
        f"+mopd_audit.full_gradient_enabled={str(audit.full_gradient_enabled).lower()}",
        f"+mopd_audit.full_gradient_freq_steps={audit.full_gradient_freq_steps}",
        f"+mopd_audit.full_grad_training_parity_freq_steps={audit.full_grad_training_parity_freq_steps}",
        "+mopd_audit.full_grad_training_parity_rel_l2_threshold="
        f"{audit.full_grad_training_parity_rel_l2_threshold}",
        "+mopd_audit.full_gradient_train_max_samples_per_domain="
        f"{_hydra_scalar(audit.full_gradient_train_max_samples_per_domain)}",
        f"+mopd_audit.full_gradient_micro_batch_size_per_gpu={audit.full_gradient_micro_batch_size_per_gpu}",
        f"+mopd_audit.full_gradient_storage_dtype={audit.full_gradient_storage_dtype}",
        "+mopd_audit.full_gradient_direct_recompute_enabled="
        f"{str(audit.full_gradient_direct_recompute_enabled).lower()}",
        "+mopd_audit.sequence_masked_target_enabled="
        f"{str(audit.sequence_masked_target_enabled).lower()}",
        "+mopd_audit.sequence_masked_target_use_as_primary="
        f"{str(audit.sequence_masked_target_use_as_primary).lower()}",
        "+mopd_audit.sequence_replay_skip_non_target_domains="
        f"{str(audit.sequence_replay_skip_non_target_domains).lower()}",
        "+mopd_audit.sequence_masked_target_closure_rel_l2_threshold="
        f"{audit.sequence_masked_target_closure_rel_l2_threshold}",
        f"+mopd_audit.sample_gradient_enabled={str(audit.sample_gradient_enabled).lower()}",
        f"+mopd_audit.sample_gradient_freq_steps={audit.sample_gradient_freq_steps}",
        f"+mopd_audit.sample_gradient_norm_enabled={str(audit.sample_gradient_norm_enabled).lower()}",
        f"+mopd_audit.sample_gradient_cos_enabled={str(audit.sample_gradient_cos_enabled).lower()}",
        f"+mopd_audit.sample_gradient_cos_freq_steps={audit.sample_gradient_cos_freq_steps}",
        "+mopd_audit.sample_gradient_backward_recompute_enabled="
        f"{str(audit.sample_gradient_backward_recompute_enabled).lower()}",
        "+mopd_audit.sample_gradient_backward_sync_enabled="
        f"{str(audit.sample_gradient_backward_sync_enabled).lower()}",
        f"+mopd_audit.sample_gradient_log_sample_level={str(audit.sample_gradient_log_sample_level).lower()}",
        "+mopd_audit.sample_gradient_log_sample_level_freq_steps="
        f"{audit.sample_gradient_log_sample_level_freq_steps}",
        f"+mopd_audit.full_gradient_offload_domain_gradients={str(audit.full_gradient_offload_domain_gradients).lower()}",
        f"+mopd_audit.token_gap_enabled={str(audit.token_gap_enabled).lower()}",
        f"+mopd_audit.token_gap_freq_steps={audit.token_gap_freq_steps}",
        f"+mopd_audit.token_gap_vocab_vector_enabled={str(audit.token_gap_vocab_vector_enabled).lower()}",
        f"+mopd_audit.token_gap_vocab_vector_freq_steps={audit.token_gap_vocab_vector_freq_steps}",
        f"+mopd_audit.token_gap_vocab_size={_hydra_scalar(audit.token_gap_vocab_size)}",
        "+mopd_audit.vocab_per_occurrence_mean_vector_enabled="
        f"{str(audit.vocab_per_occurrence_mean_vector_enabled).lower()}",
        "+mopd_audit.logp_vocab_per_occurrence_mean_vector_enabled="
        f"{_hydra_scalar(audit.logp_vocab_per_occurrence_mean_vector_enabled).lower()}",
        "+mopd_audit.logp_abs_vocab_per_occurrence_mean_vector_enabled="
        f"{_hydra_scalar(audit.logp_abs_vocab_per_occurrence_mean_vector_enabled).lower()}",
        "+mopd_audit.entropy_vocab_per_occurrence_mean_vector_enabled="
        f"{_hydra_scalar(audit.entropy_vocab_per_occurrence_mean_vector_enabled).lower()}",
        f"+mopd_audit.entropy_enabled={str(audit.entropy_enabled).lower()}",
        f"+mopd_audit.entropy_freq_steps={audit.entropy_freq_steps}",
        f"+mopd_audit.entropy_vocab_vector_enabled={str(audit.entropy_vocab_vector_enabled).lower()}",
        f"+mopd_audit.entropy_vocab_vector_freq_steps={audit.entropy_vocab_vector_freq_steps}",
        "+mopd_audit.topk_teacher_student_cross_entropy_vocab_enabled="
        f"{str(audit.topk_teacher_student_cross_entropy_vocab_enabled).lower()}",
        "+mopd_audit.topk_teacher_student_cross_entropy_vocab_freq_steps="
        f"{audit.topk_teacher_student_cross_entropy_vocab_freq_steps}",
        "+mopd_audit.topk_teacher_student_cross_entropy_k="
        f"{audit.topk_teacher_student_cross_entropy_k}",
        "+mopd_audit.topk_teacher_student_cross_entropy_include_tail="
        f"{str(audit.topk_teacher_student_cross_entropy_include_tail).lower()}",
        "+mopd_audit.topk_teacher_student_cross_entropy_temperature="
        f"{audit.topk_teacher_student_cross_entropy_temperature}",
        f"+mopd_audit.logp_vector_enabled={str(audit.logp_vector_enabled).lower()}",
        f"+mopd_audit.logp_vector_freq_steps={audit.logp_vector_freq_steps}",
        f"+mopd_audit.logp_abs_vector_enabled={str(audit.logp_abs_vector_enabled).lower()}",
        f"+mopd_audit.logp_abs_vector_freq_steps={audit.logp_abs_vector_freq_steps}",
        f"+mopd_audit.token_gradient_enabled={str(audit.token_gradient_enabled).lower()}",
        f"+mopd_audit.token_gradient_freq_steps={audit.token_gradient_freq_steps}",
        f"+mopd_audit.token_gradient_tail_enabled="
        f"{str(audit.token_gradient_tail_enabled).lower()}",
        "+mopd_audit.token_gradient_tail_fraction="
        f"{audit.token_gradient_tail_fraction}",
        "+mopd_audit.token_gradient_tail_min_tokens="
        f"{audit.token_gradient_tail_min_tokens}",
        f"+mopd_audit.token_gradient_gap_selection_enabled="
        f"{str(audit.token_gradient_gap_selection_enabled).lower()}",
        f"+mopd_audit.token_gradient_gap_abs_selection_enabled="
        f"{str(audit.token_gradient_gap_abs_selection_enabled).lower()}",
        f"+mopd_audit.token_gradient_loss_abs_selection_enabled="
        f"{str(audit.token_gradient_loss_abs_selection_enabled).lower()}",
        "+mopd_audit.token_gradient_top_k="
        f"{'null' if audit.token_gradient_top_k is None else audit.token_gradient_top_k}",
        f"+mopd_audit.token_gradient_top_p_enabled="
        f"{str(audit.token_gradient_top_p_enabled).lower()}",
        f"+mopd_audit.token_gradient_top_p={audit.token_gradient_top_p}",
        "+mopd_audit.token_gradient_log_tokens_jsonl_enabled="
        f"{str(audit.token_gradient_log_tokens_jsonl_enabled).lower()}",
        f"+mopd_audit.token_gradient_strict_grad_restore="
        f"{str(audit.token_gradient_strict_grad_restore).lower()}",
        "+mopd_audit.token_gradient_backward_recompute_enabled="
        f"{str(audit.token_gradient_backward_recompute_enabled).lower()}",
        "+mopd_audit.token_gradient_backward_sync_enabled="
        f"{str(audit.token_gradient_backward_sync_enabled).lower()}",
        "+mopd_audit.dynamic_domain_loss_weighting_enabled="
        f"{str(audit.dynamic_domain_loss_weighting_enabled).lower()}",
        "+mopd_audit.dynamic_domain_loss_weighting_freq_steps="
        f"{audit.dynamic_domain_loss_weighting_freq_steps}",
        "+mopd_audit.dynamic_domain_loss_weighting_signal_source="
        f"{audit.dynamic_domain_loss_weighting_signal_source}",
        "+mopd_audit.dynamic_domain_loss_weighting_ema_beta="
        f"{audit.dynamic_domain_loss_weighting_ema_beta}",
        "+mopd_audit.dynamic_domain_loss_weighting_weight_ema_beta="
        f"{audit.dynamic_domain_loss_weighting_weight_ema_beta}",
        "+mopd_audit.dynamic_domain_loss_weighting_alpha="
        f"{audit.dynamic_domain_loss_weighting_alpha}",
        "+mopd_audit.dynamic_domain_loss_weighting_min="
        f"{audit.dynamic_domain_loss_weighting_min}",
        "+mopd_audit.dynamic_domain_loss_weighting_max="
        f"{audit.dynamic_domain_loss_weighting_max}",
        "+mopd_audit.control_token_loss_weighting_enabled="
        f"{str(audit.control_token_loss_weighting_enabled).lower()}",
        "+mopd_audit.control_token_loss_weight=" f"{audit.control_token_loss_weight}",
        "+mopd_audit.control_token_other_weight=" f"{audit.control_token_other_weight}",
        f"+mopd_audit.answer_state_scope='{audit.answer_state_scope}'",
        f"+mopd_audit.answer_state_rule={audit.answer_state_rule}",
        "+mopd_audit.domain_answer_state_brake_token_ids="
        f"{_hydra_int_list_dict(audit.domain_answer_state_brake_token_ids)}",
        f"+mopd_audit.answer_state_code_candidates={audit.answer_state_code_candidates}",
        f"+mopd_audit.answer_state_stop_token_id={audit.answer_state_stop_token_id}",
        f"+mopd_audit.answer_state_reward_workers={audit.answer_state_reward_workers}",
        f"+mopd_audit.answer_state_batch_timeout_seconds={audit.answer_state_batch_timeout_seconds}",
        f"+mopd_audit.brake_window_enabled={str(audit.brake_window_enabled).lower()}",
        "+mopd_audit.domain_brake_window_anchor_token_ids="
        f"{_hydra_int_list_dict(audit.domain_brake_window_anchor_token_ids)}",
        f"+mopd_audit.brake_window_length={audit.brake_window_length}",
        "+mopd_audit.brake_window_weight="
        f"{audit.brake_window_weight if audit.brake_window_weight is not None else audit.control_token_loss_weight}",
        f"+mopd_audit.brake_window_prose_only={str(audit.brake_window_prose_only).lower()}",
        f"+mopd_audit.brake_window_fence_token_ids={_hydra_int_list(audit.brake_window_fence_token_ids)}",
        f"+mopd_audit.adaptive_control_weight_enabled={str(audit.adaptive_control_weight_enabled).lower()}",
        f"+mopd_audit.adaptive_control_weight_min={audit.adaptive_control_weight_min}",
        f"+mopd_audit.adaptive_control_weight_max={audit.adaptive_control_weight_max}",
        f"+mopd_audit.brake_monitor_enabled={str(audit.brake_monitor_enabled).lower()}",
        f"+mopd_audit.gated_window_enabled={str(audit.gated_window_enabled).lower()}",
        f"+mopd_audit.gated_window_selection={audit.gated_window_selection}",
        f"+mopd_audit.gated_window_side={audit.gated_window_side}",
        "+mopd_audit.domain_gated_window_anchor_token_ids="
        f"{_hydra_int_list_dict(audit.domain_gated_window_anchor_token_ids)}",
        "+mopd_audit.domain_gated_window_push_token_ids="
        f"{_hydra_int_list_dict(audit.domain_gated_window_push_token_ids)}",
        f"+mopd_audit.domain_gated_window_tau={_hydra_float_dict(audit.domain_gated_window_tau)}",
        f"+mopd_audit.gated_window_radius={audit.gated_window_radius}",
        f"+mopd_audit.gated_window_weight={audit.gated_window_weight}",
        f"+mopd_audit.gated_window_random_seed={audit.gated_window_random_seed}",
        "+mopd_audit.control_token_ids=" f"{_hydra_int_list(audit.control_token_ids)}",
        "+mopd_audit.domain_control_token_ids="
        f"{_hydra_int_list_dict(audit.domain_control_token_ids)}",
        "+mopd_audit.control_token_candidate_ids="
        f"{_hydra_int_list(audit.control_token_candidate_ids)}",
        "+mopd_audit.domain_control_token_candidate_ids="
        f"{_hydra_int_list_dict(audit.domain_control_token_candidate_ids)}",
        "+mopd_audit.domain_control_token_candidate_groups="
        f"{_hydra_nested_int_list_dict(audit.domain_control_token_candidate_groups)}",
        "+mopd_audit.control_token_online_candidate_scope="
        f"{audit.control_token_online_candidate_scope}",
        "+mopd_audit.control_token_online_candidate_vocab_size="
        f"{_hydra_scalar(audit.control_token_online_candidate_vocab_size)}",
        "+mopd_audit.control_token_normalize_per_domain="
        f"{str(audit.control_token_normalize_per_domain).lower()}",
        "+mopd_audit.control_token_online_selection_enabled="
        f"{str(audit.control_token_online_selection_enabled).lower()}",
        "+mopd_audit.control_token_online_audit_interval_steps="
        f"{audit.control_token_online_audit_interval_steps}",
        "+mopd_audit.control_token_online_window_steps="
        f"{audit.control_token_online_window_steps}",
        "+mopd_audit."
        "control_token_online_min_mean_occurrences_per_step="
        f"{audit.control_token_online_min_mean_occurrences_per_step}",
        "+mopd_audit.control_token_online_strict_occurrence_gate="
        f"{str(audit.control_token_online_strict_occurrence_gate).lower()}",
        "+mopd_audit.control_token_online_top_k=" f"{audit.control_token_online_top_k}",
        "+mopd_audit.control_token_online_top_k_per_group="
        f"{_hydra_scalar(audit.control_token_online_top_k_per_group)}",
        "+mopd_audit.control_token_online_budget_mode="
        f"{audit.control_token_online_budget_mode}",
        "+mopd_audit.control_token_online_top_p=" f"{audit.control_token_online_top_p}",
        "+mopd_audit.control_token_online_top_p_by_domain="
        f"{_hydra_float_dict(audit.control_token_online_top_p_by_domain)}",
        "+mopd_audit.control_token_online_selection_mode="
        f"{audit.control_token_online_selection_mode}",
        "+mopd_audit.control_token_online_weight_mode="
        f"{audit.control_token_online_weight_mode}",
        "+mopd_audit.control_token_online_selection_mode_by_domain="
        f"{_hydra_string_dict(audit.control_token_online_selection_mode_by_domain)}",
        "+mopd_audit.control_token_online_weight_mode_by_domain="
        f"{_hydra_string_dict(audit.control_token_online_weight_mode_by_domain)}",
        "+mopd_audit.control_token_loss_ratio_alpha="
        f"{audit.control_token_loss_ratio_alpha}",
        "+mopd_audit.control_token_online_selection_unit="
        f"{audit.control_token_online_selection_unit}",
        "+mopd_audit.control_token_online_selection_timing="
        f"{audit.control_token_online_selection_timing}",
        "+mopd_audit.control_token_tail_top_p=" f"{audit.control_token_tail_top_p}",
        "+mopd_audit.control_token_tail_top_p_by_domain="
        f"{_hydra_float_dict(audit.control_token_tail_top_p_by_domain)}",
        "+mopd_audit.control_token_tail_weight=" f"{audit.control_token_tail_weight}",
        "+mopd_audit.control_token_tail_selection_mode="
        f"{audit.control_token_tail_selection_mode}",
        "+mopd_audit.token_taxonomy_version="
        f"{_hydra_string(audit.token_taxonomy_version)}",
        "+mopd_audit.token_taxonomy_artifact_sha256="
        f"{_hydra_string(audit.token_taxonomy_artifact_sha256)}",
        "+mopd_audit.structure_token_loss_weighting_enabled="
        f"{str(audit.structure_token_loss_weighting_enabled).lower()}",
        "+mopd_audit.structure_token_loss_weight="
        f"{audit.structure_token_loss_weight}",
        "+mopd_audit.structure_token_position_profile="
        f"{_hydra_string(audit.structure_token_position_profile)}",
        "+mopd_audit.versioned_cs_selection_mode_by_domain="
        f"{_hydra_string_dict(audit.versioned_cs_selection_mode_by_domain)}",
        "+mopd_audit.code_cs_position_gate_enabled="
        f"{_hydra_scalar(audit.code_cs_position_gate_enabled).lower()}",
        "+mopd_audit.domain_structure_token_ids="
        f"{_hydra_int_list_dict(audit.domain_structure_token_ids)}",
        "+mopd_audit.control_token_adaptive_neighborhood_enabled="
        f"{str(audit.control_token_adaptive_neighborhood_enabled).lower()}",
        "+mopd_audit.control_token_adaptive_neighborhood_max_distance="
        f"{audit.control_token_adaptive_neighborhood_max_distance}",
        "+mopd_audit.control_token_adaptive_neighborhood_epsilon="
        f"{audit.control_token_adaptive_neighborhood_epsilon}",
        "+mopd_audit.control_token_adaptive_neighborhood_relative_loss_clip_max="
        f"{audit.control_token_adaptive_neighborhood_relative_loss_clip_max}",
        "+mopd_audit.control_token_adaptive_neighborhood_relative_loss_threshold="
        f"{audit.control_token_adaptive_neighborhood_relative_loss_threshold}",
        "+mopd_audit.control_token_adaptive_neighborhood_strict_threshold="
        f"{str(audit.control_token_adaptive_neighborhood_strict_threshold).lower()}",
        "+mopd_audit.control_token_adaptive_neighborhood_min_far_tokens="
        f"{audit.control_token_adaptive_neighborhood_min_far_tokens}",
        "+mopd_audit.control_token_phase_gate_enabled="
        f"{str(audit.control_token_phase_gate_enabled).lower()}",
        "+mopd_audit.control_token_span_weighting_enabled="
        f"{str(audit.control_token_span_weighting_enabled).lower()}",
        "+mopd_audit.control_token_phase_gate_window_steps="
        f"{audit.control_token_phase_gate_window_steps}",
        "+mopd_audit.control_token_phase_gate_ema_beta="
        f"{audit.control_token_phase_gate_ema_beta}",
        "+mopd_audit.control_token_phase_gate_temperature="
        f"{audit.control_token_phase_gate_temperature}",
        "+mopd_audit.control_token_phase_gate_initial="
        f"{audit.control_token_phase_gate_initial}",
        "+mopd_audit.control_token_span_length=" f"{audit.control_token_span_length}",
        "+mopd_audit.control_token_span_decay_tau="
        f"{audit.control_token_span_decay_tau}",
        "+mopd_audit.control_token_speed_weighting_enabled="
        f"{str(audit.control_token_speed_weighting_enabled).lower()}",
        "+mopd_audit.control_token_speed_window_steps="
        f"{audit.control_token_speed_window_steps}",
        "+mopd_audit.control_token_speed_ema_beta="
        f"{audit.control_token_speed_ema_beta}",
        "+mopd_audit.control_token_speed_update_interval_steps="
        f"{audit.control_token_speed_update_interval_steps}",
        "+mopd_audit.control_token_speed_initial_weight="
        f"{audit.control_token_speed_initial_weight}",
        "+mopd_audit.control_token_speed_min_occurrences="
        f"{audit.control_token_speed_min_occurrences}",
        "+mopd_audit.control_token_speed_weight_knots="
        f"{_hydra_float_pair_list(audit.control_token_speed_weight_knots)}",
        "+mopd_audit.all_domain_shared_token_loss_weighting_enabled="
        f"{str(audit.all_domain_shared_token_loss_weighting_enabled).lower()}",
        "+mopd_audit.all_domain_shared_token_loss_weight="
        f"{audit.all_domain_shared_token_loss_weight}",
        "+mopd_audit.all_domain_shared_token_selection_mode="
        f"{audit.all_domain_shared_token_selection_mode}",
        "+mopd_audit.all_domain_shared_token_top_k="
        f"{'null' if audit.all_domain_shared_token_top_k is None else audit.all_domain_shared_token_top_k}",
    ]


def _paper_eval_overrides(config: MOPDConfig) -> list[str]:
    paper_eval = config.paper_eval
    if not paper_eval.enabled:
        return []

    return [
        f"+paper_eval.enabled={str(paper_eval.enabled).lower()}",
        f"+paper_eval.script_path={_hydra_scalar(paper_eval.script_path)}",
        f"+paper_eval.model_path={_hydra_scalar(paper_eval.model_path)}",
        f"+paper_eval.output_dir={paper_eval.output_dir}",
        f"+paper_eval.datasets={_hydra_list(paper_eval.datasets)}",
        f"+paper_eval.run_on_initial_validation={str(paper_eval.run_on_initial_validation).lower()}",
        f"+paper_eval.evaluate_current_checkpoint={str(paper_eval.evaluate_current_checkpoint).lower()}",
        f"+paper_eval.fail_on_error={str(paper_eval.fail_on_error).lower()}",
        f"+paper_eval.timeout_seconds={paper_eval.timeout_seconds}",
    ]


def _domain_budgeting_overrides(config: MOPDConfig) -> list[str]:
    budgeting = config.domain_budgeting
    if not budgeting.enabled:
        return []
    return [
        "+mopd_domain_budgeting.enabled=true",
        f"+mopd_domain_budgeting.domains={_hydra_list(budgeting.domains)}",
        "+mopd_domain_budgeting.domain_priors="
        f"{_hydra_float_dict(budgeting.domain_priors)}",
        "+mopd_domain_budgeting.teacher_scores="
        f"{_hydra_float_dict(budgeting.teacher_scores)}",
        "+mopd_domain_budgeting.teacher_scores_calibrated="
        f"{str(budgeting.teacher_scores_calibrated).lower()}",
        "+mopd_domain_budgeting.validation_metric_keys="
        f"{_hydra_list_dict(budgeting.validation_metric_keys)}",
        "+mopd_domain_budgeting.validation_reducer=" f"{budgeting.validation_reducer}",
        f"+mopd_domain_budgeting.gap_ema_beta={budgeting.gap_ema_beta}",
        f"+mopd_domain_budgeting.gap_alpha={budgeting.gap_alpha}",
        f"+mopd_domain_budgeting.gap_epsilon={budgeting.gap_epsilon}",
        "+mopd_domain_budgeting.gap_normalization_floor="
        f"{budgeting.gap_normalization_floor}",
        "+mopd_domain_budgeting.max_normalized_gap=" f"{budgeting.max_normalized_gap}",
        f"+mopd_domain_budgeting.exploration_mass={budgeting.exploration_mass}",
        "+mopd_domain_budgeting.variance_log_ema_beta="
        f"{budgeting.variance_log_ema_beta}",
        f"+mopd_domain_budgeting.variance_epsilon={budgeting.variance_epsilon}",
        "+mopd_domain_budgeting.variance_min_samples="
        f"{budgeting.variance_min_samples}",
        "+mopd_domain_budgeting.variance_update_freq_steps="
        f"{budgeting.variance_update_freq_steps}",
        "+mopd_domain_budgeting.min_samples_per_domain="
        f"{budgeting.min_samples_per_domain}",
        "+mopd_domain_budgeting.min_sampling_probability="
        f"{budgeting.min_sampling_probability}",
        f"+mopd_domain_budgeting.output_dir={budgeting.output_dir}",
    ]


def build_overrides(config: MOPDConfig) -> list[str]:
    data = config.data
    model = config.model
    actor = config.actor
    rollout = config.rollout
    rollout_correction = config.rollout_correction
    trainer = config.trainer
    ray_init = config.ray_kwargs.ray_init

    ray_overrides = []
    if ray_init.include_dashboard is not None:
        ray_overrides.append(
            f"+ray_kwargs.ray_init.include_dashboard={_bool(ray_init.include_dashboard)}"
        )
    if ray_init.num_cpus is not None:
        ray_overrides.append(f"ray_kwargs.ray_init.num_cpus={ray_init.num_cpus}")

    vllm_engine_overrides = []
    if rollout.num_gpu_blocks_override is not None:
        vllm_engine_overrides.append(
            "+actor_rollout_ref.rollout.engine_kwargs.vllm.num_gpu_blocks_override="
            f"{rollout.num_gpu_blocks_override}"
        )
    if rollout.max_model_len is not None:
        vllm_engine_overrides.append(
            f"actor_rollout_ref.rollout.max_model_len={rollout.max_model_len}"
        )

    domain_sampling_overrides = []
    if data.domain_train_files:
        domain_sampling_overrides.append(
            f"+data.domain_train_files={_hydra_list_dict(data.domain_train_files)}"
        )
        domain_sampling_overrides.append(
            f"+data.domain_sampling_replacement={str(data.domain_sampling_replacement).lower()}"
        )
    if data.domain_sampling_weights:
        domain_sampling_overrides.append(
            f"+data.domain_sampling_weights={_hydra_float_dict(data.domain_sampling_weights)}"
        )
    if data.dataloader_num_workers is not None:
        domain_sampling_overrides.append(
            f"data.dataloader_num_workers={data.dataloader_num_workers}"
        )

    eopd_overrides = []
    if actor.distill_loss_builder.strip().lower() in {
        "eopd",
        "entropy_aware",
        "entropy_aware_opd",
    }:
        eopd_overrides = [
            "actor_rollout_ref.actor.policy_loss.eopd_entropy_threshold="
            f"{actor.eopd_entropy_threshold}",
            "actor_rollout_ref.actor.policy_loss.eopd_forward_kl_weight="
            f"{actor.eopd_forward_kl_weight}",
            "actor_rollout_ref.actor.policy_loss.eopd_topk_k=" f"{actor.eopd_topk_k}",
        ]

    model_overrides = [f"actor_rollout_ref.model.path={model.student_path}"]
    gopd_reference_path = (
        model.gopd_reference_path
        if model.gopd_reference_path is not None
        else model.student_base_path
    )
    if gopd_reference_path is not None:
        model_overrides.append(
            f"+actor_rollout_ref.model.base_model_path={gopd_reference_path}"
        )
    model_overrides.append(
        f"+actor_rollout_ref.ref.model.path={model.primary_teacher_path}"
    )
    model_overrides.append(
        f"+actor_rollout_ref.ref.model.teacher_model_device={model.teacher_model_device}"
    )
    use_domain_teacher_paths = any(
        domain not in {"math", "code"} for domain in model.domain_teacher_paths
    )
    if use_domain_teacher_paths:
        model_overrides.append(
            f"+actor_rollout_ref.ref.model.teacher_paths={_hydra_string_dict(model.domain_teacher_paths)}"
        )
    elif model.secondary_teacher_path is not None:
        model_overrides.append(
            f"+actor_rollout_ref.ref.model.base_model_path={model.secondary_teacher_path}"
        )

    huggingface_checkpoint = config.huggingface_checkpoint
    huggingface_env_file = (
        huggingface_checkpoint.env_file
        if huggingface_checkpoint.env_file is not None
        else config.runtime.env_file
    )
    overrides = [
        "algorithm.adv_estimator=grpo",
        "algorithm.rollout_correction.rollout_is="
        f"{_hydra_scalar(rollout_correction.rollout_is)}",
        f"algorithm.rollout_correction.rollout_is_threshold={rollout_correction.rollout_is_threshold}",
        f"algorithm.rollout_correction.rollout_rs={_hydra_scalar(rollout_correction.rollout_rs)}",
        f"algorithm.rollout_correction.bypass_mode={str(rollout_correction.bypass_mode).lower()}",
        f"actor_rollout_ref.rollout.calculate_log_probs={_bool(rollout.calculate_log_probs)}",
        f"data.train_files={_hydra_list(data.train_files)}",
        f"data.val_files={_hydra_list(data.val_files)}",
        f"data.train_batch_size={data.train_batch_size}",
        f"data.val_batch_size={_hydra_scalar(data.val_batch_size)}",
        f"data.max_prompt_length={data.max_prompt_length}",
        f"data.max_response_length={data.max_response_length}",
        f"data.filter_overlong_prompts={_bool(data.filter_overlong_prompts)}",
        f"+data.load_parquet_direct={_bool(data.load_parquet_direct)}",
        f"data.truncation={data.truncation}",
        f"data.shuffle={_bool(data.shuffle)}",
        f"data.validation_shuffle={_bool(data.validation_shuffle)}",
        f"data.seed={data.seed}",
        f"data.return_raw_chat={_bool(data.return_raw_chat)}",
        f"+data.apply_chat_template_kwargs.enable_thinking={_bool(data.enable_thinking)}",
        f"+data.need_tools_kwargs={_bool(data.need_tools_kwargs)}",
        *model_overrides,
        f"actor_rollout_ref.actor.optim.lr={actor.learning_rate}",
        "actor_rollout_ref.actor.optim.lr_scheduler_type=" f"{actor.lr_scheduler_type}",
        f"actor_rollout_ref.actor.optim.lr_warmup_steps_ratio={actor.lr_warmup_steps_ratio}",
        f"actor_rollout_ref.model.use_remove_padding={_bool(model.use_remove_padding)}",
        f"actor_rollout_ref.actor.policy_loss.only_reverse_kl_advantages={_bool(actor.only_reverse_kl_advantages)}",
        f"actor_rollout_ref.actor.policy_loss.lambda_vals={actor.lambda_vals}",
        f"actor_rollout_ref.actor.policy_loss.multi_teacher_distill={str(actor.multi_teacher_distill).lower()}",
        f"actor_rollout_ref.actor.policy_loss.distill_loss_builder={actor.distill_loss_builder}",
        f"actor_rollout_ref.actor.policy_loss.distill_mode={actor.distill_mode}",
        f"actor_rollout_ref.actor.policy_loss.token_baseline_method={actor.token_baseline_method}",
        "actor_rollout_ref.actor.policy_loss.token_baseline_retention_ratio="
        f"{actor.token_baseline_retention_ratio}",
        "actor_rollout_ref.actor.policy_loss.token_baseline_selection_mode="
        f"{actor.token_baseline_selection_mode}",
        "actor_rollout_ref.actor.policy_loss.token_baseline_normalize_weights="
        f"{_bool(actor.token_baseline_normalize_weights)}",
        "actor_rollout_ref.actor.policy_loss.fire_opd_teacher_confidence_alpha="
        f"{actor.fire_opd_teacher_confidence_alpha}",
        "actor_rollout_ref.actor.policy_loss.fire_opd_student_confusion_beta="
        f"{actor.fire_opd_student_confusion_beta}",
        "actor_rollout_ref.actor.policy_loss.fire_opd_trajectory_drop_ratio="
        f"{actor.fire_opd_trajectory_drop_ratio}",
        "actor_rollout_ref.actor.policy_loss.fire_opd_filter_trajectories="
        f"{str(actor.fire_opd_filter_trajectories).lower()}",
        "actor_rollout_ref.actor.policy_loss.tip_native_retention_ratio="
        f"{actor.tip_native_retention_ratio}",
        "actor_rollout_ref.actor.policy_loss.tip_native_entropy_clip_quantile="
        f"{actor.tip_native_entropy_clip_quantile}",
        "actor_rollout_ref.actor.policy_loss.tip_native_chunk_size="
        f"{actor.tip_native_chunk_size}",
        "actor_rollout_ref.actor.policy_loss.tip_native_temperature="
        f"{actor.tip_native_temperature}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_enabled={str(actor.topk_distill_enabled).lower()}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_kl_direction={actor.topk_distill_kl_direction}",
        "++actor_rollout_ref.actor.policy_loss.topk_distill_loss_by_domain="
        + "{" + ",".join(
            f"{domain}:{_hydra_string_dict(categories)}"
            for domain, categories in actor.topk_distill_loss_by_domain.items()
        ) + "}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_k={actor.topk_distill_k}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_support_source={actor.topk_distill_support_source}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_tail_bucket={str(actor.topk_distill_tail_bucket).lower()}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_temperature={actor.topk_distill_temperature}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_loss_weight={actor.topk_distill_loss_weight}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_logprob_chunk_size={actor.topk_distill_logprob_chunk_size}",
        f"actor_rollout_ref.actor.policy_loss.topk_distill_logprob_mode={actor.topk_distill_logprob_mode}",
        "actor_rollout_ref.actor.policy_loss.teacher_prefix_enabled="
        f"{str(actor.teacher_prefix_enabled or rollout.teacher_prefix_sampling_enabled).lower()}",
        f"actor_rollout_ref.actor.policy_loss.teacher_prefix_loss_region={actor.teacher_prefix_loss_region}",
        f"actor_rollout_ref.actor.policy_loss.teacher_prefix_forward_kl_weight={actor.teacher_prefix_forward_kl_weight}",
        f"actor_rollout_ref.actor.ppo_mini_batch_size={actor.ppo_mini_batch_size}",
        f"actor_rollout_ref.actor.ppo_micro_batch_size_per_gpu={actor.ppo_micro_batch_size_per_gpu}",
        f"actor_rollout_ref.actor.ppo_epochs={actor.ppo_epochs}",
        f"actor_rollout_ref.actor.use_dynamic_bsz={_bool(actor.use_dynamic_bsz)}",
        f"actor_rollout_ref.actor.use_kl_loss={_bool(actor.use_kl_loss)}",
        f"actor_rollout_ref.actor.kl_loss_coef={actor.kl_loss_coef}",
        f"actor_rollout_ref.actor.kl_loss_type={actor.kl_loss_type}",
        f"actor_rollout_ref.actor.entropy_coeff={actor.entropy_coeff}",
        f"actor_rollout_ref.actor.ppo_max_token_len_per_gpu={actor.ppo_max_token_len_per_gpu}",
        f"actor_rollout_ref.actor.loss_agg_mode={actor.loss_agg_mode}",
        f"actor_rollout_ref.model.enable_gradient_checkpointing={_bool(actor.gradient_checkpointing)}",
        "+actor_rollout_ref.model.override_config.attn_implementation="
        f"{model.attn_implementation}",
        f"actor_rollout_ref.actor.fsdp_config.param_offload={_bool(actor.param_offload)}",
        f"actor_rollout_ref.actor.fsdp_config.optimizer_offload={_bool(actor.optimizer_offload)}",
        "actor_rollout_ref.actor.fsdp_config.model_dtype=bfloat16",
        *(
            [f"actor_rollout_ref.actor.fsdp_config.fsdp_size={actor.fsdp_size}"]
            if actor.fsdp_size is not None
            else []
        ),
        f"actor_rollout_ref.rollout.log_prob_micro_batch_size_per_gpu={rollout.log_prob_micro_batch_size_per_gpu}",
        f"actor_rollout_ref.rollout.tensor_model_parallel_size={rollout.tensor_model_parallel_size}",
        f"actor_rollout_ref.rollout.name={rollout.name}",
        f"actor_rollout_ref.rollout.mode={rollout.mode}",
        f"actor_rollout_ref.rollout.gpu_memory_utilization={rollout.gpu_memory_utilization}",
        f"actor_rollout_ref.rollout.enforce_eager={_bool(rollout.enforce_eager)}",
        f"actor_rollout_ref.rollout.enable_chunked_prefill={_bool(rollout.enable_chunked_prefill)}",
        f"actor_rollout_ref.rollout.n={rollout.n}",
        f"actor_rollout_ref.rollout.max_num_batched_tokens={rollout.max_num_batched_tokens}",
        f"actor_rollout_ref.rollout.max_num_seqs={rollout.max_num_seqs}",
        f"actor_rollout_ref.rollout.seed={rollout.seed}",
        f"actor_rollout_ref.rollout.do_sample={_bool(rollout.do_sample)}",
        f"actor_rollout_ref.rollout.temperature={rollout.temperature}",
        f"actor_rollout_ref.rollout.top_p={rollout.top_p}",
        f"actor_rollout_ref.rollout.teacher_prefix_sampling_enabled={_bool(rollout.teacher_prefix_sampling_enabled)}",
        f"actor_rollout_ref.rollout.teacher_prefix_length={rollout.teacher_prefix_length}",
        f"actor_rollout_ref.rollout.teacher_prefix_dataset_key={rollout.teacher_prefix_dataset_key}",
        f"actor_rollout_ref.rollout.val_kwargs.do_sample={_bool(rollout.val_do_sample)}",
        f"actor_rollout_ref.rollout.val_kwargs.temperature={rollout.val_temperature}",
        f"actor_rollout_ref.rollout.val_kwargs.top_p={rollout.val_top_p}",
        f"actor_rollout_ref.rollout.val_kwargs.n={rollout.val_n}",
        "actor_rollout_ref.ref.log_prob_micro_batch_size_per_gpu=1",
        *teacher_performance_overrides(config.teacher_performance),
        "actor_rollout_ref.ref.fsdp_config.param_offload=True",
        "actor_rollout_ref.ref.fsdp_config.model_dtype=bfloat16",
        "algorithm.use_kl_in_reward=False",
        "reward_model.reward_manager=naive",
        f"reward_model.launch_reward_fn_async={_bool(trainer.launch_reward_fn_async)}",
        f"+trainer.seed={trainer.seed}",
        f"trainer.critic_warmup={trainer.critic_warmup}",
        f"trainer.val_before_train={_bool(trainer.val_before_train)}",
        f"trainer.logger={trainer.logger}",
        f"trainer.log_val_generations={trainer.log_val_generations}",
        f"trainer.project_name={trainer.project_name}",
        f"trainer.experiment_name={trainer.experiment_name}",
        f"trainer.n_gpus_per_node={trainer.n_gpus_per_node}",
        f"trainer.nnodes={trainer.nnodes}",
        f"trainer.save_freq={trainer.save_freq}",
        f"trainer.default_local_dir={trainer.default_local_dir}",
        f"trainer.test_freq={trainer.test_freq}",
        f"trainer.total_epochs={trainer.total_epochs}",
        f"trainer.total_training_steps={_hydra_scalar(trainer.total_training_steps)}",
        f"trainer.max_actor_ckpt_to_keep={_hydra_scalar(trainer.max_actor_ckpt_to_keep)}",
        f"trainer.max_critic_ckpt_to_keep={_hydra_scalar(trainer.max_critic_ckpt_to_keep)}",
        "trainer.huggingface_checkpoint.enabled="
        f"{_bool(huggingface_checkpoint.enabled)}",
        "trainer.huggingface_checkpoint.steps="
        f"{_hydra_int_list(huggingface_checkpoint.steps)}",
        "trainer.huggingface_checkpoint.repo_id="
        + (
            "null"
            if huggingface_checkpoint.repo_id is None
            else _hydra_string(huggingface_checkpoint.repo_id)
        ),
        "trainer.huggingface_checkpoint.private="
        f"{_bool(huggingface_checkpoint.private)}",
        "trainer.huggingface_checkpoint.path_prefix="
        f"{_hydra_string(huggingface_checkpoint.path_prefix)}",
        "trainer.huggingface_checkpoint.token_env_var="
        f"{_hydra_string(huggingface_checkpoint.token_env_var)}",
        "trainer.huggingface_checkpoint.env_file="
        + (
            "null"
            if huggingface_env_file is None
            else _hydra_string(huggingface_env_file)
        ),
    ]
    overrides.extend(ray_overrides)
    overrides.extend(vllm_engine_overrides)
    overrides.extend(domain_sampling_overrides)
    overrides.extend(eopd_overrides)
    overrides.extend(_rollout_multiturn_overrides(config))
    overrides.extend(_worker_placement_overrides(config))
    overrides.extend(_region_dpo_overrides(config))
    overrides.extend(_audit_overrides(config))
    overrides.extend(_domain_budgeting_overrides(config))
    overrides.extend(_paper_eval_overrides(config))
    overrides.extend(config.extra_overrides)
    return overrides


def build_command(
    config: MOPDConfig, extra_args: Sequence[str] | None = None
) -> list[str]:
    # Keep machine-specific interpreter paths out of YAML configs.  Launchers
    # can override the current interpreter through the shared PYTHON variable.
    python_bin = os.environ.get("PYTHON") or sys.executable
    command = [python_bin, "-m", config.runtime.verl_module]
    command.extend(build_overrides(config))
    command.extend(extra_args or [])
    return command


def format_command(command: Sequence[str]) -> str:
    return " ".join(shlex.quote(part) for part in command)


def _valid_env_key(key: str) -> bool:
    if not key or key[0].isdigit():
        return False
    return all(char == "_" or char.isalnum() for char in key)


def _read_env_file(path: str | None) -> dict[str, str]:
    if not path:
        return {}

    env_path = Path(path).expanduser()
    if not env_path.is_absolute():
        env_path = Path.cwd() / env_path
    if not env_path.exists():
        return {}

    values: dict[str, str] = {}
    for line_number, raw_line in enumerate(
        env_path.read_text(encoding="utf-8").splitlines(), start=1
    ):
        line = raw_line.strip()
        if not line or line.startswith("#"):
            continue
        if line.startswith("export "):
            line = line[len("export ") :].strip()
        if "=" not in line:
            raise ValueError(
                f"Invalid env file line {line_number} in {env_path}: expected KEY=value."
            )

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip()
        if not _valid_env_key(key):
            raise ValueError(
                f"Invalid env key {key!r} on line {line_number} in {env_path}."
            )
        if len(value) >= 2 and value[0] == value[-1] and value[0] in {"'", '"'}:
            value = value[1:-1]
        values[key] = value
    return values


def run_command(command: Sequence[str], config: MOPDConfig) -> int:
    env = os.environ.copy()
    shell_env = set(env)
    for key, value in _read_env_file(config.runtime.env_file).items():
        env.setdefault(key, value)
    env.setdefault("PYTHONUNBUFFERED", "1")
    env.setdefault("PYTHONINTMAXSTRDIGITS", "0")
    env[GLOBAL_SEED_ENV] = str(config.trainer.seed)
    env[PYTHON_HASH_SEED_ENV] = str(config.trainer.seed)
    explicit_wandb_run = config.runtime.wandb_run_id is not None
    if config.runtime.wandb_entity is not None and (
        explicit_wandb_run or "WANDB_ENTITY" not in shell_env
    ):
        env["WANDB_ENTITY"] = config.runtime.wandb_entity
    if explicit_wandb_run:
        env["WANDB_PROJECT"] = config.trainer.project_name
        env["WANDB_RUN_ID"] = config.runtime.wandb_run_id
        env["WANDB_MODE"] = config.runtime.wandb_mode
    else:
        env.setdefault("WANDB_MODE", config.runtime.wandb_mode)
    if config.runtime.wandb_resume is not None:
        env["WANDB_RESUME"] = config.runtime.wandb_resume
    env.setdefault("USED_MODEL", config.runtime.used_model)
    return subprocess.call(list(command), env=env)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--config",
        default=str(
            Path(__file__).resolve().parents[1]
            / "configs"
            / "mopd_formal_audit_all_2gpu.yaml"
        ),
        help="Path to a MOPD YAML config.",
    )
    parser.add_argument(
        "--dry-run",
        action="store_true",
        help="Print the verl command without executing it.",
    )
    parser.add_argument(
        "extra", nargs=argparse.REMAINDER, help="Extra Hydra overrides after '--'."
    )
    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_config(args.config)
    if (
        not args.dry_run
        and config.domain_budgeting.enabled
        and not config.domain_budgeting.teacher_scores_calibrated
    ):
        raise ValueError(
            "Refusing to start dynamic domain budgeting with placeholder teacher "
            "scores. Calibrate every teacher_scores value on the configured fixed "
            "probe metrics, then set teacher_scores_calibrated=true."
        )
    extra_args = list(args.extra)
    if extra_args and extra_args[0] == "--":
        extra_args = extra_args[1:]

    # Fresh runs get unique log names. An explicit W&B run ID preserves the
    # configured name while resuming that exact run.
    if config.runtime.wandb_run_id is None:
        timestamp = datetime.datetime.now().strftime("%Y%m%d_%H%M%S")
        extra_args = [
            f"trainer.experiment_name={config.trainer.experiment_name}_{timestamp}",
            *extra_args,
        ]

    command = build_command(config, extra_args)
    if args.dry_run:
        sys.stdout.write(format_command(command) + "\n")
        return 0
    try:
        commit_id = subprocess.check_output(
            ["git", "rev-parse", "HEAD"],
            cwd=Path(__file__).resolve().parents[1],
            stderr=subprocess.DEVNULL,
            text=True,
        ).strip()
    except (FileNotFoundError, subprocess.CalledProcessError):
        commit_id = "unknown"
    sys.stdout.write(f"Git commit: {commit_id}\n")
    sys.stdout.flush()
    return run_command(command, config)


if __name__ == "__main__":
    raise SystemExit(main())
