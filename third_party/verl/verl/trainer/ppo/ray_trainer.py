# Copyright 2024 Bytedance Ltd. and/or its affiliates
# Copyright 2023-2024 SGLang Team
# Copyright 2025 ModelBest Inc. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#     http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""
PPO Trainer with Ray-based single controller.
This trainer supports model-agonistic model initialization with huggingface
"""

import json
import math
import os
import uuid
from collections import defaultdict
from copy import deepcopy
from dataclasses import dataclass, field
from pprint import pprint
from typing import Optional

import numpy as np
import ray
import torch
from mopd_verl.domain_budgeting import DynamicDomainBudgetController
from mopd_verl.domain_gradient.control_selection_scoring import (
    TOP_TEACHER_CONFIDENCE_STUDENT_ENTROPY_SELECTION_MODE,
)
from mopd_verl.huggingface_checkpoint import (
    HuggingFaceCheckpointConfig,
    checkpoint_save_required,
    clear_checkpoint_upload_receipt,
    require_huggingface_token,
)
from mopd_verl.huggingface_upload_async import AsyncHuggingFaceUploader
from mopd_verl.region_dpo import RegionDPOController
from mopd_verl.region_dpo_pairs import (
    attach_region_dpo_preference_pairs,
    build_region_dpo_reward_batch,
)
from mopd_verl.reproducibility import derive_seed
from mopd_verl.shared_ref_placement import (
    bind_shared_ref_pool,
    validate_shared_pool_spec,
    verify_shared_ref_workers,
)
from mopd_verl.teacher_prefix import (
    build_dataset_teacher_prefix,
    build_student_suffix_prompts,
    fill_teacher_prefix_rollout_log_probs,
    merge_teacher_prefix_and_student_suffix,
    restore_teacher_prefix_response_mask,
    teacher_prefix_dataset_key,
    teacher_prefix_length,
    teacher_prefix_rollin_metrics,
    teacher_prefix_rollout_correction_masks,
    teacher_prefix_sampling_enabled,
)
from mopd_verl.token_baselines import (
    GENERIC_LOSS_VARIANCE_SIGNAL,
    configured_token_loss_name,
    fire_opd_filter_trajectories,
    fire_opd_trajectory_drop_ratio,
    fire_opd_trajectory_weights,
    token_baseline_requires_divergence,
    token_baseline_requires_teacher_entropy,
    uses_fire_opd_baseline,
    validate_loss_variance_signal,
)
from mopd_verl.token_baseline_runtime import (
    build_precomputed_baseline_tensors,
    requires_batch_precompute,
)
from mopd_verl.topk_distill import (
    TOPK_SUPPORT_SOURCE_STUDENT,
    eopd_topk_k,
    select_teacher_log_prob_tensor,
    teacher_tensor_prefix,
    topk_distill_include_tail,
    topk_distill_k,
    topk_distill_support_source,
    topk_distill_temperature,
    uses_eopd_loss,
    uses_topk_distill_loss,
)
from mopd_verl.verl_audit import MOPDAuditLogger
from omegaconf import OmegaConf, open_dict
from torch.utils.data import Dataset, Sampler
from torchdata.stateful_dataloader import StatefulDataLoader
from tqdm import tqdm

from verl import DataProto
from verl.experimental.dataset.sampler import AbstractCurriculumSampler
from verl.protocol import pad_dataproto_to_divisor, unpad_dataproto
from verl.single_controller.ray import RayClassWithInitArgs, RayResourcePool, RayWorkerGroup
from verl.single_controller.ray.base import create_colocated_worker_cls
from verl.trainer.config import AlgoConfig
from verl.trainer.ppo import core_algos
from verl.trainer.ppo.core_algos import AdvantageEstimator, agg_loss
from verl.trainer.ppo.metric_utils import (
    compute_data_metrics,
    compute_throughout_metrics,
    compute_timing_metrics,
    process_validation_metrics,
)
from verl.trainer.ppo.reward import compute_reward, compute_reward_async
from verl.trainer.ppo.utils import Role, WorkerType, need_critic, need_reference_policy, need_reward_model
from verl.utils.checkpoint.checkpoint_manager import find_latest_ckpt_path, should_save_ckpt_esi
from verl.utils.config import omega_conf_to_dataclass
from verl.utils.debug import marked_timer
from verl.utils.metric import reduce_metrics
from verl.utils.rollout_skip import RolloutSkip
from verl.utils.seqlen_balancing import calculate_workload, get_seqlen_balanced_partitions, log_seqlen_unbalance
from verl.utils.torch_functional import masked_mean
from verl.utils.tracking import ValidationGenerationsLogger


def _configured_teacher_domains(config) -> tuple[str, ...]:
    ref_model = config.actor_rollout_ref.ref.get("model", None)
    if ref_model is None:
        return tuple()
    raw_paths = ref_model.get("teacher_paths", None)
    if raw_paths is None:
        return tuple()
    paths = (
        OmegaConf.to_container(raw_paths, resolve=True)
        if OmegaConf.is_config(raw_paths)
        else dict(raw_paths)
    )
    primary_path = str(ref_model.get("path", config.actor_rollout_ref.model.path))
    primary_path = os.path.normcase(os.path.normpath(os.path.expanduser(primary_path)))
    unsupported = [
        str(domain)
        for domain, path in paths.items()
        if os.path.normcase(os.path.normpath(os.path.expanduser(str(path))))
        != primary_path
    ]
    if unsupported:
        raise ValueError(
            "The clean-verl rebuild supports domain aliases of one teacher model. "
            "Distinct teacher paths need separate teacher workers; unsupported domains: "
            f"{unsupported}."
        )
    return tuple(dict.fromkeys(teacher_tensor_prefix(domain) for domain in paths))


@dataclass
class ResourcePoolManager:
    """
    Define a resource pool specification. Resource pool will be initialized first.
    """

    resource_pool_spec: dict[str, list[int]]
    mapping: dict[Role, str]
    resource_pool_dict: dict[str, RayResourcePool] = field(default_factory=dict)
    shared_pool_spec: dict[str, tuple[str, list[int]]] = field(default_factory=dict)

    def create_resource_pool(self):
        """Create Ray resource pools for distributed training.

        Initializes resource pools based on the resource pool specification,
        with each pool managing GPU resources across multiple nodes.
        For FSDP backend, uses max_colocate_count=1 to merge WorkerGroups.
        For Megatron backend, uses max_colocate_count>1 for different models.
        """
        validate_shared_pool_spec(self.resource_pool_spec, self.shared_pool_spec)
        shared_names = set(self.shared_pool_spec) | {source for source, _ in self.shared_pool_spec.values()}
        for resource_pool_name, process_on_nodes in self.resource_pool_spec.items():
            # max_colocate_count means the number of WorkerGroups (i.e. processes) in each RayResourcePool
            # For FSDP backend, we recommend using max_colocate_count=1 that merge all WorkerGroups into one.
            # For Megatron backend, we recommend using max_colocate_count>1
            # that can utilize different WorkerGroup for differnt models
            resource_pool = RayResourcePool(
                process_on_nodes=process_on_nodes,
                use_gpu=True,
                max_colocate_count=2 if resource_pool_name in shared_names else 1,
                name_prefix=resource_pool_name,
            )
            self.resource_pool_dict[resource_pool_name] = resource_pool

        self._check_resource_available()

    def get_resource_pool(self, role: Role) -> RayResourcePool:
        """Get the resource pool of the worker_cls"""
        return self.resource_pool_dict[self.mapping[role]]

    def get_n_gpus(self) -> int:
        """Get the number of gpus in this cluster."""
        return sum(
            sum(counts) for name, counts in self.resource_pool_spec.items() if name not in self.shared_pool_spec
        )

    def _check_resource_available(self):
        """Check if the resource pool can be satisfied in this ray cluster."""
        node_available_resources = ray._private.state.available_resources_per_node()
        node_available_gpus = {
            node: node_info.get("GPU", 0) if "GPU" in node_info else node_info.get("NPU", 0)
            for node, node_info in node_available_resources.items()
        }

        # check total required gpus can be satisfied
        total_available_gpus = sum(node_available_gpus.values())
        total_required_gpus = self.get_n_gpus()
        if total_available_gpus < total_required_gpus:
            raise ValueError(
                f"Total available GPUs {total_available_gpus} is less than total desired GPUs {total_required_gpus}"
            )


def apply_kl_penalty(data: DataProto, kl_ctrl: core_algos.AdaptiveKLController, kl_penalty="kl"):
    """Apply KL penalty to the token-level rewards.

    This function computes the KL divergence between the reference policy and current policy,
    then applies a penalty to the token-level rewards based on this divergence.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        kl_ctrl (core_algos.AdaptiveKLController): Controller for adaptive KL penalty.
        kl_penalty (str, optional): Type of KL penalty to apply. Defaults to "kl".

    Returns:
        tuple: A tuple containing:
            - The updated data with token-level rewards adjusted by KL penalty
            - A dictionary of metrics related to the KL penalty
    """
    response_mask = data.batch["response_mask"]
    token_level_scores = data.batch["token_level_scores"]
    batch_size = data.batch.batch_size[0]

    # compute kl between ref_policy and current policy
    # When apply_kl_penalty, algorithm.use_kl_in_reward=True, so the reference model has been enabled.
    kld = core_algos.kl_penalty(
        data.batch["old_log_probs"], data.batch["ref_log_prob"], kl_penalty=kl_penalty
    )  # (batch_size, response_length)
    kld = kld * response_mask
    beta = kl_ctrl.value

    token_level_rewards = token_level_scores - beta * kld

    current_kl = masked_mean(kld, mask=response_mask, axis=-1)  # average over sequence
    current_kl = torch.mean(current_kl, dim=0).item()

    # according to https://github.com/huggingface/trl/blob/951ca1841f29114b969b57b26c7d3e80a39f75a0/trl/trainer/ppo_trainer.py#L837
    kl_ctrl.update(current_kl=current_kl, n_steps=batch_size)
    data.batch["token_level_rewards"] = token_level_rewards

    metrics = {"actor/reward_kl_penalty": current_kl, "actor/reward_kl_penalty_coeff": beta}

    return data, metrics


def compute_response_mask(data: DataProto):
    """Compute the attention mask for the response part of the sequence.

    This function extracts the portion of the attention mask that corresponds to the model's response,
    which is used for masking computations that should only apply to response tokens.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.

    Returns:
        torch.Tensor: The attention mask for the response tokens.
    """
    responses = data.batch["responses"]
    response_length = responses.size(1)
    attention_mask = data.batch["attention_mask"]
    return attention_mask[:, -response_length:]


def compute_advantage(
    data: DataProto,
    adv_estimator: AdvantageEstimator,
    gamma: float = 1.0,
    lam: float = 1.0,
    num_repeat: int = 1,
    norm_adv_by_std_in_grpo: bool = True,
    config: Optional[AlgoConfig] = None,
) -> DataProto:
    """Compute advantage estimates for policy optimization.

    This function computes advantage estimates using various estimators like GAE, GRPO, REINFORCE++, etc.
    The advantage estimates are used to guide policy optimization in RL algorithms.

    Args:
        data (DataProto): The data containing batched model outputs and inputs.
        adv_estimator (AdvantageEstimator): The advantage estimator to use (e.g., GAE, GRPO, REINFORCE++).
        gamma (float, optional): Discount factor for future rewards. Defaults to 1.0.
        lam (float, optional): Lambda parameter for GAE. Defaults to 1.0.
        num_repeat (int, optional): Number of times to repeat the computation. Defaults to 1.
        norm_adv_by_std_in_grpo (bool, optional): Whether to normalize advantages by standard deviation in
            GRPO. Defaults to True.
        config (dict, optional): Configuration dictionary for algorithm settings. Defaults to None.

    Returns:
        DataProto: The updated data with computed advantages and returns.
    """
    # Back-compatible with trainers that do not compute response mask in fit
    if "response_mask" not in data.batch.keys():
        data.batch["response_mask"] = compute_response_mask(data)
    # prepare response group
    if adv_estimator == AdvantageEstimator.GAE:
        # Compute advantages and returns using Generalized Advantage Estimation (GAE)
        advantages, returns = core_algos.compute_gae_advantage_return(
            token_level_rewards=data.batch["token_level_rewards"],
            values=data.batch["values"],
            response_mask=data.batch["response_mask"],
            gamma=gamma,
            lam=lam,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
        if config.get("use_pf_ppo", False):
            data = core_algos.compute_pf_ppo_reweight_data(
                data,
                config.pf_ppo.get("reweight_method"),
                config.pf_ppo.get("weight_pow"),
            )
    elif adv_estimator == AdvantageEstimator.GRPO:
        # Initialize the mask for GRPO calculation
        grpo_calculation_mask = data.batch["response_mask"]

        # Call compute_grpo_outcome_advantage with parameters matching its definition
        advantages, returns = core_algos.compute_grpo_outcome_advantage(
            token_level_rewards=data.batch["token_level_rewards"],
            response_mask=grpo_calculation_mask,
            index=data.non_tensor_batch["uid"],
            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
        )
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    else:
        # handle all other adv estimator type other than GAE and GRPO
        adv_estimator_fn = core_algos.get_adv_estimator_fn(adv_estimator)
        adv_kwargs = {
            "token_level_rewards": data.batch["token_level_rewards"],
            "response_mask": data.batch["response_mask"],
            "config": config,
        }
        if "uid" in data.non_tensor_batch:  # optional
            adv_kwargs["index"] = data.non_tensor_batch["uid"]
        if "reward_baselines" in data.batch:  # optional
            adv_kwargs["reward_baselines"] = data.batch["reward_baselines"]

        # calculate advantage estimator
        advantages, returns = adv_estimator_fn(**adv_kwargs)
        data.batch["advantages"] = advantages
        data.batch["returns"] = returns
    return data


class RayPPOTrainer:
    """Distributed PPO trainer using Ray for scalable reinforcement learning.

    This trainer orchestrates distributed PPO training across multiple nodes and GPUs,
    managing actor rollouts, critic training, and reward computation with Ray backend.
    Supports various model architectures including FSDP, Megatron, vLLM, and SGLang integration.
    """

    # TODO: support each role have individual ray_worker_group_cls,
    # i.e., support different backend of different role
    def __init__(
        self,
        config,
        tokenizer,
        role_worker_mapping: dict[Role, WorkerType],
        resource_pool_manager: ResourcePoolManager,
        ray_worker_group_cls: type[RayWorkerGroup] = RayWorkerGroup,
        processor=None,
        reward_fn=None,
        val_reward_fn=None,
        train_dataset: Optional[Dataset] = None,
        val_dataset: Optional[Dataset] = None,
        collate_fn=None,
        train_sampler: Optional[Sampler] = None,
        device_name=None,
        ref_tokenizer=None,
    ):
        """
        Initialize distributed PPO trainer with Ray backend.
        Note that this trainer runs on the driver process on a single CPU/GPU node.

        Args:
            config: Configuration object containing training parameters.
            tokenizer: Tokenizer used for encoding and decoding text.
            role_worker_mapping (dict[Role, WorkerType]): Mapping from roles to worker classes.
            resource_pool_manager (ResourcePoolManager): Manager for Ray resource pools.
            ray_worker_group_cls (RayWorkerGroup, optional): Class for Ray worker groups. Defaults to RayWorkerGroup.
            processor: Optional data processor, used for multimodal data
            reward_fn: Function for computing rewards during training.
            val_reward_fn: Function for computing rewards during validation.
            train_dataset (Optional[Dataset], optional): Training dataset. Defaults to None.
            val_dataset (Optional[Dataset], optional): Validation dataset. Defaults to None.
            collate_fn: Function to collate data samples into batches.
            train_sampler (Optional[Sampler], optional): Sampler for the training dataset. Defaults to None.
            device_name (str, optional): Device name for training (e.g., "cuda", "cpu"). Defaults to None.
            ref_tokenizer: Optional tokenizer for reference model. If provided and different from tokenizer,
                re-tokenization will be performed before computing ref log probs.
        """

        # Store the tokenizer for text processing
        self.tokenizer = tokenizer
        self.processor = processor
        self.config = config
        self.reward_fn = reward_fn
        self.val_reward_fn = val_reward_fn
        self.huggingface_checkpoint = HuggingFaceCheckpointConfig.from_mapping(
            self.config.trainer.get("huggingface_checkpoint", {})
        )
        self.huggingface_uploader: AsyncHuggingFaceUploader | None = None
        if self.huggingface_checkpoint.enabled:
            alive_ray_nodes = [
                node for node in ray.nodes() if bool(node.get("Alive", False))
            ]
            if len(alive_ray_nodes) != 1:
                raise ValueError(
                    "Hugging Face checkpoint upload requires a single-node Ray "
                    "cluster so the TaskRunner can see every checkpoint shard."
                )
            if int(self.config.trainer.nnodes) != 1:
                raise ValueError(
                    "Hugging Face checkpoint upload currently supports only "
                    "trainer.nnodes=1 so every checkpoint shard is visible to "
                    "the uploading TaskRunner."
                )
            if bool(self.config.trainer.del_local_ckpt_after_load):
                raise ValueError(
                    "Hugging Face checkpoint upload requires "
                    "trainer.del_local_ckpt_after_load=false so a failed upload "
                    "can be retried after resume."
                )
            require_huggingface_token(self.huggingface_checkpoint)
            self.huggingface_uploader = AsyncHuggingFaceUploader(
                self.huggingface_checkpoint
            )
            print(
                "Asynchronous Hugging Face model upload enabled for steps: "
                f"{list(self.huggingface_checkpoint.steps)}"
            )

        # Store ref_tokenizer for re-tokenization when ref model uses different tokenizer
        self.ref_tokenizer = ref_tokenizer
        self.use_ref_retokenization = ref_tokenizer is not None

        # Critique distillation configuration
        self.critique_vllm_url = config.algorithm.get("critique_vllm_url", None)
        self.use_context_distillation = self.critique_vllm_url is not None
        self.critique_model = config.algorithm.get("critique_model", None)
        self.max_critique_tokens = config.algorithm.get("max_critique_tokens", 2048)
        self.critique_temperature = config.algorithm.get("critique_temperature", 0.0)
        self.critique_top_p = config.algorithm.get("critique_top_p", 1.0)

        # Ref solution distillation configuration
        self.use_ref_solution_distillation = config.algorithm.get("use_ref_solution_distillation", False)

        if self.use_ref_retokenization or self.use_context_distillation or self.use_ref_solution_distillation:
            return_raw_chat = config.data.get("return_raw_chat", False)
            if not return_raw_chat:
                raise ValueError(
                    "When using a different tokenizer for ref model (ref_tokenizer is provided), "
                    "context distillation (critique_vllm_url is provided), "
                    "or ref solution distillation (use_ref_solution_distillation=True), "
                    "you must set data.return_raw_chat=True in config to enable re-tokenization. "
                    "This is needed to access the original messages for re-tokenizing with ref model's chat template."
                )
        
        if self.use_context_distillation:
            print(f"Context distillation enabled with vLLM URL: {self.critique_vllm_url}")
        if self.use_ref_solution_distillation:
            print("Ref solution distillation enabled")

        # Store base model paths for corrected reward computation
        self.base_model_path = config.actor_rollout_ref.model.get("base_model_path", None)
        self.ref_base_model_path = config.actor_rollout_ref.ref.get("model", None)
        if self.ref_base_model_path is not None:
            self.ref_base_model_path = self.ref_base_model_path.get("base_model_path", None)
        self.use_base_models = self.base_model_path is not None and self.ref_base_model_path is not None
        self.teacher_domains = _configured_teacher_domains(config)
        
        if self.use_base_models:
            print("Corrected reward enabled with base models:")
            print(f"  Actor base model: {self.base_model_path}")
            print(f"  Ref base model: {self.ref_base_model_path}")

                
        self.hybrid_engine = config.actor_rollout_ref.hybrid_engine
        assert self.hybrid_engine, "Currently, only support hybrid engine"

        if self.hybrid_engine:
            assert Role.ActorRollout in role_worker_mapping, f"{role_worker_mapping.keys()=}"

        self.role_worker_mapping = role_worker_mapping
        self.resource_pool_manager = resource_pool_manager
        self.use_reference_policy = need_reference_policy(self.role_worker_mapping)
        self.use_rm = need_reward_model(self.role_worker_mapping)
        self.use_critic = need_critic(self.config)
        self.ray_worker_group_cls = ray_worker_group_cls
        self.device_name = device_name if device_name else self.config.trainer.device
        self.validation_generations_logger = ValidationGenerationsLogger(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
        )

        # if ref_in_actor is True, the reference policy will be actor without lora applied
        self.ref_in_actor = (
            config.actor_rollout_ref.model.get("lora_rank", 0) > 0
            or config.actor_rollout_ref.model.get("lora_adapter_path") is not None
        )

        # define in-reward KL control
        # kl loss control currently not suppoorted
        if self.config.algorithm.use_kl_in_reward:
            self.kl_ctrl_in_reward = core_algos.get_kl_controller(self.config.algorithm.kl_ctrl)

        # Preflight before any worker starts: the audit rejects every step whose
        # loss name differs from mopd_audit.loss_variance_signal, so such a run
        # would train to the end without any per-token audit output.
        mopd_audit_config = self.config.get("mopd_audit", {})
        if bool(mopd_audit_config.get("enabled", False)):
            validate_loss_variance_signal(
                str(
                    mopd_audit_config.get(
                        "loss_variance_signal", GENERIC_LOSS_VARIANCE_SIGNAL
                    )
                ).strip(),
                configured_token_loss_name(
                    self.config.actor_rollout_ref.actor.policy_loss
                ),
            )

        self._create_dataloader(train_dataset, val_dataset, collate_fn, train_sampler)
        self.domain_budget_controller = DynamicDomainBudgetController(
            self.config.get("mopd_domain_budgeting", {})
        )
        region_dpo_config = self.config.get("mopd_region_dpo", {})
        region_dpo_enabled = bool(region_dpo_config.get("enabled", False))
        pad_token_id = self.tokenizer.pad_token_id
        if pad_token_id is None:
            pad_token_id = self.tokenizer.eos_token_id
        if pad_token_id is None and region_dpo_enabled:
            raise ValueError("Region-DPO requires a tokenizer pad or EOS token.")
        self.region_dpo_controller = RegionDPOController(
            region_dpo_config,
            pad_token_id=int(pad_token_id or 0),
        )
        if self.region_dpo_controller.enabled:
            rollout_config = self.config.actor_rollout_ref.rollout
            policy_loss_config = self.config.actor_rollout_ref.actor.policy_loss
            if not bool(policy_loss_config.get("region_dpo_enabled", False)):
                raise ValueError(
                    "mopd_region_dpo.enabled requires the Region-DPO actor loss."
                )
            if self.reward_fn is None:
                raise ValueError(
                    "Region-DPO requires a synchronous exact reward function."
                )
            if self.use_rm:
                raise ValueError(
                    "Region-DPO currently supports rule-based reward_fn scoring, "
                    "not a learned reward-model worker."
                )
            if str(rollout_config.get("name", "")).lower() != "vllm":
                raise ValueError("Region-DPO currently requires vLLM rollout.")
            if str(rollout_config.get("mode", "sync")).lower() != "sync":
                raise ValueError(
                    "Region-DPO currently requires synchronous rollout."
                )
            if not bool(rollout_config.get("calculate_log_probs", False)):
                raise ValueError(
                    "Region-DPO requires rollout.calculate_log_probs=true."
                )
            multi_turn_config = rollout_config.get("multi_turn", None)
            if multi_turn_config and multi_turn_config.get("enable", False):
                raise ValueError(
                    "Region-DPO currently supports single-turn rollout only."
                )
            if bool(policy_loss_config.get("teacher_prefix_enabled", False)):
                raise ValueError(
                    "Region-DPO does not yet support teacher-prefix roll-in."
                )
            if self.domain_budget_controller.enabled:
                raise ValueError(
                    "Region-DPO and dynamic domain budgeting cannot be enabled "
                    "in the same run."
                )
        self._domain_budget_checkpoint_restored = False
        if self.domain_budget_controller.enabled:
            if self.train_batch_sampler is None:
                raise ValueError(
                    "Dynamic domain budgeting requires the exact domain batch sampler."
                )
            actor_config = self.config.actor_rollout_ref.actor
            actor_strategy = str(actor_config.get("strategy", "")).lower()
            if actor_strategy not in {"fsdp", "fsdp2"}:
                raise ValueError(
                    "Dynamic domain budgeting currently supports only FSDP/FSDP2 "
                    f"actors, got strategy={actor_strategy!r}."
                )
            policy_loss_config = actor_config.get("policy_loss", {})
            if not uses_topk_distill_loss(policy_loss_config):
                raise ValueError(
                    "Dynamic domain budgeting runtime requires a top-k OPD objective."
                )
            topk_loss_weight = float(
                policy_loss_config.get("topk_distill_loss_weight", 0.0)
            )
            if not math.isfinite(topk_loss_weight) or topk_loss_weight <= 0.0:
                raise ValueError(
                    "Dynamic domain budgeting requires a positive top-k OPD loss weight."
                )
            if bool(policy_loss_config.get("teacher_prefix_enabled", False)) or bool(
                self.config.actor_rollout_ref.rollout.get(
                    "teacher_prefix_sampling_enabled", False
                )
            ):
                raise ValueError(
                    "Dynamic domain budgeting does not support teacher-prefix training."
                )
            rollout_count = int(self.config.actor_rollout_ref.rollout.n)
            if rollout_count != 1:
                raise ValueError(
                    "Dynamic domain budgeting runtime requires rollout.n=1."
                )
            if str(actor_config.get("loss_agg_mode", "")) != "seq-mean-token-mean":
                raise ValueError(
                    "Dynamic domain budgeting runtime requires "
                    "loss_agg_mode=seq-mean-token-mean."
                )
            if int(self.config.data.get("dataloader_num_workers", -1)) != 0:
                raise ValueError(
                    "Dynamic domain budgeting runtime requires "
                    "data.dataloader_num_workers=0."
                )
            if (
                not bool(self.config.trainer.get("val_before_train", False))
                or int(self.config.trainer.get("test_freq", -1)) <= 0
            ):
                raise ValueError(
                    "Dynamic domain budgeting runtime requires val_before_train=true "
                    "and test_freq>0."
                )
            audit_config = self.config.get("mopd_audit", {})
            if bool(audit_config.get("dynamic_domain_loss_weighting_enabled", False)):
                raise ValueError(
                    "Dynamic domain budgeting cannot run with audit dynamic "
                    "domain loss weighting."
                )
            required_teacher_domains = {
                teacher_tensor_prefix(domain)
                for domain in self.domain_budget_controller.domains
            }
            available_teacher_domains = (
                set(self.teacher_domains)
                if self.teacher_domains
                else {"math", "code"}
            )
            missing_teacher_domains = (
                required_teacher_domains - available_teacher_domains
            )
            if missing_teacher_domains:
                raise ValueError(
                    "Dynamic domain budgeting runtime is missing configured teacher domains: "
                    f"{sorted(missing_teacher_domains)}."
                )
            actor_batch_size = int(self.config.data.train_batch_size)
            sampler_batch_size = int(self.train_batch_sampler.batch_size)
            global_mini_batch_size = int(actor_config.ppo_mini_batch_size)
            if (
                int(actor_config.get("ppo_epochs", 1)) != 1
                or sampler_batch_size != actor_batch_size
                or global_mini_batch_size != actor_batch_size
            ):
                raise ValueError(
                    "Dynamic domain budgeting requires one PPO epoch and one "
                    "optimizer mini-batch per exact sampler batch; "
                    f"sampler={sampler_batch_size}, train={actor_batch_size}, "
                    f"mini_batch={global_mini_batch_size}."
                )
            if (
                float(actor_config.get("entropy_coeff", 0.0) or 0.0) != 0.0
                or float(actor_config.get("kl_loss_coef", 0.0) or 0.0) != 0.0
            ):
                raise ValueError(
                    "Dynamic domain budgeting currently requires zero actor "
                    "entropy and KL auxiliary coefficients."
                )
            self._sync_domain_budget_sampler()

    def _create_dataloader(self, train_dataset, val_dataset, collate_fn, train_sampler: Optional[Sampler]):
        """
        Creates the train and validation dataloaders.
        """
        # TODO: we have to make sure the batch size is divisible by the dp size
        from verl.trainer.main_ppo import create_rl_dataset, create_rl_sampler

        if train_dataset is None:
            train_dataset = create_rl_dataset(
                self.config.data.train_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("train_max_samples", -1),
            )
        if val_dataset is None:
            val_dataset = create_rl_dataset(
                self.config.data.val_files,
                self.config.data,
                self.tokenizer,
                self.processor,
                max_samples=self.config.data.get("val_max_samples", -1),
            )
        self.train_dataset, self.val_dataset = train_dataset, val_dataset

        from mopd_verl.domain_sampling import create_domain_batch_sampler

        train_batch_size = self.config.data.get(
            "gen_batch_size",
            self.config.data.train_batch_size,
        )
        train_batch_sampler = create_domain_batch_sampler(
            self.config.data,
            self.train_dataset,
            int(train_batch_size),
        )
        self.train_batch_sampler = train_batch_sampler
        if train_batch_sampler is None and train_sampler is None:
            train_sampler = create_rl_sampler(self.config.data, self.train_dataset)
        if collate_fn is None:
            from verl.utils.dataset.rl_dataset import collate_fn as default_collate_fn

            collate_fn = default_collate_fn

        num_workers = self.config.data["dataloader_num_workers"]
        data_seed = int(self.config.data.get("seed", 0))
        train_dataloader_generator = torch.Generator()
        train_dataloader_generator.manual_seed(derive_seed(data_seed))
        val_dataloader_generator = torch.Generator()
        val_dataloader_generator.manual_seed(derive_seed(data_seed, 1))

        if train_batch_sampler is not None:
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_sampler=train_batch_sampler,
                num_workers=num_workers,
                collate_fn=collate_fn,
                generator=train_dataloader_generator,
            )

        else:
            self.train_dataloader = StatefulDataLoader(
                dataset=self.train_dataset,
                batch_size=self.config.data.get("gen_batch_size", self.config.data.train_batch_size),
                num_workers=num_workers,
                drop_last=True,
                collate_fn=collate_fn,
                sampler=train_sampler,
                generator=train_dataloader_generator,
            )

        val_batch_size = self.config.data.val_batch_size  # Prefer config value if set
        if val_batch_size is None:
            val_batch_size = len(self.val_dataset)

        self.val_dataloader = StatefulDataLoader(
            dataset=self.val_dataset,
            batch_size=val_batch_size,
            num_workers=num_workers,
            shuffle=self.config.data.get("validation_shuffle", True),
            drop_last=False,
            collate_fn=collate_fn,
            generator=val_dataloader_generator,
        )

        assert len(self.train_dataloader) >= 1, "Train dataloader is empty!"
        assert len(self.val_dataloader) >= 1, "Validation dataloader is empty!"

        print(
            f"Size of train dataloader: {len(self.train_dataloader)}, Size of val dataloader: "
            f"{len(self.val_dataloader)}"
        )

        total_training_steps = len(self.train_dataloader) * self.config.trainer.total_epochs

        if self.config.trainer.total_training_steps is not None:
            total_training_steps = self.config.trainer.total_training_steps

        self.total_training_steps = total_training_steps
        print(f"Total training steps: {self.total_training_steps}")

        try:
            OmegaConf.set_struct(self.config, True)
            with open_dict(self.config):
                if OmegaConf.select(self.config, "actor_rollout_ref.actor.optim"):
                    self.config.actor_rollout_ref.actor.optim.total_training_steps = total_training_steps
                if OmegaConf.select(self.config, "critic.optim"):
                    self.config.critic.optim.total_training_steps = total_training_steps
        except Exception as e:
            print(f"Warning: Could not set total_training_steps in config. Structure missing? Error: {e}")

    def _sync_domain_budget_sampler(self) -> dict[str, float]:
        if not self.domain_budget_controller.enabled:
            return {}
        return self.train_batch_sampler.update_target_weights(
            self.domain_budget_controller.desired_sampling,
            min_samples_per_domain=(
                self.domain_budget_controller.min_samples_per_domain
            ),
        )

    @staticmethod
    def _domain_labels(batch: DataProto) -> list[str]:
        for key in ("domain", "opd_teacher", "source_domain", "ability"):
            if key in batch.non_tensor_batch:
                labels = [str(value) for value in batch.non_tensor_batch[key]]
                if len(labels) != len(batch.batch):
                    raise ValueError(
                        f"Domain label field {key!r} does not match actor batch size."
                    )
                return labels
        raise ValueError("Dynamic domain budgeting requires per-sample domain labels.")

    def _attach_domain_loss_scales(
        self, batch: DataProto, metrics: dict[str, float]
    ) -> list[str]:
        labels = self._domain_labels(batch)
        active_mask = (
            batch.batch["response_mask"].sum(dim=-1) > 0
        ).detach().cpu().tolist()
        scales, budget_metrics = self.domain_budget_controller.loss_scales_for_batch(
            labels,
            self.global_steps,
            active_mask=active_mask,
        )
        batch.batch["mopd_domain_loss_scale"] = torch.as_tensor(
            scales,
            dtype=torch.float32,
            device=batch.batch["responses"].device,
        )
        metrics.update(budget_metrics)
        return labels

    def _observe_domain_loss_variance(
        self,
        batch: DataProto,
        labels: list[str],
        metrics: dict[str, float],
    ) -> None:
        token_loss = batch.batch["configured_token_loss"].detach().float()
        token_mask = batch.batch["configured_token_loss_mask"].detach().float()
        token_counts = token_mask.sum(dim=-1)
        valid_rows = token_counts > 0
        skipped_rows = int((~valid_rows).sum().cpu().item())
        if skipped_rows:
            metrics["domain_budgeting/variance_skipped_empty_sequences"] = float(
                skipped_rows
            )
        sequence_losses = (
            (token_loss[valid_rows] * token_mask[valid_rows]).sum(dim=-1)
            / token_counts[valid_rows]
        ).cpu().tolist()
        valid_labels = [
            label
            for label, is_valid in zip(
                labels,
                valid_rows.detach().cpu().tolist(),
                strict=True,
            )
            if is_valid
        ]
        metrics.update(
            self.domain_budget_controller.observe_sequence_losses(
                valid_labels,
                sequence_losses,
                self.global_steps,
            )
        )
        self._sync_domain_budget_sampler()

    def _dump_generations(self, inputs, outputs, gts, scores, reward_extra_infos_dict, dump_path):
        """Dump rollout/validation samples as JSONL."""
        os.makedirs(dump_path, exist_ok=True)
        filename = os.path.join(dump_path, f"{self.global_steps}.jsonl")

        n = len(inputs)
        base_data = {
            "input": inputs,
            "output": outputs,
            "gts": gts,
            "score": scores,
            "step": [self.global_steps] * n,
        }

        for k, v in reward_extra_infos_dict.items():
            if len(v) == n:
                base_data[k] = v

        lines = []
        for i in range(n):
            entry = {k: v[i] for k, v in base_data.items()}
            lines.append(json.dumps(entry, ensure_ascii=False))

        with open(filename, "w") as f:
            f.write("\n".join(lines) + "\n")

        print(f"Dumped generations to {filename}")

    def _log_rollout_data(
        self, batch: DataProto, reward_extra_infos_dict: dict, timing_raw: dict, rollout_data_dir: str
    ):
        """Log rollout data to disk.
        Args:
            batch (DataProto): The batch containing rollout data
            reward_extra_infos_dict (dict): Additional reward information to log
            timing_raw (dict): Timing information for profiling
            rollout_data_dir (str): Directory path to save the rollout data
        """
        with marked_timer("dump_rollout_generations", timing_raw, color="green"):
            inputs = self.tokenizer.batch_decode(batch.batch["prompts"], skip_special_tokens=True)
            outputs = self.tokenizer.batch_decode(batch.batch["responses"], skip_special_tokens=True)
            scores = batch.batch["token_level_scores"].sum(-1).cpu().tolist()
            sample_gts = [item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in batch]

            reward_extra_infos_to_dump = reward_extra_infos_dict.copy()
            if "request_id" in batch.non_tensor_batch:
                reward_extra_infos_dict.setdefault(
                    "request_id",
                    batch.non_tensor_batch["request_id"].tolist(),
                )

            self._dump_generations(
                inputs=inputs,
                outputs=outputs,
                gts=sample_gts,
                scores=scores,
                reward_extra_infos_dict=reward_extra_infos_to_dump,
                dump_path=rollout_data_dir,
            )

    def _maybe_log_val_generations(self, inputs, outputs, scores):
        """Log a table of validation samples to the configured logger (wandb or swanlab)"""

        generations_to_log = self.config.trainer.log_val_generations

        if generations_to_log == 0:
            return

        import numpy as np

        # Create tuples of (input, output, score) and sort by input text
        samples = list(zip(inputs, outputs, scores, strict=True))
        samples.sort(key=lambda x: x[0])  # Sort by input text

        # Use fixed random seed for deterministic shuffling
        rng = np.random.RandomState(42)
        rng.shuffle(samples)

        # Take first N samples after shuffling
        samples = samples[:generations_to_log]

        # Log to each configured logger
        self.validation_generations_logger.log(self.config.trainer.logger, samples, self.global_steps)

    def _get_gen_batch(self, batch: DataProto) -> DataProto:
        reward_model_keys = set({"data_source", "reward_model", "extra_info", "uid"}) & batch.non_tensor_batch.keys()

        # pop those keys for generation
        batch_keys_to_pop = ["input_ids", "attention_mask", "position_ids"]
        non_tensor_batch_keys_to_pop = set(batch.non_tensor_batch.keys()) - reward_model_keys
        rollout_config = self.config.actor_rollout_ref.rollout
        if teacher_prefix_sampling_enabled(rollout_config):
            prefix_key = teacher_prefix_dataset_key(rollout_config)
            if prefix_key not in batch.non_tensor_batch:
                raise KeyError(
                    "Dataset teacher-prefix sampling requires non-tensor "
                    f"column {prefix_key!r}."
                )
            non_tensor_batch_keys_to_pop.add(prefix_key)
        gen_batch = batch.pop(
            batch_keys=batch_keys_to_pop,
            non_tensor_batch_keys=list(non_tensor_batch_keys_to_pop),
        )

        # For agent loop, we need reward model keys to compute score.
        if self.async_rollout_mode:
            gen_batch.non_tensor_batch.update(batch.non_tensor_batch)

        return gen_batch

    def _generate_training_sequences(
        self,
        gen_batch: DataProto,
    ) -> tuple[DataProto, dict[str, float]]:
        """Generate an optional student suffix conditioned on a dataset prefix."""

        rollout_config = self.config.actor_rollout_ref.rollout
        if not teacher_prefix_sampling_enabled(rollout_config):
            if not self.async_rollout_mode:
                return self.actor_rollout_wg.generate_sequences(gen_batch), {}
            return self.async_rollout_manager.generate_sequences(gen_batch), {}

        if self.async_rollout_mode:
            raise ValueError(
                "Dataset teacher-prefix sampling currently supports only "
                "synchronous single-turn rollout."
            )
        rollout_name = str(rollout_config.get("name", "")).lower()
        if rollout_name not in {"vllm", "sglang"}:
            raise ValueError(
                "Dataset teacher-prefix sampling currently supports only "
                "vLLM and SGLang rollout backends, got "
                f"{rollout_name!r}."
            )
        multi_turn_config = rollout_config.get("multi_turn", None)
        if multi_turn_config and multi_turn_config.get("enable", False):
            raise ValueError(
                "Dataset teacher-prefix sampling currently supports only "
                "synchronous single-turn rollout."
            )
        rollout_corr_config = self.config.algorithm.get(
            "rollout_correction",
            None,
        )
        if rollout_corr_config and rollout_corr_config.get(
            "bypass_mode",
            False,
        ):
            raise ValueError(
                "Dataset teacher-prefix sampling is incompatible with "
                "rollout-correction bypass_mode because prefix rollout "
                "log-probabilities were not sampled by the rollout policy."
            )

        max_response_length = int(self.config.data.max_response_length)
        prefix_ids, prefix_mask = build_dataset_teacher_prefix(
            prompts=gen_batch,
            tokenizer=self.tokenizer,
            prefix_key=teacher_prefix_dataset_key(rollout_config),
            prefix_length=teacher_prefix_length(
                rollout_config,
                max_response_length,
            ),
            pad_token_id=int(self.tokenizer.pad_token_id),
        )
        suffix_prompts = build_student_suffix_prompts(
            prompts=gen_batch,
            teacher_prefix_ids=prefix_ids,
            teacher_prefix_mask=prefix_mask,
            pad_token_id=int(self.tokenizer.pad_token_id),
        )
        max_prefix_length = int(
            prefix_mask.detach().sum(dim=-1).max().cpu().item()
        )
        suffix_max_tokens = max(
            0,
            max_response_length - max_prefix_length,
        )
        suffix_prompts.meta_info["mopd_response_length"] = (
            suffix_max_tokens
        )
        if suffix_max_tokens <= 0:
            suffix_output = None
        elif not self.async_rollout_mode:
            suffix_output = self.actor_rollout_wg.generate_sequences(
                suffix_prompts
            )
        else:
            suffix_output = self.async_rollout_manager.generate_sequences(
                suffix_prompts
            )
        merged_output = merge_teacher_prefix_and_student_suffix(
            original_prompts=gen_batch,
            teacher_prefix_ids=prefix_ids,
            teacher_prefix_mask=prefix_mask,
            student_suffix_output=suffix_output,
            student_suffix_max_tokens=suffix_max_tokens,
            max_response_length=max_response_length,
            pad_token_id=int(self.tokenizer.pad_token_id),
        )
        if suffix_output is not None:
            merged_output.meta_info.update(suffix_output.meta_info)
        else:
            merged_output.meta_info.setdefault("timing", {})
        metrics = teacher_prefix_rollin_metrics(
            teacher_prefix_mask=merged_output.batch["teacher_prefix_mask"],
            student_suffix_mask=merged_output.batch["student_suffix_mask"],
            selected=(
                prefix_mask.detach().bool().any(dim=-1).cpu().numpy()
            ),
        )
        return merged_output, metrics

    def _attach_region_dpo_pairs(
        self,
        batch: DataProto,
    ) -> dict[str, float]:
        """Generate, score, and pack natural sibling regions for one step."""

        prompts, plan, metrics = (
            self.region_dpo_controller.build_rerollout_prompts(
                batch,
                global_step=self.global_steps,
            )
        )
        if prompts is None:
            metrics.update(
                {
                    "region_dpo/confirmed_pair_count": 0.0,
                    "region_dpo/confirmed_pair_fraction": 0.0,
                    "region_dpo/reward_margin_mean": 0.0,
                    "region_dpo/credit_token_count": 0.0,
                }
            )
            return metrics

        rerollout_output = self.actor_rollout_wg.generate_sequences(prompts)
        rerollout_timing = rerollout_output.meta_info.pop("timing", {})
        for key, value in rerollout_timing.items():
            metrics[f"region_dpo/{key}"] = float(value)
        reward_batch = build_region_dpo_reward_batch(
            batch,
            rerollout_output,
            plan,
            pad_token_id=self.region_dpo_controller.pad_token_id,
        )
        reward_tensor, _reward_extra = compute_reward(
            reward_batch,
            self.reward_fn,
        )
        rewards = (
            reward_tensor
            if reward_tensor.ndim == 1
            else reward_tensor.sum(dim=-1)
        ).detach().cpu()
        metrics.update(
            attach_region_dpo_preference_pairs(
                batch,
                rerollout_output,
                plan,
                rewards,
                points_per_rollout=(
                    self.region_dpo_controller.points_per_rollout
                ),
                pad_token_id=self.region_dpo_controller.pad_token_id,
                min_reward_margin=(
                    self.region_dpo_controller.min_reward_margin
                ),
            )
        )
        response_length = int(
            rerollout_output.batch["responses"].shape[-1]
        )
        generated_mask = rerollout_output.batch["attention_mask"][
            :, -response_length:
        ]
        metrics["region_dpo/generated_token_count"] = float(
            generated_mask.detach().sum().item()
        )
        return metrics

    def _validate(self):
        data_source_lst = []
        reward_extra_infos_dict: dict[str, list] = defaultdict(list)

        # Lists to collect samples for the table
        sample_inputs = []
        sample_outputs = []
        sample_gts = []
        sample_scores = []
        sample_turns = []
        sample_uids = []

        for test_data in self.val_dataloader:
            test_batch = DataProto.from_single_dict(test_data)

            if "uid" not in test_batch.non_tensor_batch:
                test_batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(test_batch.batch))], dtype=object
                )

            # repeat test batch
            test_batch = test_batch.repeat(
                repeat_times=self.config.actor_rollout_ref.rollout.val_kwargs.n, interleave=True
            )

            # we only do validation on rule-based rm
            if self.config.reward_model.enable and test_batch[0].non_tensor_batch["reward_model"]["style"] == "model":
                return {}

            # Store original inputs
            input_ids = test_batch.batch["input_ids"]
            # TODO: Can we keep special tokens except for padding tokens?
            input_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in input_ids]
            sample_inputs.extend(input_texts)
            sample_uids.extend(test_batch.non_tensor_batch["uid"])

            ground_truths = [
                item.non_tensor_batch.get("reward_model", {}).get("ground_truth", None) for item in test_batch
            ]
            sample_gts.extend(ground_truths)

            test_gen_batch = self._get_gen_batch(test_batch)
            test_gen_batch.meta_info = {
                "eos_token_id": self.tokenizer.eos_token_id,
                "pad_token_id": self.tokenizer.pad_token_id,
                "recompute_log_prob": False,
                "do_sample": self.config.actor_rollout_ref.rollout.val_kwargs.do_sample,
                "validate": True,
                "global_steps": self.global_steps,
            }
            print(f"test_gen_batch meta info: {test_gen_batch.meta_info}")

            # pad to be divisible by dp_size
            size_divisor = (
                self.actor_rollout_wg.world_size
                if not self.async_rollout_mode
                else self.config.actor_rollout_ref.rollout.agent.num_workers
            )
            test_gen_batch_padded, pad_size = pad_dataproto_to_divisor(test_gen_batch, size_divisor)
            if not self.async_rollout_mode:
                test_output_gen_batch_padded = self.actor_rollout_wg.generate_sequences(test_gen_batch_padded)
            else:
                test_output_gen_batch_padded = self.async_rollout_manager.generate_sequences(test_gen_batch_padded)

            # unpad
            test_output_gen_batch = unpad_dataproto(test_output_gen_batch_padded, pad_size=pad_size)

            print("validation generation end")

            # Store generated outputs
            output_ids = test_output_gen_batch.batch["responses"]
            output_texts = [self.tokenizer.decode(ids, skip_special_tokens=True) for ids in output_ids]
            sample_outputs.extend(output_texts)

            test_batch = test_batch.union(test_output_gen_batch)
            test_batch.meta_info["validate"] = True

            # evaluate using reward_function
            if self.val_reward_fn is None:
                raise ValueError("val_reward_fn must be provided for validation.")
            result = self.val_reward_fn(test_batch, return_dict=True)
            reward_tensor = result["reward_tensor"]
            scores = reward_tensor.sum(-1).cpu().tolist()
            sample_scores.extend(scores)

            reward_extra_infos_dict["reward"].extend(scores)
            if "reward_extra_info" in result:
                for key, lst in result["reward_extra_info"].items():
                    reward_extra_infos_dict[key].extend(lst)

            # collect num_turns of each prompt
            if "__num_turns__" in test_batch.non_tensor_batch:
                sample_turns.append(test_batch.non_tensor_batch["__num_turns__"])

            data_source_lst.append(test_batch.non_tensor_batch.get("data_source", ["unknown"] * reward_tensor.shape[0]))

        self._maybe_log_val_generations(inputs=sample_inputs, outputs=sample_outputs, scores=sample_scores)

        # dump generations
        val_data_dir = self.config.trainer.get("validation_data_dir", None)
        if val_data_dir:
            self._dump_generations(
                inputs=sample_inputs,
                outputs=sample_outputs,
                gts=sample_gts,
                scores=sample_scores,
                reward_extra_infos_dict=reward_extra_infos_dict,
                dump_path=val_data_dir,
            )

        for key_info, lst in reward_extra_infos_dict.items():
            assert len(lst) == 0 or len(lst) == len(sample_scores), f"{key_info}: {len(lst)=}, {len(sample_scores)=}"

        data_sources = np.concatenate(data_source_lst, axis=0)

        data_src2var2metric2val = process_validation_metrics(data_sources, sample_uids, reward_extra_infos_dict)
        metric_dict = {}
        for data_source, var2metric2val in data_src2var2metric2val.items():
            core_var = "acc" if "acc" in var2metric2val else "reward"
            for var_name, metric2val in var2metric2val.items():
                n_max = max([int(name.split("@")[-1].split("/")[0]) for name in metric2val.keys()])
                for metric_name, metric_val in metric2val.items():
                    if (
                        (var_name == core_var)
                        and any(metric_name.startswith(pfx) for pfx in ["mean", "maj", "best"])
                        and (f"@{n_max}" in metric_name)
                    ):
                        metric_sec = "val-core"
                    else:
                        metric_sec = "val-aux"
                    pfx = f"{metric_sec}/{data_source}/{var_name}/{metric_name}"
                    metric_dict[pfx] = metric_val

        if len(sample_turns) > 0:
            sample_turns = np.concatenate(sample_turns)
            metric_dict["val-aux/num_turns/min"] = sample_turns.min()
            metric_dict["val-aux/num_turns/max"] = sample_turns.max()
            metric_dict["val-aux/num_turns/mean"] = sample_turns.mean()

        return metric_dict

    def init_workers(self):
        """Initialize distributed training workers using Ray backend.

        Creates:
        1. Ray resource pools from configuration
        2. Worker groups for each role (actor, critic, etc.)
        """
        self.resource_pool_manager.create_resource_pool()

        self.resource_pool_to_cls = {pool: {} for pool in self.resource_pool_manager.resource_pool_dict.values()}

        # create actor and rollout
        if self.hybrid_engine:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.ActorRollout)
            actor_rollout_cls = RayClassWithInitArgs(
                cls=self.role_worker_mapping[Role.ActorRollout],
                config=self.config.actor_rollout_ref,
                role=str(Role.ActorRollout),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.ActorRollout)] = actor_rollout_cls
        else:
            raise NotImplementedError

        # create critic
        if self.use_critic:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.Critic)
            critic_cfg = omega_conf_to_dataclass(self.config.critic)
            critic_cls = RayClassWithInitArgs(cls=self.role_worker_mapping[Role.Critic], config=critic_cfg)
            self.resource_pool_to_cls[resource_pool][str(Role.Critic)] = critic_cls

        # create reference policy if needed
        if self.use_reference_policy:
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RefPolicy)
            ref_policy_cls = RayClassWithInitArgs(
                self.role_worker_mapping[Role.RefPolicy],
                config=self.config.actor_rollout_ref,
                role=str(Role.RefPolicy),
            )
            self.resource_pool_to_cls[resource_pool][str(Role.RefPolicy)] = ref_policy_cls

        # create a reward model if reward_fn is None
        if self.use_rm:
            # we create a RM here
            resource_pool = self.resource_pool_manager.get_resource_pool(Role.RewardModel)
            rm_cls = RayClassWithInitArgs(self.role_worker_mapping[Role.RewardModel], config=self.config.reward_model)
            self.resource_pool_to_cls[resource_pool][str(Role.RewardModel)] = rm_cls

        # initialize WorkerGroup
        # NOTE: if you want to use a different resource pool for each role, which can support different parallel size,
        # you should not use `create_colocated_worker_cls`.
        # Instead, directly pass different resource pool to different worker groups.
        # See https://github.com/volcengine/verl/blob/master/examples/ray/tutorial.ipynb for more information.
        all_wg = {}
        wg_kwargs = {}  # Setting up kwargs for RayWorkerGroup
        if OmegaConf.select(self.config.trainer, "ray_wait_register_center_timeout") is not None:
            wg_kwargs["ray_wait_register_center_timeout"] = self.config.trainer.ray_wait_register_center_timeout
        if OmegaConf.select(self.config.global_profiler, "steps") is not None:
            wg_kwargs["profile_steps"] = OmegaConf.select(self.config.global_profiler, "steps")
            # Only require nsight worker options when tool is nsys
            if OmegaConf.select(self.config.global_profiler, "tool") == "nsys":
                assert (
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                    is not None
                ), "worker_nsight_options must be set when using nsys with profile_steps"
                wg_kwargs["worker_nsight_options"] = OmegaConf.to_container(
                    OmegaConf.select(self.config.global_profiler.global_tool_config.nsys, "worker_nsight_options")
                )
        wg_kwargs["device_name"] = self.device_name

        pool_workers = {}
        pool_names = {pool: name for name, pool in self.resource_pool_manager.resource_pool_dict.items()}
        ordered_pools = sorted(
            self.resource_pool_to_cls,
            key=lambda pool: pool_names[pool] in self.resource_pool_manager.shared_pool_spec,
        )
        for resource_pool in ordered_pools:
            class_dict = self.resource_pool_to_cls[resource_pool]
            pool_name = pool_names[resource_pool]
            shared = self.resource_pool_manager.shared_pool_spec.get(pool_name)
            if shared is not None:
                source_name, gpu_ids = shared
                source_pool = self.resource_pool_manager.resource_pool_dict[source_name]
                bind_shared_ref_pool(resource_pool, source_pool, pool_workers[source_name], gpu_ids)
            worker_dict_cls = create_colocated_worker_cls(class_dict=class_dict)
            wg_dict = self.ray_worker_group_cls(
                resource_pool=resource_pool,
                ray_cls_with_init=worker_dict_cls,
                **wg_kwargs,
            )
            pool_workers[pool_name] = wg_dict
            if shared is not None:
                verify_shared_ref_workers(wg_dict, gpu_ids)
            spawn_wg = wg_dict.spawn(prefix_set=class_dict.keys())
            all_wg.update(spawn_wg)

        if self.use_critic:
            self.critic_wg = all_wg[str(Role.Critic)]
            self.critic_wg.init_model()

        if self.use_reference_policy and not self.ref_in_actor:
            self.ref_policy_wg = all_wg[str(Role.RefPolicy)]
            self.ref_policy_wg.init_model()
            if self.resource_pool_manager.shared_pool_spec:
                self.ref_policy_wg.release_shared_ref_cache()

        self.rm_wg = None
        # initalization of rm_wg will be deprecated in the future
        if self.use_rm:
            self.rm_wg = all_wg[str(Role.RewardModel)]
            self.rm_wg.init_model()

        # we should create rollout at the end so that vllm can have a better estimation of kv cache memory
        self.actor_rollout_wg = all_wg[str(Role.ActorRollout)]
        self.actor_rollout_wg.init_model()

        # create async rollout manager and request scheduler
        self.async_rollout_mode = False
        if self.config.actor_rollout_ref.rollout.mode == "async":
            from verl.experimental.agent_loop import AgentLoopManager

            self.async_rollout_mode = True
            self.async_rollout_manager = AgentLoopManager(
                config=self.config, worker_group=self.actor_rollout_wg, rm_wg=self.rm_wg
            )

    def _save_checkpoint(self) -> str:
        from verl.utils.fs import local_mkdir_safe

        # path: given_path + `/global_step_{global_steps}` + `/actor`
        local_global_step_folder = os.path.join(
            self.config.trainer.default_local_dir, f"global_step_{self.global_steps}"
        )
        if self.huggingface_checkpoint.includes_step(self.global_steps):
            clear_checkpoint_upload_receipt(local_global_step_folder)

        print(f"local_global_step_folder: {local_global_step_folder}")
        actor_local_path = os.path.join(local_global_step_folder, "actor")

        actor_remote_path = (
            None
            if self.config.trainer.default_hdfs_dir is None
            else os.path.join(self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", "actor")
        )

        remove_previous_ckpt_in_save = self.config.trainer.get("remove_previous_ckpt_in_save", False)
        if remove_previous_ckpt_in_save:
            print(
                "Warning: remove_previous_ckpt_in_save is deprecated,"
                + " set max_actor_ckpt_to_keep=1 and max_critic_ckpt_to_keep=1 instead"
            )
        max_actor_ckpt_to_keep = (
            self.config.trainer.get("max_actor_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )
        max_critic_ckpt_to_keep = (
            self.config.trainer.get("max_critic_ckpt_to_keep", None) if not remove_previous_ckpt_in_save else 1
        )

        self.actor_rollout_wg.save_checkpoint(
            actor_local_path, actor_remote_path, self.global_steps, max_ckpt_to_keep=max_actor_ckpt_to_keep
        )

        if self.use_critic:
            critic_local_path = os.path.join(local_global_step_folder, str(Role.Critic))
            critic_remote_path = (
                None
                if self.config.trainer.default_hdfs_dir is None
                else os.path.join(
                    self.config.trainer.default_hdfs_dir, f"global_step_{self.global_steps}", str(Role.Critic)
                )
            )
            self.critic_wg.save_checkpoint(
                critic_local_path, critic_remote_path, self.global_steps, max_ckpt_to_keep=max_critic_ckpt_to_keep
            )

        # save dataloader
        local_mkdir_safe(local_global_step_folder)
        dataloader_local_path = os.path.join(local_global_step_folder, "data.pt")
        dataloader_state_dict = self.train_dataloader.state_dict()
        torch.save(dataloader_state_dict, dataloader_local_path)
        if self.domain_budget_controller.enabled:
            controller_path = os.path.join(
                local_global_step_folder, "domain_budgeting_state.json"
            )
            with open(controller_path, "w", encoding="utf-8") as handle:
                json.dump(
                    self.domain_budget_controller.state_dict(),
                    handle,
                    indent=2,
                    sort_keys=True,
                )

        # latest checkpointed iteration tracker (for atomic usage)
        local_latest_checkpointed_iteration = os.path.join(
            self.config.trainer.default_local_dir, "latest_checkpointed_iteration.txt"
        )
        with open(local_latest_checkpointed_iteration, "w") as f:
            f.write(str(self.global_steps))
        return local_global_step_folder

    def _load_checkpoint(self) -> str | None:
        if self.config.trainer.resume_mode == "disable":
            # NOTE: while there is no checkpoint to load, we still need to offload the model and optimizer to CPU
            self.actor_rollout_wg.load_checkpoint(None)
            return None

        # load from hdfs
        if self.config.trainer.default_hdfs_dir is not None:
            raise NotImplementedError("load from hdfs is not implemented yet")
        else:
            checkpoint_folder = self.config.trainer.default_local_dir  # TODO: check path
            if not os.path.isabs(checkpoint_folder):
                working_dir = os.getcwd()
                checkpoint_folder = os.path.join(working_dir, checkpoint_folder)
            global_step_folder = find_latest_ckpt_path(checkpoint_folder)  # None if no latest

        # find global_step_folder
        if self.config.trainer.resume_mode == "auto":
            if global_step_folder is None:
                print("Training from scratch")
                self.actor_rollout_wg.load_checkpoint(None)
                return None
        else:
            if self.config.trainer.resume_mode == "resume_path":
                assert isinstance(self.config.trainer.resume_from_path, str), "resume ckpt must be str type"
                assert "global_step_" in self.config.trainer.resume_from_path, (
                    "resume ckpt must specify the global_steps"
                )
                global_step_folder = self.config.trainer.resume_from_path
                if not os.path.isabs(global_step_folder):
                    working_dir = os.getcwd()
                    global_step_folder = os.path.join(working_dir, global_step_folder)
        print(f"Load from checkpoint folder: {global_step_folder}")
        # set global step
        self.global_steps = int(global_step_folder.split("global_step_")[-1])

        print(f"Setting global step to {self.global_steps}")
        print(f"Resuming from {global_step_folder}")

        actor_path = os.path.join(global_step_folder, "actor")
        critic_path = os.path.join(global_step_folder, str(Role.Critic))
        # load actor
        self.actor_rollout_wg.load_checkpoint(
            actor_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
        )
        # load critic
        if self.use_critic:
            self.critic_wg.load_checkpoint(
                critic_path, del_local_after_load=self.config.trainer.del_local_ckpt_after_load
            )

        # load dataloader,
        # TODO: from remote not implemented yet
        dataloader_local_path = os.path.join(global_step_folder, "data.pt")
        if os.path.exists(dataloader_local_path):
            dataloader_state_dict = torch.load(dataloader_local_path, weights_only=False)
            self.train_dataloader.load_state_dict(dataloader_state_dict)
        elif self.domain_budget_controller.enabled:
            raise FileNotFoundError(
                "Dynamic domain budgeting cannot resume without dataloader state: "
                f"{dataloader_local_path}."
            )
        else:
            print(f"Warning: No dataloader state found at {dataloader_local_path}, will start from scratch")
        if self.domain_budget_controller.enabled:
            controller_path = os.path.join(
                global_step_folder, "domain_budgeting_state.json"
            )
            if os.path.exists(controller_path):
                with open(controller_path, encoding="utf-8") as handle:
                    self.domain_budget_controller.load_state_dict(json.load(handle))
                self._domain_budget_checkpoint_restored = True
                self._sync_domain_budget_sampler()
            else:
                raise FileNotFoundError(
                    "Dynamic domain budgeting cannot resume without controller "
                    f"state: {controller_path}."
                )
        return global_step_folder

    def _schedule_huggingface_model_upload(
        self,
        checkpoint_dir: str,
        step: int,
    ) -> None:
        if self.huggingface_uploader is None:
            return
        if not self.huggingface_uploader.schedule(checkpoint_dir, step):
            print(
                "Hugging Face model upload already completed or queued for "
                f"step {step}; skipping duplicate upload."
            )
            return
        print(
            "Hugging Face model upload queued in the background for "
            f"step {step}."
        )

    def _wait_for_huggingface_model_uploads(self) -> None:
        if self.huggingface_uploader is None:
            return
        print("Training loop exited; waiting for background Hugging Face uploads.")
        for result in self.huggingface_uploader.wait():
            print(
                "Hugging Face model upload completed for "
                f"step {result.step}: {result.commit_url}"
            )

    def _start_profiling(self, do_profile: bool) -> None:
        """Start profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.start_profile(role="e2e", profile_step=self.global_steps)
            if self.use_reference_policy:
                self.ref_policy_wg.start_profile(profile_step=self.global_steps)
            if self.use_critic:
                self.critic_wg.start_profile(profile_step=self.global_steps)
            if self.use_rm:
                self.rm_wg.start_profile(profile_step=self.global_steps)

    def _stop_profiling(self, do_profile: bool) -> None:
        """Stop profiling for all worker groups if profiling is enabled."""
        if do_profile:
            self.actor_rollout_wg.stop_profile()
            if self.use_reference_policy:
                self.ref_policy_wg.stop_profile()
            if self.use_critic:
                self.critic_wg.stop_profile()
            if self.use_rm:
                self.rm_wg.stop_profile()

    def _balance_batch(self, batch: DataProto, metrics, logging_prefix="global_seqlen", keep_minibatch=False):
        """Reorder the data on single controller such that each dp rank gets similar total tokens"""
        attention_mask = batch.batch["attention_mask"]
        batch_size = attention_mask.shape[0]
        global_seqlen_lst = batch.batch["attention_mask"].view(batch_size, -1).sum(-1)  # (train_batch_size,)
        global_seqlen_lst = calculate_workload(global_seqlen_lst)
        world_size = self.actor_rollout_wg.world_size
        if keep_minibatch:
            # Decouple the DP balancing and mini-batching.
            minibatch_size = self.config.actor_rollout_ref.actor.get("ppo_mini_batch_size")
            minibatch_num = len(global_seqlen_lst) // minibatch_size
            global_partition_lst = [[] for _ in range(world_size)]
            for i in range(minibatch_num):
                rearrange_minibatch_lst = get_seqlen_balanced_partitions(
                    global_seqlen_lst[i * minibatch_size : (i + 1) * minibatch_size],
                    k_partitions=world_size,
                    equal_size=True,
                )
                for j, part in enumerate(rearrange_minibatch_lst):
                    global_partition_lst[j].extend([x + minibatch_size * i for x in part])
        else:
            global_partition_lst = get_seqlen_balanced_partitions(
                global_seqlen_lst, k_partitions=world_size, equal_size=True
            )
        # Place smaller micro-batches at both ends to reduce the bubbles in pipeline parallel.
        for idx, partition in enumerate(global_partition_lst):
            partition.sort(key=lambda x: (global_seqlen_lst[x], x))
            ordered_partition = partition[::2] + partition[1::2][::-1]
            global_partition_lst[idx] = ordered_partition
        # reorder based on index. The data will be automatically equally partitioned by dispatch function
        global_idx = torch.tensor([j for partition in global_partition_lst for j in partition])
        batch.reorder(global_idx)
        global_balance_stats = log_seqlen_unbalance(
            seqlen_list=global_seqlen_lst, partitions=global_partition_lst, prefix=logging_prefix
        )
        metrics.update(global_balance_stats)

    def fit(self) -> None:
        """Run training and always drain background model uploads on exit."""

        training_error: BaseException | None = None
        try:
            self._fit_impl()
        except BaseException as exc:
            training_error = exc
            raise
        finally:
            try:
                self._wait_for_huggingface_model_uploads()
            except Exception as upload_error:
                if training_error is None:
                    raise
                print(
                    "A background Hugging Face model upload also failed while "
                    "preserving the original training error: "
                    f"{upload_error!r}."
                )

    def _fit_impl(self) -> None:
        """
        The training loop of PPO.
        The driver process only need to call the compute functions of the worker group through RPC
        to construct the PPO dataflow.
        The light-weight advantage computation is done on the driver process.
        """
        from omegaconf import OmegaConf

        from verl.utils.tracking import Tracking

        logger = Tracking(
            project_name=self.config.trainer.project_name,
            experiment_name=self.config.trainer.experiment_name,
            default_backend=self.config.trainer.logger,
            config=OmegaConf.to_container(self.config, resolve=True),
        )
        self.mopd_audit_logger = MOPDAuditLogger(self.config, tokenizer=self.tokenizer)

        self.global_steps = 0

        if self.huggingface_uploader is not None:
            for retained_step in self.huggingface_uploader.schedule_retained(
                self.config.trainer.default_local_dir
            ):
                print(
                    "Retrying retained Hugging Face model upload for "
                    f"step {retained_step}."
                )

        # load checkpoint before doing anything
        resumed_checkpoint_dir = self._load_checkpoint()
        if (
            resumed_checkpoint_dir is not None
            and self.huggingface_checkpoint.includes_step(self.global_steps)
        ):
            print(
                "Checking pending Hugging Face upload for resumed checkpoint "
                f"at step {self.global_steps}."
            )
            self._schedule_huggingface_model_upload(
                resumed_checkpoint_dir,
                self.global_steps,
            )

        # perform validation before training
        # currently, we only support validation using the reward_function.
        if self.val_reward_fn is not None and self.config.trainer.get("val_before_train", True):
            val_metrics = self._validate()
            assert val_metrics, f"{val_metrics=}"
            pprint(f"Initial validation metrics: {val_metrics}")
            budget_metrics = self.domain_budget_controller.metrics()
            if not self._domain_budget_checkpoint_restored:
                self.domain_budget_controller.observe_validation(
                    val_metrics, self.global_steps
                )
                budget_metrics = self.domain_budget_controller.metrics()
                if self.domain_budget_controller.enabled:
                    self._sync_domain_budget_sampler()
            val_metrics.update(
                self.mopd_audit_logger.log_validation_metrics(val_metrics, self.global_steps)
            )
            val_metrics.update(budget_metrics)
            logger.log(
                data=self.mopd_audit_logger.filter_tensorboard_metrics(val_metrics),
                step=self.global_steps,
            )
            if self.config.trainer.get("val_only", False):
                return

        if self.config.actor_rollout_ref.rollout.get("skip_rollout", False):
            rollout_skip = RolloutSkip(self.config, self.actor_rollout_wg)
            rollout_skip.wrap_generate_sequences()

        # add tqdm
        progress_bar = tqdm(total=self.total_training_steps, initial=self.global_steps, desc="Training Progress")

        # we start from step 1
        self.global_steps += 1
        last_val_metrics = None
        self.max_steps_duration = 0

        prev_step_profile = False
        curr_step_profile = (
            self.global_steps in self.config.global_profiler.steps
            if self.config.global_profiler.steps is not None
            else False
        )
        next_step_profile = False

        for epoch in range(self.config.trainer.total_epochs):
            for batch_dict in self.train_dataloader:
                metrics = {}
                timing_raw = {}

                with marked_timer("start_profile", timing_raw):
                    self._start_profiling(
                        not prev_step_profile and curr_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                batch: DataProto = DataProto.from_single_dict(batch_dict)

                # add uid to batch
                batch.non_tensor_batch["uid"] = np.array(
                    [str(uuid.uuid4()) for _ in range(len(batch.batch))], dtype=object
                )

                gen_batch = self._get_gen_batch(batch)

                # pass global_steps to trace
                gen_batch.meta_info["global_steps"] = self.global_steps
                gen_batch.meta_info["do_sample"] = self.config.actor_rollout_ref.rollout.do_sample
                gen_batch_output = gen_batch.repeat(
                    repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True
                )

                is_last_step = self.global_steps >= self.total_training_steps
                with marked_timer("step", timing_raw):
                    # generate a batch
                    with marked_timer("gen", timing_raw, color="red"):
                        gen_batch_output, teacher_prefix_metrics = (
                            self._generate_training_sequences(
                                gen_batch_output
                            )
                        )
                        metrics.update(teacher_prefix_metrics)

                        timing_raw.update(gen_batch_output.meta_info["timing"])
                        gen_batch_output.meta_info.pop("timing", None)

                    if self.config.algorithm.adv_estimator == AdvantageEstimator.REMAX:
                        if self.reward_fn is None:
                            raise ValueError("A reward_fn is required for REMAX advantage estimation.")

                        with marked_timer("gen_max", timing_raw, color="purple"):
                            gen_baseline_batch = deepcopy(gen_batch)
                            gen_baseline_batch.meta_info["do_sample"] = False
                            if not self.async_rollout_mode:
                                gen_baseline_output = self.actor_rollout_wg.generate_sequences(gen_baseline_batch)
                            else:
                                gen_baseline_output = self.async_rollout_manager.generate_sequences(gen_baseline_batch)
                            batch = batch.union(gen_baseline_output)
                            # compute reward model score on batch
                            rm_scores = None
                            if self.use_rm and "rm_scores" not in batch.batch.keys():
                                rm_scores = self.rm_wg.compute_rm_score(batch)
                                batch = batch.union(rm_scores)
                            reward_baseline_tensor, _ = compute_reward(batch, self.reward_fn)
                            reward_baseline_tensor = reward_baseline_tensor.sum(dim=-1)

                            keys_to_pop = set(gen_baseline_output.batch.keys())
                            if rm_scores is not None:
                                keys_to_pop.update(rm_scores.batch.keys())
                            batch.pop(batch_keys=list(keys_to_pop))

                            batch.batch["reward_baselines"] = reward_baseline_tensor

                            del rm_scores, gen_baseline_batch, gen_baseline_output
                    # repeat to align with repeated responses in rollout
                    batch = batch.repeat(repeat_times=self.config.actor_rollout_ref.rollout.n, interleave=True)
                    batch = batch.union(gen_batch_output)

                    if "response_mask" not in batch.batch.keys():
                        batch.batch["response_mask"] = compute_response_mask(batch)
                    audit_config = self.config.get("mopd_audit", {})
                    if bool(
                        audit_config.get(
                            "structure_token_loss_weighting_enabled",
                            False,
                        )
                    ):
                        from mopd_verl.domain_gradient.structure_positions import (
                            attach_structure_position_mask,
                        )

                        attach_structure_position_mask(
                            batch,
                            self.tokenizer,
                            audit_config,
                        )
                    from mopd_verl.domain_gradient.answer_state import (
                        answer_state_enabled,
                        attach_answer_state_directions,
                    )

                    if answer_state_enabled(audit_config):
                        # Answer-state gating: verify every candidate answer and give each pool position the
                        # direction its verified state wants; the actor keeps ×W only where the teacher's push
                        # agrees. Attached before DP balancing so it follows the row reordering.
                        with marked_timer("answer_state", timing_raw, color="cyan"):
                            metrics.update(
                                attach_answer_state_directions(batch, self.tokenizer, audit_config)
                            )
                    if self.region_dpo_controller.enabled:
                        with marked_timer(
                            "region_dpo_rerollout",
                            timing_raw,
                            color="magenta",
                        ):
                            metrics.update(self._attach_region_dpo_pairs(batch))
                    # Balance the number of valid tokens across DP ranks.
                    # NOTE: This usually changes the order of data in the `batch`,
                    # which won't affect the advantage calculation (since it's based on uid),
                    # but might affect the loss calculation (due to the change of mini-batching).
                    if self.config.trainer.balance_batch:
                        self._balance_batch(batch, metrics=metrics)

                    # compute global_valid tokens
                    batch.meta_info["global_token_num"] = torch.sum(batch.batch["attention_mask"], dim=-1).tolist()
                    policy_loss_config = self.config.actor_rollout_ref.actor.policy_loss
                    if uses_eopd_loss(policy_loss_config):
                        batch.meta_info["topk_distill_support_source"] = "teacher"
                        batch.meta_info["teacher_topk_k"] = eopd_topk_k(
                            policy_loss_config
                        )
                        batch.meta_info.pop("student_topk_k", None)
                    elif uses_topk_distill_loss(policy_loss_config):
                        support_source = topk_distill_support_source(policy_loss_config)
                        batch.meta_info["topk_distill_support_source"] = support_source
                        if support_source == TOPK_SUPPORT_SOURCE_STUDENT:
                            batch.meta_info["student_topk_k"] = topk_distill_k(policy_loss_config)
                            batch.meta_info.pop("teacher_topk_k", None)
                        else:
                            batch.meta_info["teacher_topk_k"] = topk_distill_k(policy_loss_config)
                            batch.meta_info.pop("student_topk_k", None)
                    elif (
                        self.mopd_audit_logger.should_log_topk_teacher_student_cross_entropy_vocab(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_response_level(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_candidate_occurrence(
                            self.global_steps
                        )
                    ):
                        batch.meta_info["topk_distill_support_source"] = "teacher"
                        batch.meta_info["teacher_topk_k"] = (
                            self.mopd_audit_logger.topk_teacher_student_cross_entropy_k
                        )
                        batch.meta_info.pop("student_topk_k", None)
                    else:
                        batch.meta_info["topk_distill_support_source"] = "teacher"
                        batch.meta_info.pop("teacher_topk_k", None)
                        batch.meta_info.pop("student_topk_k", None)
                    batch.meta_info["mopd_compute_teacher_entropy"] = bool(
                        uses_eopd_loss(policy_loss_config)
                        or token_baseline_requires_teacher_entropy(
                            policy_loss_config
                        )
                        or (
                            self.mopd_audit_logger.control_token_online_selection_enabled
                            and TOP_TEACHER_CONFIDENCE_STUDENT_ENTROPY_SELECTION_MODE
                            in self.mopd_audit_logger.control_token_online_selection_mode_by_domain.values()
                        )
                        or self.mopd_audit_logger.should_log_entropy(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_entropy_vocab_vector(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_response_level(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_candidate_occurrence(
                            self.global_steps
                        )
                    )
                    batch.meta_info["mopd_return_configured_token_loss"] = bool(
                        self.mopd_audit_logger.enabled
                        or self.domain_budget_controller.enabled
                    )
                    batch.meta_info["mopd_return_applied_token_weight"] = bool(
                        self.mopd_audit_logger.should_log_candidate_occurrence(
                            self.global_steps
                        )
                    )
                    batch.meta_info[
                        "mopd_configured_token_loss_name"
                    ] = configured_token_loss_name(policy_loss_config)
                    batch.meta_info[
                        "mopd_configured_token_loss_epoch_reduction"
                    ] = "mean"
                    batch.meta_info["mopd_configured_token_loss_epoch_count"] = int(
                        self.config.actor_rollout_ref.actor.get("ppo_epochs", 1)
                    )

                    with marked_timer("reward", timing_raw, color="yellow"):
                        # compute reward model score
                        if self.use_rm and "rm_scores" not in batch.batch.keys():
                            reward_tensor = self.rm_wg.compute_rm_score(batch)
                            batch = batch.union(reward_tensor)

                        if self.config.reward_model.launch_reward_fn_async:
                            future_reward = compute_reward_async.remote(
                                data=batch, config=self.config, tokenizer=self.tokenizer
                            )
                        else:
                            reward_tensor, reward_extra_infos_dict = compute_reward(batch, self.reward_fn)

                    # Operating Mode Selection:
                    # - Bypass mode: Sets old_log_probs = rollout_log_probs (2 policies: π_rollout, π_θ)
                    # - Decoupled mode: Recomputes old_log_probs as proximal anchor (3 policies: π_rollout, π_old, π_θ)
                    #   Note: π_old computed once per data batch, serves as stable reference during mini-batch updates
                    rollout_corr_config = self.config.algorithm.get("rollout_correction", None)
                    bypass_recomputing_logprobs = rollout_corr_config and rollout_corr_config.get("bypass_mode", False)
                    if bypass_recomputing_logprobs:  # Use `rollout_log_probs`
                        from verl.trainer.ppo.rollout_corr_helper import apply_rollout_correction

                        apply_rollout_correction(
                            batch=batch,
                            rollout_corr_config=rollout_corr_config,
                            policy_loss_config=self.config.actor_rollout_ref.actor.policy_loss,
                        )
                    else:  # Recompute old_log_probs
                        with marked_timer("old_log_prob", timing_raw, color="blue"):
                            old_log_prob = self.actor_rollout_wg.compute_log_prob(batch)
                            entropys = old_log_prob.batch["entropys"]
                            response_masks = batch.batch["response_mask"]
                            loss_agg_mode = self.config.actor_rollout_ref.actor.loss_agg_mode
                            entropy_agg = agg_loss(
                                loss_mat=entropys, loss_mask=response_masks, loss_agg_mode=loss_agg_mode
                            )
                            old_log_prob_metrics = {"actor/entropy": entropy_agg.detach().item()}
                            metrics.update(old_log_prob_metrics)
                            old_log_prob.batch["student_entropy"] = entropys
                            old_log_prob.batch.pop("entropys")
                            if (
                                "rollout_log_probs" in batch.batch
                                and "teacher_prefix_mask" in batch.batch
                            ):
                                batch.batch["rollout_log_probs"] = (
                                    fill_teacher_prefix_rollout_log_probs(
                                        rollout_log_probs=batch.batch[
                                            "rollout_log_probs"
                                        ],
                                        old_log_probs=old_log_prob.batch[
                                            "old_log_probs"
                                        ],
                                        teacher_prefix_mask=batch.batch[
                                            "teacher_prefix_mask"
                                        ],
                                    )
                                )
                            batch = batch.union(old_log_prob)
                            if "rollout_log_probs" in batch.batch.keys():
                                # TODO: we may want to add diff of probs too.
                                from verl.utils.debug.metrics import calculate_debug_metrics

                                original_response_mask = batch.batch[
                                    "response_mask"
                                ]
                                if "student_suffix_mask" in batch.batch:
                                    batch.batch["response_mask"] = batch.batch[
                                        "student_suffix_mask"
                                    ]
                                try:
                                    metrics.update(
                                        calculate_debug_metrics(batch)
                                    )
                                finally:
                                    batch.batch["response_mask"] = (
                                        original_response_mask
                                    )

                    assert "old_log_probs" in batch.batch, f'"old_log_prob" not in {batch.batch.keys()=}'

                    if self.use_reference_policy:
                        # compute reference log_prob
                        with marked_timer(str(Role.RefPolicy), timing_raw, color="olive"):
                            # Get apply_chat_template_kwargs from config if available
                            apply_chat_template_kwargs = self.config.data.get(
                                "apply_chat_template_kwargs", {}
                            )

                            # Context distillation: generate critiques and re-tokenize with critique-augmented prompts
                            if self.use_context_distillation:
                                from verl.trainer.ppo.ref_input_utils import prepare_critique_distillation_inputs
                                
                                batch = prepare_critique_distillation_inputs(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    critique_vllm_url=self.critique_vllm_url,
                                    critique_model=self.critique_model,
                                    critique_prompt_template=None,
                                    ref_apply_chat_template_kwargs=apply_chat_template_kwargs,
                                    max_critique_tokens=self.max_critique_tokens,
                                    critique_temperature=self.critique_temperature,
                                    critique_top_p=self.critique_top_p,
                                )

                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                            # Ref solution distillation: use ref_solution from dataset as teacher context
                            elif self.use_ref_solution_distillation:
                                from verl.trainer.ppo.ref_input_utils import (
                                    prepare_ref_model_inputs_based_on_correct_solution,
                                )

                                batch = prepare_ref_model_inputs_based_on_correct_solution(
                                    batch=batch,
                                    tokenizer=self.tokenizer,
                                    apply_chat_template_kwargs=apply_chat_template_kwargs,
                                )

                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                            # If ref model uses different tokenizer/prompt template, re-tokenize inputs for ref model
                            elif self.use_ref_retokenization:
                                from verl.trainer.ppo.ref_input_utils import prepare_ref_model_inputs
                                
                                batch = prepare_ref_model_inputs(
                                    batch=batch,
                                    ref_tokenizer=self.ref_tokenizer,
                                    apply_chat_template_kwargs=apply_chat_template_kwargs,
                                )
                                
                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)
                            
                            else:
                                # Standard ref model log prob computation
                                if not self.ref_in_actor:
                                    ref_log_prob = self.ref_policy_wg.compute_ref_log_prob(batch)
                                else:
                                    ref_log_prob = self.actor_rollout_wg.compute_ref_log_prob(batch)
                                batch = batch.union(ref_log_prob)

                    if self.resource_pool_manager.shared_pool_spec:
                        with marked_timer("ref_cache_release", timing_raw, color="green"):
                            self.ref_policy_wg.release_shared_ref_cache()

                    if "ref_log_prob" in batch.batch:
                        batch.batch["math_teacher_log_prob"] = batch.batch["ref_log_prob"]

                    # A second reference model remains the code teacher when
                    # configured. This is independent of ExOPD's frozen
                    # initial-student reference on the actor worker.
                    if self.ref_base_model_path is not None:
                        with marked_timer("code_teacher_log_prob", timing_raw, color="green"):
                            if not self.ref_in_actor:
                                code_teacher = self.ref_policy_wg.compute_base_ref_log_prob(batch)
                            else:
                                code_teacher = self.actor_rollout_wg.compute_base_ref_log_prob(batch)
                            batch = batch.union(code_teacher)
                            batch.batch["code_teacher_log_prob"] = batch.batch["base_ref_log_prob"]

                    # G-OPD/ExOPD use this frozen reference log-probability.
                    # It is commonly the initial student, but may be any
                    # explicitly configured G-OPD reference checkpoint.
                    if self.base_model_path is not None:
                        with marked_timer("base_log_probs", timing_raw, color="green"):
                            ref_input_tensors = {}
                            if "ref_input_ids" in batch.batch:
                                ref_input_tensors["ref_input_ids"] = batch.batch.pop("ref_input_ids")
                            if "ref_attention_mask" in batch.batch:
                                ref_input_tensors["ref_attention_mask"] = batch.batch.pop("ref_attention_mask")
                            if "ref_position_ids" in batch.batch:
                                ref_input_tensors["ref_position_ids"] = batch.batch.pop("ref_position_ids")

                            base_log_prob = self.actor_rollout_wg.compute_base_log_prob(batch)
                            batch = batch.union(base_log_prob)

                            # Restore ref_input_ids tensors back to batch
                            for key, tensor in ref_input_tensors.items():
                                batch.batch[key] = tensor

                            print(
                                "Computed frozen G-OPD reference log probs: "
                                f"base_log_prob shape={batch.batch['base_log_prob'].shape}"
                            )

                    topk_cross_entropy_active = (
                        uses_topk_distill_loss(policy_loss_config)
                        or self.mopd_audit_logger.should_log_topk_teacher_student_cross_entropy_vocab(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_response_level(
                            self.global_steps
                        )
                        or self.mopd_audit_logger.should_log_candidate_occurrence(
                            self.global_steps
                        )
                    )
                    has_topk_cross_entropy_support = (
                        "math_teacher_topk_ids" in batch.batch
                        or "math_teacher_student_topk_logprobs" in batch.batch
                    )
                    reuse_training_topk_cross_entropy = False
                    if topk_cross_entropy_active and has_topk_cross_entropy_support:
                        return_topk_divergence = token_baseline_requires_divergence(
                            policy_loss_config
                        )
                        batch.meta_info["mopd_return_topk_divergence"] = (
                            return_topk_divergence
                        )
                        if uses_topk_distill_loss(policy_loss_config):
                            batch.meta_info["topk_distill_include_tail"] = topk_distill_include_tail(
                                policy_loss_config
                            )
                            batch.meta_info["topk_distill_temperature"] = topk_distill_temperature(
                                policy_loss_config
                            )
                        else:
                            batch.meta_info["topk_distill_include_tail"] = (
                                self.mopd_audit_logger.topk_teacher_student_cross_entropy_include_tail
                            )
                            batch.meta_info["topk_distill_temperature"] = (
                                self.mopd_audit_logger.topk_teacher_student_cross_entropy_temperature
                            )
                        actor_config = self.config.actor_rollout_ref.actor
                        global_ppo_mini_batch_size = int(
                            actor_config.ppo_mini_batch_size
                        ) * int(self.config.actor_rollout_ref.rollout.n)
                        # Later mini-batches would observe already-updated weights,
                        # so only a single optimizer mini-batch is reusable.
                        reuse_training_topk_cross_entropy = (
                            uses_topk_distill_loss(policy_loss_config)
                            and not return_topk_divergence
                            and actor_config.strategy in {"fsdp", "fsdp2"}
                            and self.config.trainer.critic_warmup <= self.global_steps
                            and int(actor_config.get("ppo_epochs", 1)) == 1
                            and global_ppo_mini_batch_size >= len(batch)
                        )
                        if not reuse_training_topk_cross_entropy:
                            teacher_student_ce = (
                                self.actor_rollout_wg.compute_teacher_student_cross_entropy(
                                    batch
                                )
                            )
                            batch = batch.union(teacher_student_ce)
                    batch.meta_info["mopd_return_teacher_student_cross_entropy"] = (
                        reuse_training_topk_cross_entropy
                    )
                    
                    # compute values
                    if self.use_critic:
                        with marked_timer("values", timing_raw, color="cyan"):
                            values = self.critic_wg.compute_values(batch)
                            batch = batch.union(values)

                    with marked_timer("adv", timing_raw, color="brown"):
                        # we combine with rule-based rm
                        reward_extra_infos_dict: dict[str, list]
                        if self.config.reward_model.launch_reward_fn_async:
                            reward_tensor, reward_extra_infos_dict = ray.get(future_reward)
                        batch.batch["token_level_scores"] = reward_tensor

                        if reward_extra_infos_dict:
                            batch.non_tensor_batch.update({k: np.array(v) for k, v in reward_extra_infos_dict.items()})

                        # compute rewards. apply_kl_penalty if available
                        if self.config.algorithm.use_kl_in_reward:
                            batch, kl_metrics = apply_kl_penalty(
                                batch, kl_ctrl=self.kl_ctrl_in_reward, kl_penalty=self.config.algorithm.kl_penalty
                            )
                            metrics.update(kl_metrics)
                        else:
                            batch.batch["token_level_rewards"] = batch.batch["token_level_scores"]

                        # Compute rollout correction: IS weights, rejection sampling, and metrics
                        # Only runs in decoupled mode (computes once per batch using stable π_old)
                        # In bypass mode, this is skipped - actor computes metrics from evolving π_θ vs π_rollout
                        if (
                            rollout_corr_config is not None
                            and "rollout_log_probs" in batch.batch
                            and not bypass_recomputing_logprobs  # Only in decoupled mode
                        ):
                            from verl.trainer.ppo.rollout_corr_helper import compute_rollout_correction_and_add_to_batch

                            # Compute IS weights, apply rejection sampling, compute metrics
                            original_response_mask = batch.batch[
                                "response_mask"
                            ]
                            prefix_mask = None
                            if (
                                "teacher_prefix_mask" in batch.batch
                                and "student_suffix_mask" in batch.batch
                            ):
                                prefix_mask = batch.batch[
                                    "teacher_prefix_mask"
                                ]
                                prefix_mask, suffix_mask = (
                                    teacher_prefix_rollout_correction_masks(
                                        response_mask=original_response_mask,
                                        teacher_prefix_mask=prefix_mask,
                                        student_suffix_mask=batch.batch[
                                            "student_suffix_mask"
                                        ],
                                    )
                                )
                                batch.batch["response_mask"] = suffix_mask
                            correction_has_tokens = bool(
                                batch.batch["response_mask"]
                                .detach()
                                .bool()
                                .any()
                                .item()
                            )
                            if correction_has_tokens:
                                try:
                                    batch, is_metrics = (
                                        compute_rollout_correction_and_add_to_batch(
                                            batch,
                                            rollout_corr_config,
                                        )
                                    )
                                except Exception:
                                    batch.batch["response_mask"] = (
                                        original_response_mask
                                    )
                                    raise
                            else:
                                is_metrics = {}
                            if prefix_mask is not None:
                                batch.batch["response_mask"] = (
                                    restore_teacher_prefix_response_mask(
                                        prefix_mask=prefix_mask,
                                        corrected_suffix_mask=batch.batch[
                                            "response_mask"
                                        ],
                                    )
                                )
                            # IS and off-policy metrics already have rollout_corr/ prefix
                            metrics.update(is_metrics)

                        # compute advantages, executed on the driver process
                        norm_adv_by_std_in_grpo = self.config.algorithm.get(
                            "norm_adv_by_std_in_grpo", True
                        )  # GRPO adv normalization factor

                        batch = compute_advantage(
                            batch,
                            adv_estimator=self.config.algorithm.adv_estimator,
                            gamma=self.config.algorithm.gamma,
                            lam=self.config.algorithm.lam,
                            num_repeat=self.config.actor_rollout_ref.rollout.n,
                            norm_adv_by_std_in_grpo=norm_adv_by_std_in_grpo,
                            config=self.config.algorithm,
                        )

                    if (
                        self.mopd_audit_logger.enabled
                        and self.mopd_audit_logger.should_compute_full_gradient(
                            self.global_steps
                        )
                    ):
                        batch.meta_info.update(
                            self.mopd_audit_logger.full_gradient_meta(
                                "train",
                                self.global_steps,
                            )
                        )

                    # update critic
                    if self.use_critic:
                        with marked_timer("update_critic", timing_raw, color="pink"):
                            critic_output = self.critic_wg.update_critic(batch)
                        critic_output_metrics = reduce_metrics(critic_output.meta_info["metrics"])
                        metrics.update(critic_output_metrics)

                    # During critic warmup there is no actor loss/backward, so an
                    # actor-loss audit row would not describe an applied loss.
                    actor_updated_this_step = False
                    domain_budget_labels = None
                    # implement critic warmup
                    if self.config.trainer.critic_warmup <= self.global_steps:
                        if (
                            uses_fire_opd_baseline(policy_loss_config)
                            and fire_opd_filter_trajectories(
                                policy_loss_config
                            )
                        ):
                            fire_model_inputs = {
                                **batch.batch,
                                **batch.non_tensor_batch,
                            }
                            teacher_chosen_log_probs = (
                                select_teacher_log_prob_tensor(
                                    fire_model_inputs,
                                    policy_loss_config,
                                )
                            )
                            trajectory_weight = fire_opd_trajectory_weights(
                                teacher_chosen_log_probs=(
                                    teacher_chosen_log_probs
                                ),
                                response_mask=batch.batch["response_mask"],
                                drop_ratio=fire_opd_trajectory_drop_ratio(
                                    policy_loss_config
                                ),
                            )
                            batch.batch[
                                "token_baseline_trajectory_weight"
                            ] = trajectory_weight
                            trajectory_keep = trajectory_weight > 0
                            response_mask = batch.batch[
                                "response_mask"
                            ].float()
                            metrics[
                                "actor/fire_trajectory_keep_ratio"
                            ] = float(trajectory_keep.float().mean().item())
                            metrics[
                                "actor/fire_trajectory_token_keep_ratio"
                                ] = float(
                                    (
                                        response_mask
                                        * trajectory_keep.unsqueeze(-1)
                                    ).sum().item()
                                    / response_mask.sum()
                                    .clamp(min=1.0)
                                    .item()
                                )
                        if requires_batch_precompute(policy_loss_config):
                            precomputed_baseline = (
                                build_precomputed_baseline_tensors(
                                    {
                                        **batch.batch,
                                        **batch.non_tensor_batch,
                                    },
                                    policy_loss_config,
                                )
                            )
                            for key, tensor in precomputed_baseline.items():
                                batch.batch[key] = tensor
                        from mopd_verl.domain_gradient.brake_window import (
                            any_enabled as brake_window_any_enabled,
                            attach_brake_window,
                        )

                        if brake_window_any_enabled(audit_config):
                            # Brake window (M2) mask, adaptive control weight (M3) and brake monitor (M4) from the
                            # whole batch, after ref/old log-probs and DP balancing, so all ranks use the same values.
                            with marked_timer("brake_window", timing_raw, color="cyan"):
                                metrics.update(
                                    attach_brake_window(
                                        batch,
                                        audit_config,
                                        self.global_steps,
                                        output_dir=(
                                            self.mopd_audit_logger.output_dir
                                            if self.mopd_audit_logger.enabled
                                            else None
                                        ),
                                    )
                                )
                        from mopd_verl.domain_gradient.gated_window import (
                            attach_gated_window,
                            enabled as gated_window_enabled,
                        )

                        if gated_window_enabled(audit_config):
                            # Final per-position weights from the whole step (gated_window.py), after DP balancing.
                            with marked_timer("gated_window", timing_raw, color="cyan"):
                                metrics.update(
                                    attach_gated_window(
                                        batch,
                                        audit_config,
                                        self.global_steps,
                                        output_dir=(
                                            self.mopd_audit_logger.output_dir
                                            if self.mopd_audit_logger.enabled
                                            else None
                                        ),
                                    )
                                )
                        # update actor
                        with marked_timer("update_actor", timing_raw, color="red"):
                            if self.domain_budget_controller.enabled:
                                domain_budget_labels = self._attach_domain_loss_scales(
                                    batch, metrics
                                )
                            batch.meta_info["multi_turn"] = self.config.actor_rollout_ref.rollout.multi_turn.enable
                            actor_output = self.actor_rollout_wg.update_actor(batch)
                        actor_updated_this_step = True
                        actor_output_metrics = reduce_metrics(actor_output.meta_info["metrics"])
                        metrics.update(actor_output_metrics)
                        if (
                            batch.meta_info.get("mopd_return_applied_token_weight", False)
                            and actor_output.batch is not None
                            and "mopd_applied_token_weight" in actor_output.batch
                        ):
                            batch.batch["mopd_applied_token_weight"] = actor_output.batch[
                                "mopd_applied_token_weight"
                            ]
                        if reuse_training_topk_cross_entropy:
                            cross_entropy_key = "teacher_student_cross_entropy"
                            if actor_output.batch is None or cross_entropy_key not in actor_output.batch:
                                raise RuntimeError(
                                    "Actor update did not return the requested training-forward "
                                    "teacher-student cross entropy."
                                )
                            batch.batch[cross_entropy_key] = actor_output.batch[
                                cross_entropy_key
                            ]
                        if batch.meta_info.get("mopd_return_configured_token_loss", False):
                            configured_token_loss_key = "configured_token_loss"
                            if (
                                actor_output.batch is None
                                or configured_token_loss_key not in actor_output.batch
                            ):
                                raise RuntimeError(
                                    "Actor update did not return the requested configured "
                                    "token-level distillation loss."
                                )
                            batch.batch[configured_token_loss_key] = actor_output.batch[
                                configured_token_loss_key
                            ]
                            configured_token_loss_mask_key = (
                                "configured_token_loss_mask"
                            )
                            if (
                                configured_token_loss_mask_key
                                not in actor_output.batch
                            ):
                                raise RuntimeError(
                                    "Actor update did not return the configured "
                                    "token-level loss mask."
                                )
                            batch.batch[
                                configured_token_loss_mask_key
                            ] = actor_output.batch[
                                configured_token_loss_mask_key
                            ]
                            for adaptive_mask_key in (
                                "adaptive_center_mask",
                                "adaptive_threshold_pass_mask",
                            ):
                                if adaptive_mask_key in actor_output.batch:
                                    batch.batch[adaptive_mask_key] = (
                                        actor_output.batch[adaptive_mask_key]
                                    )
                            if domain_budget_labels is not None:
                                self._observe_domain_loss_variance(
                                    batch,
                                    domain_budget_labels,
                                    metrics,
                                )

                    if (
                        self.mopd_audit_logger.enabled
                        and actor_updated_this_step
                    ):
                        metrics.update(
                            self.mopd_audit_logger.log_training_step(
                                batch=batch,
                                step=self.global_steps,
                                lr=self.config.actor_rollout_ref.actor.optim.lr,
                            )
                        )

                    # Log rollout generations if enabled
                    rollout_data_dir = self.config.trainer.get("rollout_data_dir", None)
                    if rollout_data_dir:
                        self._log_rollout_data(batch, reward_extra_infos_dict, timing_raw, rollout_data_dir)

                # validate
                if (
                    self.val_reward_fn is not None
                    and self.config.trainer.test_freq > 0
                    and (is_last_step or self.global_steps % self.config.trainer.test_freq == 0)
                ):
                    with marked_timer("testing", timing_raw, color="green"):
                        val_metrics: dict = self._validate()
                        if is_last_step:
                            last_val_metrics = val_metrics
                    budget_metrics = self.domain_budget_controller.observe_validation(
                        val_metrics, self.global_steps
                    )
                    if self.domain_budget_controller.enabled:
                        self._sync_domain_budget_sampler()
                    val_metrics.update(
                        self.mopd_audit_logger.log_validation_metrics(
                            val_metrics,
                            self.global_steps,
                        )
                    )
                    val_metrics.update(budget_metrics)
                    metrics.update(val_metrics)

                # Check if the ESI (Elastic Server Instance)/training plan is close to expiration.
                esi_close_to_expiration = should_save_ckpt_esi(
                    max_steps_duration=self.max_steps_duration,
                    redundant_time=self.config.trainer.esi_redundant_time,
                )
                # Check if the conditions for saving a checkpoint are met.
                # The conditions include a mandatory condition (1) and
                # one of the following optional conditions (2/3/4):
                # 1. The save frequency is set to a positive value.
                # 2. It's the last training step.
                # 3. The current step number is a multiple of the save frequency.
                # 4. The ESI(Elastic Server Instance)/training plan is close to expiration.
                upload_checkpoint = self.huggingface_checkpoint.includes_step(
                    self.global_steps
                )
                if checkpoint_save_required(
                    step=self.global_steps,
                    save_freq=int(self.config.trainer.save_freq),
                    is_last_step=is_last_step,
                    esi_close_to_expiration=esi_close_to_expiration,
                    upload_config=self.huggingface_checkpoint,
                ):
                    if esi_close_to_expiration:
                        print("Force saving checkpoint: ESI instance expiration approaching.")
                    if upload_checkpoint:
                        print(
                            "Force saving checkpoint for Hugging Face upload at "
                            f"step {self.global_steps}."
                        )
                    with marked_timer("save_checkpoint", timing_raw, color="green"):
                        checkpoint_dir = self._save_checkpoint()
                    if upload_checkpoint:
                        with marked_timer(
                            "stage_huggingface_model", timing_raw, color="green"
                        ):
                            self._schedule_huggingface_model_upload(
                                checkpoint_dir,
                                self.global_steps,
                            )

                with marked_timer("stop_profile", timing_raw):
                    next_step_profile = (
                        self.global_steps + 1 in self.config.global_profiler.steps
                        if self.config.global_profiler.steps is not None
                        else False
                    )
                    self._stop_profiling(
                        curr_step_profile and not next_step_profile
                        if self.config.global_profiler.profile_continuous_steps
                        else curr_step_profile
                    )
                    prev_step_profile = curr_step_profile
                    curr_step_profile = next_step_profile

                steps_duration = timing_raw["step"]
                self.max_steps_duration = max(self.max_steps_duration, steps_duration)

                # training metrics
                metrics.update(
                    {
                        "training/global_step": self.global_steps,
                        "training/epoch": epoch,
                    }
                )
                # collect metrics
                metrics.update(compute_data_metrics(batch=batch, use_critic=self.use_critic))
                metrics.update(compute_timing_metrics(batch=batch, timing_raw=timing_raw))
                # TODO: implement actual tflpo and theoretical tflpo
                n_gpus = self.resource_pool_manager.get_n_gpus()
                metrics.update(compute_throughout_metrics(batch=batch, timing_raw=timing_raw, n_gpus=n_gpus))
                metrics.update(
                    self.mopd_audit_logger.log_training_cost(
                        metrics,
                        step=self.global_steps,
                        n_gpus=n_gpus,
                    )
                )
                # Note: mismatch metrics (KL, PPL, etc.) are collected at line 1179 after advantage computation

                # this is experimental and may be changed/removed in the future in favor of a general-purpose one
                if isinstance(self.train_dataloader.sampler, AbstractCurriculumSampler):
                    self.train_dataloader.sampler.update(batch=batch)

                # TODO: make a canonical logger that supports various backend
                logger.log(
                    data=self.mopd_audit_logger.filter_tensorboard_metrics(metrics),
                    step=self.global_steps,
                )

                progress_bar.update(1)
                self.global_steps += 1

                if (
                    hasattr(self.config.actor_rollout_ref.actor, "profiler")
                    and self.config.actor_rollout_ref.actor.profiler.tool == "torch_memory"
                ):
                    self.actor_rollout_wg.dump_memory_snapshot(
                        tag=f"post_update_step{self.global_steps}", sub_dir=f"step{self.global_steps}"
                    )

                if is_last_step:
                    pprint(f"Final validation metrics: {last_val_metrics}")
                    progress_bar.close()
                    return

                # this is experimental and may be changed/removed in the future
                # in favor of a general-purpose data buffer pool
                if hasattr(self.train_dataset, "on_batch_end"):
                    # The dataset may be changed after each training batch
                    self.train_dataset.on_batch_end(batch=batch)
