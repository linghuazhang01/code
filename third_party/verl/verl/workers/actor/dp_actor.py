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
Single Process Actor
"""

import logging
import math
import os

import torch
from mopd_verl.domain_gradient import DomainGradientAudit
from mopd_verl.domain_gradient.adaptive_neighborhood_metrics import (
    aggregate_adaptive_neighborhood_metrics,
)
from mopd_verl.domain_gradient.control_selection_scoring import (
    PAIRED_SIGNAL_SELECTION_MODES,
    TOP_KL_STUDENT_ENTROPY_SELECTION_MODE,
    TOP_Q_LOSS_ENTROPY_SELECTION_MODE,
    TOP_TEACHER_CONFIDENCE_STUDENT_ENTROPY_SELECTION_MODE,
)
from mopd_verl.full_gradient.actor_loss import build_actor_micro_batch_loss
from mopd_verl.full_gradient.loss_support import (
    aggregate_actor_micro_batch_metrics,
    selected_teacher_entropy,
)
from mopd_verl.loss_scaling import global_token_mean_loss_scales
from mopd_verl.teacher_logprob import (
    fused_logprob_entropy_topk_from_logits,
    response_prediction_mask,
)
from mopd_verl.token_baseline_runtime import PRECOMPUTED_KEYS
from mopd_verl.topk_distill import (
    TOPK_LOGPROB_MODE_SPARSE,
    resolved_topk_distill_mode,
    topk_distill_logprob_chunk_size,
    topk_distill_loss_matrix,
    topk_distill_logprob_mode,
    topk_distill_uses_renormalized_support,
    topk_log_probs_from_logits,
    topk_teacher_student_cross_entropy_matrix,
    uses_topk_distill_loss,
)
from torch import nn
from torch.distributed.fsdp import FullyShardedDataParallel as FSDP
from torch.distributed.tensor import DTensor

import verl.utils.torch_functional as verl_F
from verl import DataProto
from verl.utils.attention_utils import index_first_axis, pad_input, rearrange, unpad_input
from verl.utils.device import get_device_id, get_device_name
from verl.utils.fsdp_utils import FSDPModule, fsdp2_clip_grad_norm_
from verl.utils.profiler import GPUMemoryLogger
from verl.utils.py_functional import append_to_dict
from verl.utils.seqlen_balancing import prepare_dynamic_batch, restore_dynamic_batch
from verl.utils.torch_dtypes import PrecisionType
from verl.utils.torch_functional import logprobs_from_logits
from verl.utils.ulysses import gather_outputs_and_unpad, ulysses_pad, ulysses_pad_and_slice_inputs
from verl.workers.actor import BasePPOActor
from verl.workers.config import ActorConfig

__all__ = ["DataParallelPPOActor"]

logger = logging.getLogger(__file__)
logger.setLevel(os.getenv("VERL_LOGGING_LEVEL", "WARN"))


class DataParallelPPOActor(BasePPOActor):
    """FSDP DataParallel PPO Actor or Ref worker

    Args:
        config (ActorConfig): Actor config
        actor_module (nn.Module): Actor or ref module
        actor_optimizer (torch.optim.Optimizer, optional): Actor optimizer. Defaults to None.
    """

    def __init__(self, config: ActorConfig, actor_module: nn.Module, actor_optimizer: torch.optim.Optimizer = None):
        """When optimizer is None, it is Reference Policy"""
        super().__init__(config)
        self.actor_module = actor_module
        self.actor_optimizer = actor_optimizer
        role = "Ref" if actor_optimizer is None else "Actor"

        self.use_remove_padding = self.config.get("use_remove_padding", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_remove_padding={self.use_remove_padding}")
        self.use_fused_kernels = self.config.get("use_fused_kernels", False)
        if torch.distributed.get_rank() == 0:
            print(f"{role} use_fused_kernels={self.use_fused_kernels}")

        self.ulysses_sequence_parallel_size = self.config.ulysses_sequence_parallel_size
        self.use_ulysses_sp = self.ulysses_sequence_parallel_size > 1

        if self.config.entropy_from_logits_with_chunking:
            entropy_from_logits = verl_F.entropy_from_logits_with_chunking
        else:
            entropy_from_logits = verl_F.entropy_from_logits

        self.compute_entropy_from_logits = (
            torch.compile(entropy_from_logits, dynamic=True)
            if self.config.get("use_torch_compile", True)  # use torch compile by default
            else entropy_from_logits
        )
        self.device_name = get_device_name()
        self.param_dtype = PrecisionType.to_dtype(self.config.fsdp_config.get("dtype", "bfloat16"))
        if self.param_dtype == torch.float16:
            from torch.distributed.fsdp.sharded_grad_scaler import ShardedGradScaler

            self.scaler = ShardedGradScaler(growth_interval=400)
        else:
            self.scaler = None

    def _forward_micro_batch(
        self,
        micro_batch,
        temperature,
        calculate_entropy=False,
        inplace_backward: bool | None = None,
        topk: int | None = None,
        gather_topk_ids: torch.Tensor | None = None,
        calculate_log_probs: bool = True,
        normalize_gathered_topk: bool = True,
        topk_logprob_chunk_size: int | None = None,
        topk_logprob_mode: str = "sparse",
        return_extra: bool = False,
        teacher_memory_guarded_chunk: bool = False,
    ) -> tuple[torch.Tensor, ...]:
        """
        Returns:
            entropy: # (bs, response_len)
            log_probs: # (bs, response_len)
        """
        temperature = float(temperature)
        if not math.isfinite(temperature) or temperature <= 0:
            raise ValueError(
                "Actor/ref log-prob temperature must be finite and greater than 0; "
                "use do_sample=false for greedy rollout generation."
            )
        response_length = micro_batch["responses"].size(-1)
        needs_topk_extra = return_extra or topk is not None or gather_topk_ids is not None
        teacher_performance = getattr(self, "_teacher_performance_config", {})
        teacher_performance_enabled = bool(teacher_performance.get("enabled", False))
        fused_teacher_statistics_enabled = bool(
            teacher_performance_enabled
            and teacher_performance.get("fused_statistics", False)
        )
        compact_teacher_topk_ids = bool(
            teacher_performance_enabled
            and teacher_performance.get("compact_topk_ids", False)
        )
        if needs_topk_extra and self.use_fused_kernels:
            raise ValueError("Top-k distillation requires non-fused logits.")
        if needs_topk_extra and self.use_ulysses_sp:
            raise ValueError("Top-k distillation is not supported with Ulysses sequence parallelism.")
        topk_ids = None
        topk_log_probs = None
        gathered_topk_log_probs = None
        multi_modal_inputs = {}
        if "multi_modal_inputs" in micro_batch.keys():
            from verl.utils.model import extract_multi_modal_inputs

            multi_modal_inputs = extract_multi_modal_inputs(micro_batch["multi_modal_inputs"])

        with torch.autocast(device_type=self.device_name, dtype=self.param_dtype):
            input_ids = micro_batch["input_ids"]
            batch_size, seqlen = input_ids.shape
            attention_mask = micro_batch["attention_mask"]
            position_ids = micro_batch["position_ids"]
            # Reset inputs when the reference model uses a different tokenization.
            if "ref_input_ids" in micro_batch.keys():
                input_ids = micro_batch["ref_input_ids"]
                attention_mask = micro_batch["ref_attention_mask"]
                position_ids = micro_batch["ref_position_ids"]
                batch_size, seqlen = input_ids.shape

            entropy = None
            if position_ids.dim() == 3:  # qwen2vl mrope
                position_ids = position_ids.transpose(0, 1)  # (bsz, 4, seqlen) -> (4, bsz, seqlen)

            if self.use_remove_padding:
                input_ids_rmpad, indices, cu_seqlens, *_ = unpad_input(
                    input_ids.unsqueeze(-1), attention_mask
                )  # input_ids_rmpad (total_nnz, ...)
                input_ids_rmpad = input_ids_rmpad.transpose(0, 1)  # (1, total_nnz)

                # unpad the position_ids to align the rotary
                if position_ids.dim() == 3:
                    position_ids_rmpad = (
                        index_first_axis(rearrange(position_ids, "c b s ... -> (b s) c ..."), indices)
                        .transpose(0, 1)
                        .unsqueeze(1)
                    )  # (4, bsz, seqlen) -> (4, 1, bsz * seqlen)
                else:
                    position_ids_rmpad = index_first_axis(
                        rearrange(position_ids.unsqueeze(-1), "b s ... -> (b s) ..."), indices
                    ).transpose(0, 1)

                if "image_bound" in multi_modal_inputs:
                    from verl.utils.dataset.vision_utils import process_multi_modal_inputs_for_minicpmo

                    multi_modal_inputs = process_multi_modal_inputs_for_minicpmo(
                        input_ids, attention_mask, position_ids, cu_seqlens, multi_modal_inputs
                    )

                # for compute the log_prob
                input_ids_rmpad_rolled = torch.roll(input_ids_rmpad, shifts=-1, dims=1)  # (1, total_nnz)

                # pad and slice the inputs if sp > 1
                if self.use_ulysses_sp:
                    is_vlm_model = hasattr(
                        getattr(self.actor_module, "module", self.actor_module).config, "vision_config"
                    )
                    if is_vlm_model:
                        # vlm model's inputs will be sliced after embedding
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    else:
                        input_ids_rmpad, position_ids_rmpad, pad_size = ulysses_pad_and_slice_inputs(
                            input_ids_rmpad,
                            position_ids_rmpad=position_ids_rmpad,
                            sp_size=self.ulysses_sequence_parallel_size,
                        )
                    input_ids_rmpad_rolled, _, _ = ulysses_pad_and_slice_inputs(
                        input_ids_rmpad_rolled,
                        position_ids_rmpad=None,
                        sp_size=self.ulysses_sequence_parallel_size,
                    )

                input_ids_rmpad_rolled = input_ids_rmpad_rolled.squeeze(0)  # ((total_nnz / sp) + pad)

                # only pass input_ids and position_ids to enable flash_attn_varlen
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids_rmpad,
                    attention_mask=None,
                    position_ids=position_ids_rmpad,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                statistics_indices = indices
                if self.use_fused_kernels:
                    log_probs = output.log_probs.squeeze(0)  # (total_nnz,)
                    entropy_rmpad = output.entropy.squeeze(0)  # (total_nnz,)

                else:
                    logits_rmpad = output.logits.squeeze(0)  # (total_nnz, vocab_size)
                    logits_rmpad.div_(temperature)

                    gather_ids_rmpad = None
                    if gather_topk_ids is not None:
                        gather_ids = gather_topk_ids.to(device=input_ids.device, dtype=torch.long)
                        full_gather_ids = torch.zeros(
                            (batch_size, seqlen, int(gather_ids.shape[-1])),
                            device=input_ids.device,
                            dtype=torch.long,
                        )
                        full_gather_ids[:, -response_length - 1 : -1, :] = gather_ids
                        gather_ids_rmpad = index_first_axis(
                            rearrange(full_gather_ids, "b s k -> (b s) k"),
                            indices,
                        )
                    use_fused_teacher_statistics = (
                        self.actor_optimizer is None
                        and fused_teacher_statistics_enabled
                        and calculate_log_probs
                        and calculate_entropy
                        and (topk is not None or gather_topk_ids is not None)
                        and not self.config.entropy_checkpointing
                    )
                    if use_fused_teacher_statistics:
                        response_positions = response_prediction_mask(
                            indices,
                            sequence_length=seqlen,
                            response_length=response_length,
                        )
                        statistics_indices = indices[response_positions]
                        statistics_logits = logits_rmpad[response_positions]
                        statistics_labels = input_ids_rmpad_rolled[response_positions]
                        statistics_gather_ids = (
                            gather_ids_rmpad[response_positions]
                            if gather_ids_rmpad is not None
                            else None
                        )
                        (
                            log_probs,
                            entropy_rmpad,
                            topk_ids_rmpad,
                            topk_log_probs_rmpad,
                            gathered_log_probs_rmpad,
                        ) = fused_logprob_entropy_topk_from_logits(
                            statistics_logits,
                            statistics_labels,
                            topk=topk,
                            gather_topk_ids=statistics_gather_ids,
                            normalize_gathered=normalize_gathered_topk,
                            chunk_size=topk_logprob_chunk_size or 16,
                            logprob_mode=topk_logprob_mode,
                            entropy_fn=self.compute_entropy_from_logits,
                        )

                    # if use_sp: ((total_nnz / sp) + pad) ; if not use_sp: (batch, seqlen)
                    if not calculate_log_probs:
                        log_probs = logits_rmpad.new_zeros(input_ids_rmpad_rolled.shape)
                    elif not use_fused_teacher_statistics:
                        use_inplace_backward = True if inplace_backward is None else bool(inplace_backward)
                        if calculate_entropy or needs_topk_extra:
                            use_inplace_backward = False
                        log_probs = logprobs_from_logits(
                            logits=logits_rmpad,
                            labels=input_ids_rmpad_rolled,
                            inplace_backward=use_inplace_backward,
                        )
                    # compute entropy
                    if calculate_entropy and not use_fused_teacher_statistics:
                        if not self.config.entropy_checkpointing:
                            entropy_rmpad = self.compute_entropy_from_logits(logits_rmpad)  # ((total_nnz / sp) + pad)
                        else:
                            entropy_rmpad = torch.utils.checkpoint.checkpoint(
                                self.compute_entropy_from_logits, logits_rmpad
                            )

                    if needs_topk_extra and not use_fused_teacher_statistics:
                        topk_ids_rmpad, topk_log_probs_rmpad, gathered_log_probs_rmpad = topk_log_probs_from_logits(
                            logits_rmpad,
                            topk=topk,
                            gather_topk_ids=gather_ids_rmpad,
                            normalize_gathered=normalize_gathered_topk,
                            chunk_size=topk_logprob_chunk_size or 16,
                            logprob_mode=topk_logprob_mode,
                        )

                # gather log_prob if sp > 1
                if self.use_ulysses_sp:
                    # gather and unpad for the ulysses sp
                    log_probs = gather_outputs_and_unpad(
                        log_probs,
                        gather_dim=0,
                        unpad_dim=0,
                        padding_size=pad_size,
                    )
                    if calculate_entropy:
                        entropy_rmpad = gather_outputs_and_unpad(
                            entropy_rmpad,
                            gather_dim=0,
                            unpad_dim=0,
                            padding_size=pad_size,
                        )
                # pad back to (bsz, seqlen)
                if calculate_entropy:
                    full_entropy = pad_input(
                        hidden_states=entropy_rmpad.unsqueeze(-1),
                        indices=statistics_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                full_log_probs = pad_input(
                    hidden_states=log_probs.unsqueeze(-1),
                    indices=statistics_indices,
                    batch=batch_size,
                    seqlen=seqlen,
                )
                if topk is not None:
                    full_topk_log_probs = pad_input(
                        hidden_states=topk_log_probs_rmpad,
                        indices=statistics_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    full_topk_ids = pad_input(
                        hidden_states=topk_ids_rmpad,
                        indices=statistics_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    topk_log_probs = full_topk_log_probs[:, -response_length - 1 : -1, :]
                    topk_ids = full_topk_ids[:, -response_length - 1 : -1, :].long()
                if gather_topk_ids is not None:
                    full_gathered_topk_log_probs = pad_input(
                        hidden_states=gathered_log_probs_rmpad,
                        indices=statistics_indices,
                        batch=batch_size,
                        seqlen=seqlen,
                    )
                    gathered_topk_log_probs = full_gathered_topk_log_probs[
                        :, -response_length - 1 : -1, :
                    ]

                # only return response part:
                if calculate_entropy:
                    entropy = full_entropy.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)
                log_probs = full_log_probs.squeeze(-1)[:, -response_length - 1 : -1]  # (bsz, response_length)

            else:  # not using rmpad and no ulysses sp
                extra_args = {}
                if self.use_fused_kernels:
                    extra_args["temperature"] = temperature
                    extra_args["return_dict"] = True

                output = self.actor_module(
                    input_ids=input_ids,
                    attention_mask=attention_mask,
                    position_ids=position_ids,
                    **multi_modal_inputs,
                    use_cache=False,
                    **extra_args,
                )  # prevent model thinks we are generating

                if self.use_fused_kernels:
                    log_probs = output.log_probs[:, -response_length - 1 : -1]
                    entropy = output.entropy[:, -response_length - 1 : -1]  # (bsz, response_length)

                else:
                    logits = output.logits

                    logits.div_(temperature)
                    logits = logits[:, -response_length - 1 : -1, :]  # (bsz, response_length, vocab_size)
                    use_fused_teacher_statistics = (
                        self.actor_optimizer is None
                        and fused_teacher_statistics_enabled
                        and calculate_log_probs
                        and calculate_entropy
                        and (topk is not None or gather_topk_ids is not None)
                        and not self.config.entropy_checkpointing
                    )
                    if use_fused_teacher_statistics:
                        (
                            log_probs,
                            entropy,
                            topk_ids,
                            topk_log_probs,
                            gathered_topk_log_probs,
                        ) = fused_logprob_entropy_topk_from_logits(
                            logits,
                            micro_batch["responses"],
                            topk=topk,
                            gather_topk_ids=gather_topk_ids,
                            normalize_gathered=normalize_gathered_topk,
                            chunk_size=topk_logprob_chunk_size or 16,
                            logprob_mode=topk_logprob_mode,
                            entropy_fn=self.compute_entropy_from_logits,
                        )
                    if not calculate_log_probs:
                        log_probs = logits.new_zeros(logits.shape[:-1])
                    elif not use_fused_teacher_statistics:
                        use_inplace_backward = True if inplace_backward is None else bool(inplace_backward)
                        if calculate_entropy or needs_topk_extra:
                            use_inplace_backward = False
                        log_probs = logprobs_from_logits(
                            logits,
                            micro_batch["responses"],
                            inplace_backward=use_inplace_backward,
                        )
                    if calculate_entropy and not use_fused_teacher_statistics:
                        if not self.config.entropy_checkpointing:
                            entropy = verl_F.entropy_from_logits(logits)  # (bsz, response_length)
                        else:
                            entropy = torch.utils.checkpoint.checkpoint(verl_F.entropy_from_logits, logits)

                    if needs_topk_extra and not use_fused_teacher_statistics:
                        topk_ids, topk_log_probs, gathered_topk_log_probs = topk_log_probs_from_logits(
                            logits,
                            topk=topk,
                            gather_topk_ids=gather_topk_ids,
                            normalize_gathered=normalize_gathered_topk,
                            chunk_size=topk_logprob_chunk_size or 16,
                            logprob_mode=topk_logprob_mode,
                        )

            if (
                topk_ids is not None
                and self.actor_optimizer is None
                and compact_teacher_topk_ids
            ):
                # Qwen vocabularies fit safely in int32. The student path casts
                # support IDs back to long immediately before torch.gather.
                topk_ids = topk_ids.to(dtype=torch.int32)
            if needs_topk_extra:
                return entropy, log_probs, topk_ids, topk_log_probs, gathered_topk_log_probs
            return entropy, log_probs

    def _optimizer_step(self):
        assert self.config.grad_clip is not None
        if self.scaler is not None:
            self.scaler.unscale_(self.actor_optimizer)
        if isinstance(self.actor_module, FSDP):
            grad_norm = self.actor_module.clip_grad_norm_(max_norm=self.config.grad_clip)
        elif isinstance(self.actor_module, FSDPModule):
            grad_norm = fsdp2_clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)
        else:
            grad_norm = torch.nn.utils.clip_grad_norm_(self.actor_module.parameters(), max_norm=self.config.grad_clip)

        if isinstance(grad_norm, DTensor):
            grad_norm = grad_norm.full_tensor()

        # if grad_norm is not finite, skip the update
        if self.scaler is not None:
            self.scaler.step(self.actor_optimizer)
            self.scaler.update()
        else:
            if not torch.isfinite(grad_norm):
                print(f"WARN: rank {torch.distributed.get_rank()} grad_norm is not finite: {grad_norm}")
                self.actor_optimizer.zero_grad()
            else:
                self.actor_optimizer.step()
        return grad_norm

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def compute_log_prob(
        self,
        data: DataProto,
        calculate_entropy=False,
        topk: int | None = None,
        gather_topk_ids_key: str | None = None,
    ) -> torch.Tensor:
        """Compute the log probability of the responses given input_ids, attention_mask and position_ids

        Args:
            data (DataProto): a DataProto containing keys

                ``input_ids``: tensor of shape [batch_size, sequence_length]. torch.int64. Note that input_ids is the
                concatenation of prompt and response. Note that ``sequence_length = prompt_length + response_length``.

                ``attention_mask``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``position_ids``: tensor of shape [batch_size, sequence_length]. torch.int64.

                ``responses``:  tensor of shape [batch_size, response_length]. torch.int64.

        Returns:
            torch.Tensor: the log_prob tensor
        """
        # set to eval
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]  # temperature must be in the data.meta_info to avoid silent error
        topk_logprob_chunk_size_override = data.meta_info.get(
            "topk_logprob_chunk_size"
        )
        teacher_memory_guarded_chunk = bool(
            data.meta_info.get("teacher_memory_guarded_chunk", False)
        )
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        # Handle reference inputs produced with a different tokenizer.
        has_ref_input_ids = "ref_input_ids" in data.batch.keys()
        select_keys = ["responses", "input_ids", "attention_mask", "position_ids"]
        if gather_topk_ids_key is not None:
            select_keys.append(gather_topk_ids_key)
        if has_ref_input_ids:
            select_keys.extend(["ref_input_ids", "ref_attention_mask", "ref_position_ids"])
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        log_probs_lst = []
        entropy_lst = []
        topk_ids_lst = []
        topk_log_probs_lst = []
        gathered_topk_log_probs_lst = []
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            gather_topk_ids = (
                model_inputs[gather_topk_ids_key]
                if gather_topk_ids_key is not None
                else None
            )
            with torch.no_grad():
                forward_output = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    calculate_entropy=calculate_entropy,
                    topk=topk,
                    gather_topk_ids=gather_topk_ids,
                    topk_logprob_chunk_size=topk_logprob_chunk_size_override,
                    return_extra=topk is not None or gather_topk_ids is not None,
                    teacher_memory_guarded_chunk=teacher_memory_guarded_chunk,
                )
                if topk is None and gather_topk_ids is None:
                    entropy, log_probs = forward_output
                else:
                    entropy, log_probs, topk_ids, topk_log_probs, gathered_topk_log_probs = forward_output
                    if topk_ids is not None:
                        topk_ids_lst.append(topk_ids)
                    if topk_log_probs is not None:
                        topk_log_probs_lst.append(topk_log_probs)
                    if gathered_topk_log_probs is not None:
                        gathered_topk_log_probs_lst.append(gathered_topk_log_probs)
            log_probs_lst.append(log_probs)
            if calculate_entropy:
                entropy_lst.append(entropy)

        log_probs = torch.concat(log_probs_lst, dim=0)
        entropys = None
        if calculate_entropy:
            entropys = torch.concat(entropy_lst, dim=0)
        topk_ids = torch.concat(topk_ids_lst, dim=0) if topk is not None else None
        topk_log_probs = torch.concat(topk_log_probs_lst, dim=0) if topk is not None else None
        gathered_topk_log_probs = (
            torch.concat(gathered_topk_log_probs_lst, dim=0)
            if gather_topk_ids_key is not None
            else None
        )

        if use_dynamic_bsz:
            log_probs = restore_dynamic_batch(log_probs, batch_idx_list)
            if calculate_entropy:
                entropys = restore_dynamic_batch(entropys, batch_idx_list)
            if topk is not None:
                topk_ids = restore_dynamic_batch(topk_ids, batch_idx_list)
                topk_log_probs = restore_dynamic_batch(topk_log_probs, batch_idx_list)
            if gather_topk_ids_key is not None:
                gathered_topk_log_probs = restore_dynamic_batch(gathered_topk_log_probs, batch_idx_list)

        if topk is not None and gather_topk_ids_key is not None:
            return log_probs, entropys, topk_ids, topk_log_probs, gathered_topk_log_probs
        if topk is not None:
            return log_probs, entropys, topk_ids, topk_log_probs
        if gather_topk_ids_key is not None:
            return log_probs, entropys, gathered_topk_log_probs
        return log_probs, entropys

    @GPUMemoryLogger(role="dp actor teacher-student cross entropy", logger=logger)
    def compute_teacher_student_cross_entropy(
        self,
        data: DataProto,
        *,
        teacher_topk_ids_key: str,
        teacher_topk_logprobs_key: str,
        include_tail: bool,
        distill_temperature: float,
        return_topk_divergence: bool = False,
    ) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
        self.actor_module.eval()

        micro_batch_size = data.meta_info["micro_batch_size"]
        temperature = data.meta_info["temperature"]
        use_dynamic_bsz = data.meta_info["use_dynamic_bsz"]
        has_multi_modal_inputs = "multi_modal_inputs" in data.non_tensor_batch.keys()
        select_keys = [
            "responses",
            "input_ids",
            "attention_mask",
            "position_ids",
            teacher_topk_ids_key,
            teacher_topk_logprobs_key,
        ]
        non_tensor_select_keys = ["multi_modal_inputs"] if has_multi_modal_inputs else []
        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        if use_dynamic_bsz:
            max_token_len = data.meta_info["max_token_len"] * self.ulysses_sequence_parallel_size
            micro_batches, batch_idx_list = prepare_dynamic_batch(data, max_token_len=max_token_len)
        else:
            micro_batches = data.split(micro_batch_size)

        cross_entropy_lst = []
        divergence_lst = []
        policy_loss_config = self.config.policy_loss
        use_renormalized_support = topk_distill_uses_renormalized_support(policy_loss_config)
        effective_topk_logprob_mode = topk_distill_logprob_mode(policy_loss_config)
        if use_renormalized_support:
            effective_topk_logprob_mode = TOPK_LOGPROB_MODE_SPARSE
        for micro_batch in micro_batches:
            micro_batch = micro_batch.to(get_device_id())
            model_inputs = {**micro_batch.batch, **micro_batch.non_tensor_batch}
            with torch.no_grad():
                _, _, _, _, student_topk_log_probs = self._forward_micro_batch(
                    model_inputs,
                    temperature=temperature,
                    gather_topk_ids=model_inputs[teacher_topk_ids_key],
                    calculate_log_probs=False,
                    normalize_gathered_topk=not use_renormalized_support,
                    topk_logprob_chunk_size=topk_distill_logprob_chunk_size(policy_loss_config),
                    topk_logprob_mode=effective_topk_logprob_mode,
                    return_extra=True,
                )
                cross_entropy = topk_teacher_student_cross_entropy_matrix(
                    student_topk_log_probs=student_topk_log_probs,
                    teacher_topk_log_probs=model_inputs[teacher_topk_logprobs_key],
                    include_tail=include_tail,
                    temperature=distill_temperature,
                )
            cross_entropy_lst.append(cross_entropy)
            if return_topk_divergence:
                divergence_lst.append(
                    topk_distill_loss_matrix(
                        student_topk_log_probs=student_topk_log_probs,
                        teacher_topk_log_probs=model_inputs[
                            teacher_topk_logprobs_key
                        ],
                        mode=resolved_topk_distill_mode(policy_loss_config),
                        include_tail=include_tail,
                        temperature=distill_temperature,
                    ).detach()
                )

        cross_entropy = torch.concat(cross_entropy_lst, dim=0)
        if use_dynamic_bsz:
            cross_entropy = restore_dynamic_batch(cross_entropy, batch_idx_list)
        if not return_topk_divergence:
            return cross_entropy
        divergence = torch.concat(divergence_lst, dim=0)
        if use_dynamic_bsz:
            divergence = restore_dynamic_batch(divergence, batch_idx_list)
        return cross_entropy, divergence

    @GPUMemoryLogger(role="dp actor", logger=logger)
    def update_policy(
        self,
        data: DataProto,
        *,
        return_auxiliary_outputs: bool = False,
    ):
        """Run the production update, with an optional read-only audit sidecar."""

        self.actor_module.train()
        temperature = float(data.meta_info["temperature"])
        return_teacher_student_cross_entropy = bool(
            data.meta_info.get(
                "mopd_return_teacher_student_cross_entropy",
                False,
            )
        )
        return_configured_token_loss = bool(
            data.meta_info.get(
                "mopd_return_configured_token_loss",
                False,
            )
        )
        # Candidate-occurrence audit: return the exact per-position token
        # multiplier passed to the production backward.
        return_applied_token_weight = bool(
            data.meta_info.get("mopd_return_applied_token_weight", False)
        )
        select_keys = [
            "responses",
            "response_mask",
            "input_ids",
            "attention_mask",
            "position_ids",
            "old_log_probs",
            "advantages",
        ]
        batch_keys = set(data.batch.keys())

        def append_batch_key(key: str) -> None:
            if key in batch_keys and key not in select_keys:
                select_keys.append(key)

        for key in (
            "ref_log_prob",
            "base_log_prob",
            "base_ref_log_prob",
            "student_entropy",
            "token_baseline_trajectory_weight",
            "rollout_is_weights",
            "rollout_log_probs",
            "teacher_prefix_mask",
            "student_suffix_mask",
            "student_topk_ids",
            "mopd_domain_loss_scale",
            "mopd_structure_position_mask",
            "mopd_control_position_mask",
            "mopd_answer_state_direction",
            "mopd_brake_window_mask",
            "mopd_adaptive_control_weight",
            "mopd_adaptive_window_weight",
            "mopd_gated_window_weight",
            *PRECOMPUTED_KEYS,
        ):
            append_batch_key(key)
        for key in sorted(batch_keys):
            if key.startswith("region_dpo_"):
                append_batch_key(key)
                continue
            if key.endswith(
                (
                    "_teacher_log_prob",
                    "_teacher_topk_ids",
                    "_teacher_topk_logprobs",
                    "_teacher_student_topk_logprobs",
                    "_teacher_entropy",
                )
            ):
                append_batch_key(key)

        non_tensor_keys = set(data.non_tensor_batch.keys())
        non_tensor_select_keys = [
            key
            for key in (
                "multi_modal_inputs",
                "opd_teacher",
                "sample_id",
                "id",
                "domain",
                "source_domain",
                "ability",
                "data_source",
                "extra_info",
            )
            if key in non_tensor_keys
        ]

        data = data.select(batch_keys=select_keys, non_tensor_batch_keys=non_tensor_select_keys)

        mini_batches = data.split(self.config.ppo_mini_batch_size)
        on_policy = len(mini_batches) == 1 and self.config.ppo_epochs == 1
        if return_teacher_student_cross_entropy and not on_policy:
            raise ValueError(
                "Reusing training-forward teacher-student cross entropy requires "
                "one PPO epoch and one optimizer mini-batch."
            )
        metrics = {}
        teacher_student_cross_entropy_batches = []
        configured_token_loss_batches = []
        configured_token_loss_mask_batches = []
        configured_token_loss_epoch_batches = []
        adaptive_center_mask_batches = []
        adaptive_threshold_pass_mask_batches = []
        applied_token_weight_batches = []
        audit = DomainGradientAudit(self, data.meta_info.get("mopd_full_gradient", {}))
        online_selection_modes = set(audit.config.online_selection_mode_map().values())
        if self.ulysses_sequence_parallel_size > 1 and (
            audit.config.control_token_online_selection_enabled
            or audit.config.control_token_adaptive_neighborhood_enabled
        ):
            raise ValueError(
                "Online Control selection and adaptive-neighborhood metrics "
                "currently require ulysses_sequence_parallel_size=1 so "
                "world-group reductions do not duplicate SP-replicated data."
            )
        if (
            audit.config.control_token_online_selection_enabled
            and online_selection_modes.intersection(
                {*PAIRED_SIGNAL_SELECTION_MODES, TOP_Q_LOSS_ENTROPY_SELECTION_MODE}
            )
            and "student_entropy" not in data.batch
        ):
            raise ValueError(
                "Paired online Control selection requires cached Student "
                "entropy before the optimizer step."
            )
        if (
            audit.config.control_token_online_selection_enabled
            and TOP_Q_LOSS_ENTROPY_SELECTION_MODE in online_selection_modes
            and not on_policy
        ):
            raise ValueError("Q selection requires one PPO epoch and one optimizer mini-batch.")
        if (
            audit.config.control_token_online_selection_enabled
            and TOP_KL_STUDENT_ENTROPY_SELECTION_MODE in online_selection_modes
            and not uses_topk_distill_loss(self.config.policy_loss)
        ):
            raise ValueError(
                "top_kl_student_entropy requires an active Top-K "
                "distillation loss."
            )
        if (
            audit.config.control_token_online_selection_enabled
            and TOP_TEACHER_CONFIDENCE_STUDENT_ENTROPY_SELECTION_MODE
            in online_selection_modes
        ):
            selected_teacher_entropy(
                {**data.batch, **data.non_tensor_batch},
                self.config.policy_loss,
            )
        return_configured_token_loss = (
            return_configured_token_loss
            or audit.config.control_token_online_selection_enabled
        )
        if audit.config.dynamic_weighting_enabled and len(mini_batches) != 1:
            raise ValueError(
                "Dynamic domain loss weighting requires one optimizer "
                "mini-batch per actor update so its gradient norms cover the "
                "entire actor batch."
            )
        if audit.config.all_domain_shared_token_weighting_enabled and (
            len(mini_batches) != 1 or self.config.ppo_epochs != 1
        ):
            raise ValueError(
                "All-domain shared-token loss weighting requires exactly "
                "one optimizer mini-batch and one PPO epoch per actor update "
                "so each Top-K intersection covers the complete global step."
            )
        if audit.config.control_token_speed_weighting_enabled and (
            len(mini_batches) != 1 or self.config.ppo_epochs != 1
        ):
            raise ValueError(
                "Control-token speed weighting requires exactly one optimizer "
                "mini-batch and one PPO epoch per actor update so each speed "
                "observation covers the complete global step."
            )
        from mopd_verl.domain_gradient.occurrence_config import (
            uses_current_step_selection,
            uses_versioned_next_step_selection,
        )

        versioned_next_step = uses_versioned_next_step_selection(audit.config)
        if uses_current_step_selection(audit.config) or versioned_next_step:
            from mopd_verl.domain_gradient.occurrence_config import (
                validate_occurrence_actor,
                validate_occurrence_config,
            )

            validate_occurrence_actor(self.config)
            validate_occurrence_config(audit.config, self.config.policy_loss)
            if len(mini_batches) != 1:
                raise ValueError(
                    "Occurrence selection requires exactly one full actor minibatch."
                )
        if audit.config.control_token_online_selection_enabled and (
            len(mini_batches) != 1 or self.config.ppo_epochs != 1
        ):
            raise ValueError(
                "Online Control-token selection requires exactly one "
                "optimizer mini-batch and one PPO epoch per actor update so "
                "each observation covers one complete global step."
            )
        if audit.config.control_token_adaptive_neighborhood_enabled and (
            len(mini_batches) != 1 or self.config.ppo_epochs != 1
        ):
            raise ValueError(
                "Per-token adaptive neighborhoods require exactly one "
                "optimizer mini-batch and one PPO epoch so threshold metrics "
                "cover one complete global step."
            )
        for _ in range(self.config.ppo_epochs):
            if return_configured_token_loss:
                configured_token_loss_batches = []
                configured_token_loss_mask_batches = []
            # Keep only the final PPO epoch; every weighted selection path
            # requires ppo_epochs == 1.
            applied_token_weight_batches = []
            for mini_batch in mini_batches:
                if self.config.use_dynamic_bsz:
                    max_token_len = self.config.ppo_max_token_len_per_gpu * self.ulysses_sequence_parallel_size
                    micro_batches, batch_idx_list = prepare_dynamic_batch(mini_batch, max_token_len=max_token_len)
                else:
                    batch_idx_list = None
                    self.gradient_accumulation = (
                        self.config.ppo_mini_batch_size // self.config.ppo_micro_batch_size_per_gpu
                    )
                    micro_batches = mini_batch.split(self.config.ppo_micro_batch_size_per_gpu)

                micro_batches = list(micro_batches)
                if str(self.config.loss_agg_mode) == "token-mean":
                    loss_scales = global_token_mean_loss_scales(
                        [
                            micro_batch.batch["response_mask"]
                            for micro_batch in micro_batches
                        ],
                        reduction_device=get_device_id(),
                    )
                else:
                    loss_scales = [
                        (
                            float(micro_batch.batch["response_mask"].shape[0])
                            / float(self.config.ppo_mini_batch_size)
                            if self.config.use_dynamic_bsz
                            else 1.0 / float(self.gradient_accumulation)
                        )
                        for micro_batch in micro_batches
                    ]

                self.actor_optimizer.zero_grad()
                append_to_dict(
                    metrics,
                    audit.run_before_training(
                        micro_batches,
                        loss_scales,
                        on_policy=on_policy,
                        temperature=temperature,
                    ),
                )
                self.actor_optimizer.zero_grad()

                micro_batch_metric_rows = []
                micro_batch_cross_entropy = []
                micro_batch_configured_token_loss = []
                micro_batch_configured_token_loss_mask = []
                micro_batch_selector_token_loss = []
                micro_batch_selector_token_loss_mask = []
                micro_batch_adaptive_metric_components = []
                micro_batch_adaptive_center_mask = []
                micro_batch_adaptive_threshold_pass_mask = []
                micro_batch_applied_token_weight = []
                for micro_batch, loss_scale in zip(micro_batches, loss_scales, strict=True):
                    training_gradient_mask = audit.training_gradient_mask(micro_batch)
                    if return_applied_token_weight:
                        micro_response_mask = micro_batch.batch["response_mask"]
                        applied_weight = (
                            micro_response_mask.float()
                            if training_gradient_mask is None
                            else training_gradient_mask.float()
                            * micro_response_mask.to(
                                training_gradient_mask.device
                            ).float()
                        )
                        # Mirror build_actor_micro_batch_loss: a per-sequence
                        # domain loss scale multiplies the token multiplier.
                        micro_domain_loss_scale = micro_batch.batch.get(
                            "mopd_domain_loss_scale"
                        )
                        if micro_domain_loss_scale is not None:
                            from mopd_verl.full_gradient.loss_support import (
                                domain_loss_gradient_mask,
                            )

                            applied_weight = domain_loss_gradient_mask(
                                micro_domain_loss_scale,
                                micro_response_mask,
                                applied_weight,
                            ) * micro_response_mask.to(applied_weight.device).float()
                        micro_batch_applied_token_weight.append(
                            applied_weight.detach().cpu()
                        )
                    result = build_actor_micro_batch_loss(
                        self,
                        micro_batch,
                        loss_scale_factor=loss_scale,
                        on_policy=on_policy,
                        gradient_mask_override=training_gradient_mask,
                        include_metrics=True,
                        return_teacher_student_cross_entropy=(
                            return_teacher_student_cross_entropy
                        ),
                        return_configured_token_loss=(
                            return_configured_token_loss
                        ),
                        return_token_source_mask=(
                            (
                                audit.config.control_token_weighting_enabled
                                and not audit.config.control_token_adaptive_neighborhood_enabled
                            )
                            or audit.config.all_domain_shared_token_weighting_enabled
                        ),
                        adaptive_neighborhood_spec=(
                            audit.adaptive_neighborhood_spec()
                        ),
                        temperature=temperature,
                    )
                    if self.scaler is not None:
                        self.scaler.scale(result.loss).backward()
                    else:
                        result.loss.backward()
                    micro_batch_metric_rows.append(result.metrics)
                    if result.teacher_student_cross_entropy is not None:
                        micro_batch_cross_entropy.append(
                            result.teacher_student_cross_entropy
                        )
                    if result.configured_token_loss is not None:
                        micro_batch_configured_token_loss.append(
                            result.configured_token_loss
                        )
                    if result.configured_token_loss_mask is not None:
                        micro_batch_configured_token_loss_mask.append(
                            result.configured_token_loss_mask
                        )
                    if result.selector_token_loss is not None:
                        micro_batch_selector_token_loss.append(
                            result.selector_token_loss
                        )
                    if result.selector_token_loss_mask is not None:
                        micro_batch_selector_token_loss_mask.append(
                            result.selector_token_loss_mask
                        )
                    if result.adaptive_metric_components is not None:
                        micro_batch_adaptive_metric_components.append(
                            result.adaptive_metric_components
                        )
                    if result.adaptive_center_mask is not None:
                        micro_batch_adaptive_center_mask.append(
                            result.adaptive_center_mask
                        )
                    if result.adaptive_threshold_pass_mask is not None:
                        micro_batch_adaptive_threshold_pass_mask.append(
                            result.adaptive_threshold_pass_mask
                        )

                if return_teacher_student_cross_entropy:
                    mini_batch_cross_entropy = torch.cat(
                        micro_batch_cross_entropy,
                        dim=0,
                    )
                    if batch_idx_list is not None:
                        mini_batch_cross_entropy = restore_dynamic_batch(
                            mini_batch_cross_entropy,
                            batch_idx_list,
                        )
                    teacher_student_cross_entropy_batches.append(
                        mini_batch_cross_entropy
                    )
                if return_configured_token_loss:
                    mini_batch_configured_token_loss = torch.cat(
                        micro_batch_configured_token_loss,
                        dim=0,
                    )
                    if batch_idx_list is not None:
                        mini_batch_configured_token_loss = restore_dynamic_batch(
                            mini_batch_configured_token_loss,
                            batch_idx_list,
                        )
                    configured_token_loss_batches.append(
                        mini_batch_configured_token_loss
                    )
                    mini_batch_configured_token_loss_mask = torch.cat(
                        micro_batch_configured_token_loss_mask,
                        dim=0,
                    )
                    if batch_idx_list is not None:
                        mini_batch_configured_token_loss_mask = (
                            restore_dynamic_batch(
                                mini_batch_configured_token_loss_mask,
                                batch_idx_list,
                            )
                        )
                    configured_token_loss_mask_batches.append(
                        mini_batch_configured_token_loss_mask
                    )
                if micro_batch_applied_token_weight:
                    mini_batch_applied_token_weight = torch.cat(
                        micro_batch_applied_token_weight,
                        dim=0,
                    )
                    if batch_idx_list is not None:
                        mini_batch_applied_token_weight = restore_dynamic_batch(
                            mini_batch_applied_token_weight,
                            batch_idx_list,
                        )
                    applied_token_weight_batches.append(
                        mini_batch_applied_token_weight
                    )
                if micro_batch_adaptive_metric_components:
                    append_to_dict(
                        metrics,
                        aggregate_adaptive_neighborhood_metrics(
                            micro_batch_adaptive_metric_components,
                            reduce_distributed=True,
                        ),
                    )
                    mini_batch_adaptive_center_mask = torch.cat(
                        micro_batch_adaptive_center_mask,
                        dim=0,
                    )
                    mini_batch_adaptive_threshold_pass_mask = torch.cat(
                        micro_batch_adaptive_threshold_pass_mask,
                        dim=0,
                    )
                    if batch_idx_list is not None:
                        mini_batch_adaptive_center_mask = restore_dynamic_batch(
                            mini_batch_adaptive_center_mask,
                            batch_idx_list,
                        )
                        mini_batch_adaptive_threshold_pass_mask = (
                            restore_dynamic_batch(
                                mini_batch_adaptive_threshold_pass_mask,
                                batch_idx_list,
                            )
                        )
                    adaptive_center_mask_batches.append(
                        mini_batch_adaptive_center_mask
                    )
                    adaptive_threshold_pass_mask_batches.append(
                        mini_batch_adaptive_threshold_pass_mask
                    )

                contribution_metrics, observation_rows = (
                    aggregate_actor_micro_batch_metrics(micro_batch_metric_rows)
                )
                append_to_dict(metrics, contribution_metrics)
                for observation_metrics in observation_rows:
                    append_to_dict(metrics, observation_metrics)

                append_to_dict(metrics, audit.compare_training_gradient())
                grad_norm = self._optimizer_step()
                append_to_dict(metrics, {"actor/grad_norm": grad_norm.detach().item()})
                if torch.isfinite(grad_norm):
                    append_to_dict(
                        metrics,
                        audit.observe_completed_step(
                            micro_batches,
                            micro_batch_configured_token_loss,
                            micro_batch_configured_token_loss_mask,
                            selector_token_loss_batches=(
                                micro_batch_selector_token_loss
                                if TOP_KL_STUDENT_ENTROPY_SELECTION_MODE
                                in online_selection_modes or versioned_next_step
                                else None
                            ),
                            selector_token_loss_mask_batches=(
                                micro_batch_selector_token_loss_mask
                                if TOP_KL_STUDENT_ENTROPY_SELECTION_MODE
                                in online_selection_modes or versioned_next_step
                                else None
                            ),
                        ),
                    )
            if configured_token_loss_batches:
                configured_token_loss_epoch_batches.append(
                    torch.cat(configured_token_loss_batches, dim=0)
                )
        self.actor_optimizer.zero_grad()
        if return_auxiliary_outputs:
            auxiliary_outputs = {}
            if teacher_student_cross_entropy_batches:
                auxiliary_outputs["teacher_student_cross_entropy"] = torch.cat(
                    teacher_student_cross_entropy_batches,
                    dim=0,
                )
            if configured_token_loss_epoch_batches:
                auxiliary_outputs["configured_token_loss"] = torch.stack(
                    configured_token_loss_epoch_batches,
                    dim=0,
                ).mean(dim=0)
                auxiliary_outputs["configured_token_loss_mask"] = torch.cat(
                    configured_token_loss_mask_batches,
                    dim=0,
                )
            if applied_token_weight_batches:
                auxiliary_outputs["mopd_applied_token_weight"] = torch.cat(
                    applied_token_weight_batches,
                    dim=0,
                )
            if adaptive_center_mask_batches:
                auxiliary_outputs["adaptive_center_mask"] = torch.cat(
                    adaptive_center_mask_batches,
                    dim=0,
                )
                auxiliary_outputs["adaptive_threshold_pass_mask"] = torch.cat(
                    adaptive_threshold_pass_mask_batches,
                    dim=0,
                )
            return metrics, auxiliary_outputs
        return metrics
