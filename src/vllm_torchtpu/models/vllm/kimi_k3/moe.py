# SPDX-FileCopyrightText: Copyright contributors to the vLLM project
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
"""Kimi MoE routed through vLLM's TPU Pallas fused-MoE backend."""

from __future__ import annotations

from collections.abc import Callable
from typing import TYPE_CHECKING, cast

import torch
from torch import nn
from vllm.config import get_current_vllm_config_or_none
from vllm.distributed import (
    get_dp_group,
    get_tensor_model_parallel_rank,
    tensor_model_parallel_all_reduce,
)
from vllm.model_executor.layers.linear import (
    LinearBase,
    UnquantizedLinearMethod,
)
from vllm.model_executor.layers.quantization import QuantizationConfig
from vllm.transformers_utils.configs.kimi_linear import KimiLinearConfig

from vllm_torchtpu import envs
from vllm_torchtpu.distributed.dp_tp_mesh import build_dp_tp_mesh
from vllm_torchtpu.distributed.ep_mesh import ep_device_ids
from vllm_torchtpu.distributed.intra_chip import get_intra_chip_group
from vllm_torchtpu.distributed.pcp import get_pcp_world_size
from vllm_torchtpu.kernels.megablox.gmm_v6e_planar_t_b11 import (
    FUSED_DECODE_MOE_MAX_TOKENS,
    FUSED_VERIFY_MOE_MAX_TOKENS,
    is_supported_by_planar_t_b11,
)
from vllm_torchtpu.layers.adapter import moe_routing, token_padding
from vllm_torchtpu.layers.adapter.custom_ops.kimi_moe_ep_overlap_op import (
    MoeOverlapConfig,
    build_kimi_moe_ep_overlap_op,
)
from vllm_torchtpu.layers.adapter.gated_mlp import SituAndMul
from vllm_torchtpu.layers.adapter.latent_moe import LatentMoE
from vllm_torchtpu.layers.adapter.latent_proj_intra_chip import (
    IntraChipColumnParallelLinear,
)
from vllm_torchtpu.layers.adapter.linear_common import (
    KEEP_VLLM_LAYOUT_ATTR,
    WEIGHT_FLIPPED_ATTR,
)
from vllm_torchtpu.layers.adapter.moe_hierarchical import hierarchical_split_or_none
from vllm_torchtpu.layers.adapter.quantization.compressed_tensors.compressed_tensors_moe.compressed_tensors_moe_w4an_mxfp4 import (  # noqa: E501
    VllmCompressedTensorsW4ANMxfp4MoEMethod,
)
from vllm_torchtpu.moe_reference_parity import get_moe_reference_parity
from vllm_torchtpu.tpu_info import get_chip_version
from vllm_torchtpu.utils import fresh_buffer

from .collective_ops import FusedPrefillCollectives
from .layers import KimiMLP

if TYPE_CHECKING:
    from vllm_torchtpu.layers.adapter.quantization.configs import TpuRoutedExperts


def pack_dispatch_metadata(
    topk_ids: torch.Tensor, topk_weights: torch.Tensor
) -> torch.Tensor:
    """Pack `topk_ids[B, K]` and `topk_weights[B, K]` into `[B, 3K]` bf16."""
    ids = topk_ids.to(torch.int32)
    low = (ids & 0xFF).to(torch.bfloat16)
    high = ((ids >> 8) & 0xFF).to(torch.bfloat16)
    return torch.cat((low, high, topk_weights.to(torch.bfloat16)), dim=-1)


def _unbiased_bf16_weight(layer: nn.Module) -> torch.Tensor | None:
    """The weight of an unquantized, unbiased bf16 linear layer, else None."""
    assert isinstance(layer, LinearBase)
    if not isinstance(layer.quant_method, UnquantizedLinearMethod):
        return None
    weight = layer.weight
    assert isinstance(weight, torch.Tensor)
    if layer.bias is not None or weight.dtype != torch.bfloat16:
        return None
    return weight


def _kn_weight(layer: nn.Module, weight: torch.Tensor) -> torch.Tensor:
    """`weight` of `layer` in the `[n_in, n_out]` layout."""
    if getattr(layer, WEIGHT_FLIPPED_ATTR, False) and not getattr(
        layer, KEEP_VLLM_LAYOUT_ATTR, False
    ):
        return weight
    return weight.t().contiguous()


class KimiMoE(LatentMoE):
    """Standard or latent Kimi MoE, with Kimi K3's sequence-parallel prefill."""

    def __init__(
        self,
        config: KimiLinearConfig,
        quant_config: QuantizationConfig | None,
        prefix: str,
    ) -> None:
        assert config.num_experts is not None
        assert config.num_experts_per_token is not None
        assert config.moe_intermediate_size is not None

        prefill_group = None
        shared_group = None
        if envs.TPU_K3_SP_PREFILL:
            prefill_group = FusedPrefillCollectives(prefix)
            shared_group = get_intra_chip_group()
            if shared_group is None or shared_group.world_size != 2:
                raise ValueError("K3 SP prefill needs a physical two-core chip group")

        shared_experts = (
            KimiMLP(
                config.hidden_size,
                config.moe_intermediate_size * config.num_shared_experts,
                config.hidden_act,
                quant_config=quant_config,
                prefix=f"{prefix}.shared_experts",
                reduce_results=False,
                tp_group=shared_group,
                situ_beta=config.activation_situ_beta,
                situ_linear_beta=config.activation_situ_linear_beta,
            )
            if config.num_shared_experts > 0
            else None
        )
        super().__init__(
            hidden_size=config.hidden_size,
            num_experts=config.num_experts,
            top_k=config.num_experts_per_token,
            intermediate_size=config.moe_intermediate_size,
            hidden_act=config.hidden_act,
            quant_config=quant_config,
            prefix=prefix,
            shared_experts=shared_experts,
            scoring_func=config.moe_router_activation_func,
            renormalize=config.moe_renormalize,
            routed_scaling_factor=config.routed_scaling_factor,
            use_score_correction_bias=True,
            latent_size=config.routed_expert_hidden_size,
            latent_norm_eps=(
                config.rms_norm_eps if config.latent_moe_use_norm else None
            ),
            use_grouped_topk=config.use_grouped_topk,
            num_expert_group=config.num_expert_group,
            topk_group=config.topk_group,
            situ_beta=config.activation_situ_beta,
            situ_linear_beta=config.activation_situ_linear_beta,
            min_intermediate_per_partition=getattr(
                config, "min_moe_intermediate_per_partition", 128
            ),
        )
        self.prefill_group = prefill_group
        self.shared_group = shared_group
        if self.shared_group is not None and not hasattr(
            self.experts.routed_experts.quant_method, "apply_with_routing"
        ):
            raise ValueError("K3 SP prefill requires the native MXFP4 MoE backend")
        vllm_config = get_current_vllm_config_or_none()
        self._fused_decode_max_tokens = (
            FUSED_VERIFY_MOE_MAX_TOKENS
            if vllm_config is not None and vllm_config.speculative_config is not None
            else FUSED_DECODE_MOE_MAX_TOKENS
        )
        self.packed_moe_out_weight: torch.Tensor | None
        self.w_routed_down_tp: torch.Tensor | None
        self.w_shared_gu: torch.Tensor | None
        self._tp_rank: torch.Tensor | None
        self.register_buffer("packed_moe_out_weight", None, persistent=False)
        self.register_buffer("w_routed_down_tp", None, persistent=False)
        self.register_buffer("w_shared_gu", None, persistent=False)
        self.register_buffer("_tp_rank", None, persistent=False)
        self._ep_overlap_op: Callable[..., torch.Tensor] | None = None
        self._uses_ep_overlap = (
            self._resolve_ep_overlap_layout()
            and self._routed_experts_load_as_planar_t()
            and not get_moe_reference_parity(vllm_config).topk_weights_float32
        )
        if self._uses_ep_overlap:
            cast(
                VllmCompressedTensorsW4ANMxfp4MoEMethod,
                self.experts.routed_experts.quant_method,
            )._ep_overlap_armed = True

    def _resolve_ep_overlap_layout(self) -> bool:
        """Whether the parallel layout fits the fused EP-overlap layer exit."""
        down_proj = self.routed_expert_down_proj
        up_proj = self.routed_expert_up_proj
        return (
            self.use_ep
            and self.tp_size > 1
            and self.shared_group is None
            and self.shared_experts is not None
            and isinstance(down_proj, IntraChipColumnParallelLinear)
            and isinstance(up_proj, IntraChipColumnParallelLinear)
            and down_proj.tp_size == self.tp_size
            and up_proj.tp_size == self.tp_size
            and get_dp_group().world_size > 1
            and get_pcp_world_size() == 1
            and hierarchical_split_or_none() is None
        )

    def _routed_experts_load_as_planar_t(self) -> bool:
        """Whether the routed experts will load in the planar_t MXFP4 layout."""
        routed = cast("TpuRoutedExperts", self.experts.routed_experts)
        quant_method = routed.quant_method
        return (
            isinstance(quant_method, VllmCompressedTensorsW4ANMxfp4MoEMethod)
            and envs.MOE_REQUANTIZE_BLOCK_SIZE is None
            and is_supported_by_planar_t_b11(
                routed.w13_weight_packed.shape[-1] * 2,
                routed.w2_weight_packed.shape[-1] * 2,
                chip_version=get_chip_version(),
                activation=quant_method.resolve_tpu_activation(routed),
            )
        )

    def process_weights_after_loading(self) -> None:
        """Build the fused EP-overlap layer exit where it applies."""
        self.initialize_dummy_router()
        if self._uses_ep_overlap:
            self._pack_ep_overlap_weights()
            self._build_ep_overlap_op()

    def _pack_ep_overlap_weights(self) -> None:
        """Set the weights the EP-overlap layer exit reads."""
        assert self.shared_experts is not None
        shared_experts = cast(KimiMLP, self.shared_experts)
        down_proj = self.routed_expert_down_proj
        up_proj = self.routed_expert_up_proj
        assert isinstance(down_proj, IntraChipColumnParallelLinear)
        assert isinstance(up_proj, IntraChipColumnParallelLinear)
        layers = (
            shared_experts.gate_up_proj,
            down_proj,
            shared_experts.down_proj,
            up_proj,
        )
        weights: list[torch.Tensor] = []
        for layer in layers:
            weight = _unbiased_bf16_weight(layer)
            if weight is None:
                raise ValueError(
                    "[kimi_moe] the EP-overlap layer exit needs unquantized, "
                    f"unbiased bf16 shared-expert and latent projections ({layer})"
                )
            weights.append(weight)

        with torch.no_grad():
            w_shared_gu, w_down, w_shared_down, w_up = (
                _kn_weight(layer, weight.data)
                for layer, weight in zip(layers, weights, strict=True)
            )
            hidden_size = w_shared_gu.shape[0]
            latent_dim = w_up.shape[0]
            latent_local = latent_dim // self.tp_size
            assert w_down.shape == (hidden_size, latent_local), (
                f"[kimi_moe] routed down weight {tuple(w_down.shape)} is not this "
                f"rank's {(hidden_size, latent_local)} share of latent dim "
                f"{latent_dim} over TP {self.tp_size}"
            )
            assert latent_local * self.tp_size == latent_dim
            assert w_shared_down.shape[1] == hidden_size
            up_group = up_proj.shard_group
            full_w_up = up_group.all_gather(w_up, dim=-1)
            assert full_w_up.shape == (latent_dim, hidden_size), (
                f"[kimi_moe] gathered routed up weight {tuple(full_w_up.shape)} != "
                f"{(latent_dim, hidden_size)}"
            )
            rank = up_group.rank_in_group
            w_up_row = full_w_up[rank * latent_local : (rank + 1) * latent_local, :]
            self.w_routed_down_tp = fresh_buffer(w_down.contiguous())
            self.w_shared_gu = fresh_buffer(w_shared_gu.contiguous())
            self.packed_moe_out_weight = fresh_buffer(
                torch.cat((w_shared_down, w_up_row), dim=0)
            )
            for weight in weights:
                weight.data = torch.empty(0, dtype=weight.dtype, device=weight.device)

    def _build_ep_overlap_op(self) -> None:
        """Build the fused EP-overlap op for the split entry weights."""
        assert self.shared_experts is not None and self.w_shared_gu is not None
        routed = cast("TpuRoutedExperts", self.experts.routed_experts)
        act_fn = cast(KimiMLP, self.shared_experts).act_fn
        if not isinstance(act_fn, SituAndMul):
            raise NotImplementedError(
                f"shared_experts activation {type(act_fn).__name__} is not supported "
                "by the EP-overlap op"
            )
        routed_activation = cast(
            VllmCompressedTensorsW4ANMxfp4MoEMethod, routed.quant_method
        ).tpu_activation
        assert routed_activation is not None, (
            "[kimi_moe] the routed experts must finish weight loading before "
            "the EP-overlap op is built"
        )
        norm = self.routed_expert_norm
        cfg = MoeOverlapConfig(
            routed_activation=routed_activation,
            topk=int(routed.moe_config.experts_per_token),
            use_norm=norm is not None,
            rms_eps=float(norm.variance_epsilon) if norm is not None else 0.0,
            situ_beta=float(act_fn.beta),
            situ_linear_beta=(
                None if act_fn.linear_beta is None else float(act_fn.linear_beta)
            ),
            fused_decode_max_tokens=self._fused_decode_max_tokens,
        )
        self._tp_rank = torch.tensor(
            [[get_tensor_model_parallel_rank()]],
            dtype=torch.int32,
            device=self.w_shared_gu.device,
        )
        ep_device_ids()
        self._ep_overlap_op = build_kimi_moe_ep_overlap_op(build_dp_tp_mesh(), cfg)

    def forward(
        self, hidden_states: torch.Tensor, sequence_parallel: bool = False
    ) -> torch.Tensor:
        if sequence_parallel or self.shared_group is not None:
            return self._forward_expert_parallel(hidden_states, sequence_parallel)
        if self._ep_overlap_op is not None:
            num_tokens, hidden_size = hidden_states.shape
            output = self._forward_ep_overlap(hidden_states.view(-1, hidden_size))
            return output.view(num_tokens, hidden_size)
        return super().forward(hidden_states)

    def _forward_ep_overlap(self, hidden_states: torch.Tensor) -> torch.Tensor:
        """Route, run the fused EP-overlap op, then the packed exit matmul."""
        ep_overlap_op = self._ep_overlap_op
        assert ep_overlap_op is not None
        assert self.w_routed_down_tp is not None
        assert self.w_shared_gu is not None
        assert self.packed_moe_out_weight is not None
        assert self._tp_rank is not None
        router_logits, _ = self.gate(hidden_states)
        routed = cast("TpuRoutedExperts", self.experts.routed_experts)
        topk_weights, topk_ids = moe_routing.route(routed, hidden_states, router_logits)
        topk_ids, topk_weights = token_padding.zero_routing_weights_for_padding(
            topk_ids, topk_weights, is_local_tensor=True
        )
        packed_meta = pack_dispatch_metadata(topk_ids, topk_weights)
        routed_down_local = hidden_states @ self.w_routed_down_tp
        operands = [
            hidden_states,
            routed_down_local,
            packed_meta,
            self.w_shared_gu,
            routed.w13_weight[None, None],
            routed.w2_weight[None, None],
            routed.w13_weight_scale[None, None],
            routed.w2_weight_scale[None, None],
        ]
        if self.routed_expert_norm is not None:
            operands.append(self.routed_expert_norm.weight)
        assert routed._experts_start is not None
        operands += [routed._experts_start.reshape(1, 1), self._tp_rank]
        combined_in = ep_overlap_op(*operands)
        out_partial = combined_in @ self.packed_moe_out_weight
        return tensor_model_parallel_all_reduce(out_partial)

    def _forward_expert_parallel(
        self, hidden_states: torch.Tensor, sequence_parallel: bool
    ) -> torch.Tensor:
        """Run EP experts with sharded or replicated tokens, then add shared experts."""
        if sequence_parallel and (
            isinstance(self.routed_expert_down_proj, IntraChipColumnParallelLinear)
            or isinstance(self.routed_expert_up_proj, IntraChipColumnParallelLinear)
        ):
            raise ValueError(
                "Column-sharded latent MoE projections "
                "(TPU_LATENT_PROJ_TP / TPU_LATENT_PROJ_INTRA_CHIP_TP) "
                "require replicated token inputs and are incompatible with "
                "sequence-parallel MoE (TPU_K3_SP_PREFILL)."
            )
        group = self.prefill_group
        assert group is not None
        router_logits, _ = self.gate(hidden_states)
        latent = hidden_states
        if self.routed_expert_down_proj is not None:
            latent, _ = self.routed_expert_down_proj(latent)
        routed = self.experts.routed_experts
        if sequence_parallel:
            method = cast(
                "VllmCompressedTensorsW4ANMxfp4MoEMethod", routed.quant_method
            )
            weights, ids = moe_routing.route(
                routed,
                latent,
                router_logits,
                topk_weights_float32=method._tpu_topk_weights_float32,
            )
            latent, weights, ids = group.gather_moe_inputs(
                latent, weights, ids, num_experts=self.gate.output_size
            )
            output = method.apply_with_routing(routed, latent, weights, ids)
        else:
            output = routed.quant_method.apply_monolithic(routed, latent, router_logits)
        output = (
            group.reduce_scatter(output, dim=0)
            if sequence_parallel
            else group.all_reduce(output)
        )
        if self.routed_expert_norm is not None:
            output = self.routed_expert_norm(output)
        if self.routed_expert_up_proj is not None:
            output, _ = self.routed_expert_up_proj(output)
        if self.shared_experts is not None:
            output = output + self.shared_experts(
                hidden_states, sequence_parallel=sequence_parallel
            )
        return output
