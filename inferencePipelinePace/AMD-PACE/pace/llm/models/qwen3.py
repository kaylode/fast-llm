# *******************************************************************************
# Modifications Copyright (c) 2025 Advanced Micro Devices, Inc. All rights
# reserved. Notified per clause 4(b) of the license.
# Portions of this file consist of AI-generated content
# *******************************************************************************
# Copyright 2025 The Qwen team, Alibaba Group and the HuggingFace Inc. team.
# All rights reserved.
#
# This implementation adapts the HuggingFace Qwen3 model to the AMD PACE backend
# operator stack, following the same interface used for Qwen2 in this repo.
"""
Qwen3 AMD-PACE backend model

This module mirrors the structure of `qwen2.py` to integrate with the AMD PACE
ops (Linear, MultiHeadAttention, RMSNorm, RotaryEmbedding, MergedMLP) while
respecting Qwen3 architectural differences:
- Optional attention biases in q/k/v/o projections via `config.attention_bias`.
- Per-head RMSNorm on q and k before RoPE (applied over head_dim).
- RoPE parameterization compatible with Qwen3Config (rope_theta / rope_scaling).

Public interface matches Qwen2: `Qwen3ForCausalLM(BaseModelForCausalLM)` with
`load_weights` and `forward(input_ids, kv_cache, attention_mask, inputs_embeds)`.
"""

from typing import Optional, Tuple, Iterable, Callable

import torch
from torch import nn
from transformers import Qwen3Config
from transformers.modeling_attn_mask_utils import AttentionMaskConverter

from pace.llm.outputs import ModelOutput
from pace.llm.configs import OperatorConfig
from pace.llm.models.base_model import BaseModelForCausalLM
from pace.llm.cache import KVCacheBase, KVCacheManager
from pace.llm.ops import (
	Linear,
	MultiHeadAttention,
	RMSNorm,
	RotaryEmbedding,
	MergedMLP,
)


def rotate_half(x: torch.Tensor) -> torch.Tensor:
	"""Rotates half the hidden dims of the input."""
	x1 = x[..., : x.shape[-1] // 2]
	x2 = x[..., x.shape[-1] // 2 :]
	return torch.cat((-x2, x1), dim=-1)


def apply_rotary_pos_emb(
	q: torch.Tensor,
	k: torch.Tensor,
	cos: torch.Tensor,
	sin: torch.Tensor,
	position_ids: Optional[torch.Tensor] = None,
	unsqueeze_dim: int = 1,
) -> Tuple[torch.Tensor, torch.Tensor]:
	"""Applies Rotary Position Embedding to the query and key tensors.

	Args:
		q: Query tensor [..., seqlen, head_dim]
		k: Key tensor [..., seqlen, head_dim]
		cos: Cosine rotary terms [batch, seqlen, head_dim]
		sin: Sine rotary terms [batch, seqlen, head_dim]
		position_ids: Unused, for API compatibility
		unsqueeze_dim: Dimension where cos/sin are unsqueezed to broadcast to q/k
	Returns:
		Tuple of rotated (q, k)
	"""
	cos = cos.unsqueeze(unsqueeze_dim)
	sin = sin.unsqueeze(unsqueeze_dim)
	q_embed = (q * cos) + (rotate_half(q) * sin)
	k_embed = (k * cos) + (rotate_half(k) * sin)
	return q_embed, k_embed


def repeat_kv(hidden_states: torch.Tensor, n_rep: int) -> torch.Tensor:
	"""Repeat KV heads for GQA/MQA -> MHA collation.

	(batch, n_kv_heads, seqlen, head_dim) -> (batch, n_heads, seqlen, head_dim)
	"""
	batch, num_key_value_heads, slen, head_dim = hidden_states.shape
	if n_rep == 1:
		return hidden_states
	hidden_states = hidden_states[:, :, None, :, :].expand(
		batch, num_key_value_heads, n_rep, slen, head_dim
	)
	return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)


class Qwen3Attention(nn.Module):

	def __init__(self, config: Qwen3Config, opconfig: OperatorConfig):
		super().__init__()

		self.config = config
		self.head_dim = getattr(
			config, "head_dim", config.hidden_size // config.num_attention_heads
		)
		self.num_key_value_groups = (
			config.num_attention_heads // config.num_key_value_heads
		)

		# Projections with optional bias (per Qwen3Config.attention_bias)
		use_bias = bool(getattr(config, "attention_bias", False))
		self.q_proj = Linear(
			config.hidden_size,
			config.num_attention_heads * self.head_dim,
			bias=use_bias,
			backend_impl=opconfig.qkv_projection,
		)
		self.k_proj = Linear(
			config.hidden_size,
			config.num_key_value_heads * self.head_dim,
			bias=use_bias,
			backend_impl=opconfig.qkv_projection,
		)
		self.v_proj = Linear(
			config.hidden_size,
			config.num_key_value_heads * self.head_dim,
			bias=use_bias,
			backend_impl=opconfig.qkv_projection,
		)

		self.q_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, backend_impl=opconfig.norm)
		self.k_norm = RMSNorm(self.head_dim, eps=config.rms_norm_eps, backend_impl=opconfig.norm)

		self.attention = MultiHeadAttention(backend_impl=opconfig.attention)
		self.o_proj = Linear(
			config.num_attention_heads * self.head_dim,
			config.hidden_size,
			bias=use_bias,
			backend_impl=opconfig.out_projection,
		)

	def forward(
		self,
		hidden_states: torch.Tensor,
		position_embeddings: Callable,
		kv_cache: KVCacheBase,
		attention_mask: torch.Tensor,
	) -> torch.Tensor:
		...

		input_shape = hidden_states.shape[:-1]  # (B, S)
		# reshape to (B, S, H, D)
		hidden_shape = (*input_shape, -1, self.head_dim)

		# q/k normalization over head_dim before RoPE, per Qwen3 spec
		q_states = self.q_proj(hidden_states).view(hidden_shape)
		k_states = self.k_proj(hidden_states).view(hidden_shape)
		q_states = self.q_norm(q_states)
		k_states = self.k_norm(k_states)

		# transpose to (B, H, S, D)
		query_states = q_states.transpose(1, 2)
		key_states = k_states.transpose(1, 2)
		value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

		# Apply RoPE
		query_states, key_states = position_embeddings(query_states, key_states)

		# Grouped KV expand
		key_states = repeat_kv(key_states, self.num_key_value_groups)
		value_states = repeat_kv(value_states, self.num_key_value_groups)

		# KV Cache
		key_states, value_states = kv_cache.update_cache(
			key_states, value_states, concat_dim=2
		)

		attn_output = self.attention(
			query_states,
			key_states,
			value_states,
			attention_mask=attention_mask,
		)
		attn_output = attn_output.transpose(1, 2).contiguous()

		attn_output = attn_output.reshape(*input_shape, -1).contiguous()
		attn_output = self.o_proj(attn_output)

		return attn_output


class Qwen3DecoderLayer(nn.Module):

	def __init__(self, config: Qwen3Config, opconfig: OperatorConfig):
		super().__init__()
		self.config = config
		self.self_attn = Qwen3Attention(config, opconfig)
		self.mlp = MergedMLP(
			config.hidden_size,
			config.intermediate_size,
			bias=False,
			activation=config.hidden_act,
			gate=True,
			backend_impl=opconfig.mlp,
		)
		self.input_layernorm = RMSNorm(
			config.hidden_size, eps=config.rms_norm_eps, backend_impl=opconfig.norm
		)
		self.post_attention_layernorm = RMSNorm(
			config.hidden_size, eps=config.rms_norm_eps, backend_impl=opconfig.norm
		)

	def forward(
		self,
		hidden_states: torch.Tensor,
		position_embeddings: Callable,
		kv_cache: KVCacheBase,
		attention_mask: torch.Tensor,
	) -> torch.Tensor:

		residual = hidden_states

		hidden_states = self.input_layernorm(hidden_states)

		hidden_states = self.self_attn(
			hidden_states, position_embeddings, kv_cache, attention_mask
		)
		hidden_states = residual + hidden_states

		residual = hidden_states
		hidden_states = self.post_attention_layernorm(hidden_states)
		hidden_states = self.mlp(hidden_states)
		hidden_states = residual + hidden_states

		return hidden_states


class Qwen3Model(nn.Module):

	def __init__(self, config: Qwen3Config, opconfig: OperatorConfig):
		super().__init__()

		self.config = config
		self.padding_idx = config.pad_token_id

		self.attn_mask_converter = AttentionMaskConverter(
			is_causal=True, sliding_window=None
		)

		self.embed_tokens = nn.Embedding(
			config.vocab_size, config.hidden_size, self.padding_idx
		)
		self.layers = nn.ModuleList(
			[
				Qwen3DecoderLayer(config, opconfig)
				for _ in range(config.num_hidden_layers)
			]
		)
		self.norm = RMSNorm(
			config.hidden_size, eps=config.rms_norm_eps, backend_impl=opconfig.norm
		)

		# Use Qwen3 head_dim for rotary dimension. Try to read rope_scaling/rope_theta
		rope_scaling = getattr(config, "rope_scaling", None)
		rope_theta = getattr(config, "rope_theta", 10000.0)
		self.rotary_emb = RotaryEmbedding(
			rope_scaling=rope_scaling,
			rotary_dim=getattr(config, "head_dim", config.hidden_size // config.num_attention_heads),
			max_position_embeddings=config.max_position_embeddings,
			rope_theta=rope_theta,
			backend_impl=opconfig.rope,
		)

	def forward(
		self,
		input_ids: torch.LongTensor,
		kv_cache: KVCacheManager,
		attention_mask: torch.Tensor,
		inputs_embeds: Optional[torch.Tensor] = None,
	) -> torch.Tensor:

		# retrieve input_ids and inputs_embeds
		if input_ids is not None and inputs_embeds is not None:
			raise ValueError(
				"You cannot specify both input_ids and inputs_embeds at the same time"
			)

		past_key_values_length = len(kv_cache)

		org_input_size = input_ids.size(1)
		input_ids = input_ids[:, past_key_values_length:]

		input_shape = input_ids.shape

		if inputs_embeds is None:
			inputs_embeds = self.embed_tokens(input_ids)

		# 4d mask is passed through the layers
		key_value_length = input_shape[-1] + past_key_values_length
		hf_attention_mask = self.attn_mask_converter.to_4d(
			attention_mask,
			input_shape[-1],
			key_value_length=key_value_length,
			dtype=inputs_embeds.dtype,
		)
		position_ids = attention_mask.long().cumsum(-1) - 1
		position_ids.masked_fill_(attention_mask == 0, 1)
		if kv_cache:
			position_ids = position_ids[:, -input_ids.shape[1] :]

		hidden_states = inputs_embeds
		# AMD RotaryEmbedding returns a callable that applies RoPE to (q, k)
		position_embeddings: Callable = self.rotary_emb(hidden_states, position_ids)

		hf_attention_mask = kv_cache.update_mask(hf_attention_mask, org_input_size)

		for idx, decoder_layer in enumerate(self.layers):
			hidden_states = decoder_layer(
				hidden_states, position_embeddings, kv_cache[idx], hf_attention_mask
			)

		hidden_states = self.norm(hidden_states)
		return hidden_states


class Qwen3ForCausalLM(BaseModelForCausalLM):

	rename_layers = {
		"up_proj": "up_proj.linear",
		"gate_proj": "gate_proj.linear",
	}

	def __init__(self, config: Qwen3Config, opconfig: OperatorConfig):
		super().__init__(config)
		self.config = config
		self.model = Qwen3Model(config, opconfig)
		self.lm_head = Linear(
			config.hidden_size,
			config.vocab_size,
			bias=False,
			backend_impl=opconfig.lm_head,
		)

	def load_weights(self, weight_iterator: Iterable[Tuple[str, torch.Tensor]]):

		params_dict = dict(self.named_parameters(remove_duplicate=False))

		if self.config.tie_word_embeddings:
			self.lm_head.weight = self.model.embed_tokens.weight
		for name, weight in weight_iterator:
			name = self.rename_fused_params(name)
			if "rotary_emb.inv_freq" in name:
				continue
			if "rotary_emb.cos_cached" in name or "rotary_emb.sin_cached" in name:
				# Models trained using ColossalAI may include these tensors in
				# the checkpoint. Skip them.
				continue
			if self.config.tie_word_embeddings and "lm_head.weight" in name:
				continue

			if name.endswith(".bias") and name not in params_dict:
				continue

			assert params_dict[name].size() == weight.size()
			params_dict[name].data.copy_(weight)

	def forward(
		self,
		input_ids: torch.LongTensor,
		kv_cache: KVCacheManager,
		attention_mask: torch.Tensor,
		inputs_embeds: Optional[torch.Tensor] = None,
	) -> ModelOutput:
		model_output = self.model(
			input_ids, kv_cache, attention_mask, inputs_embeds=inputs_embeds
		)
		logits = self.lm_head(model_output)

		return ModelOutput(logits=logits)

