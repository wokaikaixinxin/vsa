from __future__ import annotations

import copy
import torch
from torch import Tensor, nn
from transformers import HubertModel
from transformers import AutoModel
import torch.nn.functional as F
from typing import Optional

from .configuration_vsa import VSAConfig


class HubertSpeechEncoder(nn.Module):

    def __init__(
        self,
        model_name_or_path: str,
        vsa_hidden_dim: int,
        local_files_only: bool = False,
        normalize_waveform: bool = True,
        frozen: bool = True,
    ) -> None:
        super().__init__()

        self.backbone = HubertModel.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.enc_hidden_dim = int(self.backbone.config.hidden_size)
        self.audio_projection = nn.Linear(self.enc_hidden_dim, vsa_hidden_dim)

        self.normalize_waveform = normalize_waveform
        self.frozen = frozen

        if self.frozen:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def forward(
        self,
        waveform: torch.Tensor,
        attention_mask: torch.Tensor | None = None, # todo: attention_mask需要吗
    ) -> tuple[torch.Tensor, torch.Tensor]:
        if attention_mask is None:
            attention_mask = torch.ones_like(waveform, dtype=torch.long)

        if self.normalize_waveform: # todo:这是干什么呢
            valid = attention_mask.to(dtype=waveform.dtype)
            count = valid.sum(dim=1, keepdim=True).clamp_min(1.0)
            mean = (waveform * valid).sum(dim=1, keepdim=True) / count
            variance = (((waveform - mean) * valid).square().sum(dim=1, keepdim=True) / count)
            waveform = (waveform - mean) / variance.clamp_min(1e-7).sqrt()
            waveform = waveform.masked_fill(attention_mask == 0, 0.0)

        outputs = self.backbone(input_values=waveform, attention_mask=attention_mask)
        tokens = outputs.last_hidden_state
        frame_mask = self.backbone._get_feature_vector_attention_mask(tokens.shape[1], attention_mask)
        tokens = self.audio_projection(tokens.to(dtype=self.audio_projection.weight.dtype))
        return tokens, ~frame_mask.bool()


class DINOv3VisionEncoder(nn.Module):
    def __init__(
            self,
            model_name_or_path: str,
            vsa_hidden_dim: int,
            dropout: float = 0.1,
            local_files_only: bool = False,
            frozen: bool = True,
    ) -> None:
        super().__init__()
        # Vision Encoder DINOv3
        self.backbone = AutoModel.from_pretrained(
            model_name_or_path,
            local_files_only=local_files_only,
        )
        self.enc_hidden_dim = int(self.backbone.config.hidden_size)
        self.patch_size = int(self.backbone.config.patch_size)
        self.prefix_tokens = int(self.backbone.config.num_register_tokens) + 1

        # Projection
        inter_dim = max(vsa_hidden_dim * 4, self.enc_hidden_dim // 2)
        self.input_norm = nn.LayerNorm(self.enc_hidden_dim)
        self.mlp = nn.Sequential(
            nn.Linear(self.enc_hidden_dim, inter_dim),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(inter_dim, vsa_hidden_dim),
        )
        self.skip = nn.Linear(self.enc_hidden_dim, vsa_hidden_dim, bias=False)
        self.output_norm = nn.LayerNorm(vsa_hidden_dim)

        # Freeze
        self.frozen = frozen
        if frozen:
            self.backbone.requires_grad_(False)
            self.backbone.eval()

    def train(self, mode: bool = True):
        super().train(mode)
        if self.frozen:
            self.backbone.eval()
        return self

    def _encode_images(self, pixel_values: torch.Tensor) -> torch.Tensor:
        height, width = pixel_values.shape[-2:]
        if height % self.patch_size or width % self.patch_size:
            raise ValueError(
                f"DINOv3 input size {(height, width)} must be divisible by patch size {self.patch_size}")

        outputs = self.backbone(pixel_values=pixel_values, output_hidden_states=True)
        last_hidden = outputs.last_hidden_state
        expected_patches = (height // self.patch_size) * (width // self.patch_size)
        if last_hidden.shape[1] == expected_patches + self.prefix_tokens:
            return last_hidden[:, self.prefix_tokens:, :]
        elif last_hidden.shape[1] == expected_patches:
            return last_hidden
        else:
            RuntimeError(
                f"DINOv3 produced {last_hidden.shape[1]} tokens; expected {expected_patches} patches "
                f"or {expected_patches + self.prefix_tokens} tokens including prefixes")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        batch_size, num_views = pixel_values.shape[:2]
        view_tokens = []
        for view_idx in range(num_views):
            view_token = self._encode_images(pixel_values[:, view_idx])
            view_tokens.append(view_token)
        tokens = torch.stack(view_tokens, dim=1)

        # projection
        output = self.output_norm(self.skip(tokens) + self.mlp(self.input_norm(tokens)))
        return output


def _get_clones(module, N, layer_share=False):
    # import ipdb; ipdb.set_trace()
    if layer_share:
        return nn.ModuleList([module for i in range(N)])
    else:
        return nn.ModuleList([copy.deepcopy(module) for i in range(N)])

class DropPath(nn.Module):
    """Stochastic depth (DropPath) per sample, for residual blocks.

    Identity when ``drop_prob`` is 0 or outside training. See `Deep Networks with Stochastic Depth
    <https://arxiv.org/abs/1603.09382>`_.
    """

    def __init__(self, drop_prob: float = 0.0) -> None:
        super().__init__()
        self.drop_prob = drop_prob

    def forward(self, hidden_states: torch.Tensor) -> torch.Tensor:
        if self.drop_prob == 0.0 or not self.training:
            return hidden_states
        keep_prob = 1 - self.drop_prob
        shape = (hidden_states.shape[0],) + (1,) * (hidden_states.ndim - 1)
        random_tensor = torch.rand(shape, dtype=hidden_states.dtype, device=hidden_states.device)
        random_tensor = torch.floor(random_tensor + keep_prob)
        return hidden_states.div(keep_prob) * random_tensor

    def extra_repr(self) -> str:
        return f"p={self.drop_prob}"

class BiMultiHeadAttention(nn.Module):
    def __init__(self, d_model, encoder_ffn_dim, encoder_attention_heads, fusion_dropout,):
        super().__init__()

        vision_dim = speech_dim = d_model
        embed_dim = encoder_ffn_dim // 2
        num_heads = encoder_attention_heads // 2
        dropout = fusion_dropout

        self.embed_dim = embed_dim
        self.num_heads = num_heads
        self.head_dim = embed_dim // num_heads
        self.vision_dim = vision_dim
        self.speech_dim = speech_dim

        if self.head_dim * self.num_heads != self.embed_dim:
            raise ValueError(
                f"`embed_dim` must be divisible by `num_heads` (got `embed_dim`: {self.embed_dim} and `num_heads`: {self.num_heads})."
            )
        self.scale = self.head_dim ** (-0.5)
        self.dropout = dropout

        self.vision_proj = nn.Linear(self.vision_dim, self.embed_dim)
        self.speech_proj = nn.Linear(self.speech_dim, self.embed_dim)
        self.values_vision_proj = nn.Linear(self.vision_dim, self.embed_dim)
        self.values_speech_proj = nn.Linear(self.speech_dim, self.embed_dim)

        self.out_vision_proj = nn.Linear(self.embed_dim, self.vision_dim)
        self.out_speech_proj = nn.Linear(self.embed_dim, self.speech_dim)

    def _reshape(self, tensor: torch.Tensor, seq_len: int, batch_size: int):
        return tensor.view(batch_size, seq_len, self.num_heads, self.head_dim).transpose(1, 2).contiguous()

    def forward(
        self,
        vision_features: torch.FloatTensor,
        speech_features: torch.FloatTensor,
        vision_attention_mask: torch.BoolTensor | None = None,
        speech_attention_mask: torch.BoolTensor | None = None,
    ) -> tuple[tuple[torch.FloatTensor, torch.FloatTensor], tuple[torch.FloatTensor, torch.FloatTensor]]:
        """Image-to-speech and speech-to-image cross-attention

        Args:
            vision_features (`torch.FloatTensor` of shape `(batch_size, vision_sequence_length, hidden_dim)`):
                Projected flattened image features generated by the vision backbone.
            speech_features (`torch.FloatTensor` of shape `(batch_size, speech_sequence_length, hidden_dim)`):
                Projected speech features generated by the speech encoder.
            vision_attention_mask (`torch.BoolTensor`, **optional**):
                Attention mask for image-to-speech cross-attention. False for real tokens and True for padding tokens.
            speech_attention_mask (`torch.BoolTensor`, **optional**):
                Attention mask for speech-to-image cross-attention. False for real tokens and True for padding tokens.

        Returns:
            `tuple(tuple(torch.FloatTensor), tuple(torch.FloatTensor))` where each inner tuple comprises an attention
            output and weights:
            - **vision_attn_output** (`torch.FloatTensor` of shape `(batch_size, vision_sequence_length, hidden_din)`)
              --
                Output of the image-to-speech cross-attention layer.
            - **vision_attn_weights** (`torch.FloatTensor` of shape `(batch_size, num_heads, vision_sequence_length,
              vision_sequence_length)`) --
                Attention weights of the image-to-speech cross-attention layer.
            - **speech_attn_output** (`torch.FloatTensor` of shape `(batch_size, speech_sequence_length, hidden_dim)`) --
                Output of the speech-to-image cross-attention layer.
            - **speech_attn_weights** (`torch.FloatTensor` of shape `(batch_size, num_heads, speech_sequence_length,
              speech_sequence_length)`) --
                Attention weights of the speech-to-image cross-attention layer.
        """
        batch_size, tgt_len, _ = vision_features.size()

        vision_query_states = self.vision_proj(vision_features) * self.scale
        vision_query_states = self._reshape(vision_query_states, tgt_len, batch_size)

        speech_key_states = self.speech_proj(speech_features)
        speech_key_states = self._reshape(speech_key_states, -1, batch_size)

        vision_value_states = self.values_vision_proj(vision_features)
        vision_value_states = self._reshape(vision_value_states, -1, batch_size)

        speech_value_states = self.values_speech_proj(speech_features)
        speech_value_states = self._reshape(speech_value_states, -1, batch_size)

        proj_shape = (batch_size * self.num_heads, -1, self.head_dim)

        vision_query_states = vision_query_states.view(*proj_shape)
        speech_key_states = speech_key_states.view(*proj_shape)
        vision_value_states = vision_value_states.view(*proj_shape)
        speech_value_states = speech_value_states.view(*proj_shape)

        src_len = speech_key_states.size(1)
        attn_weights = torch.bmm(vision_query_states, speech_key_states.transpose(1, 2))  # bs*nhead, nimg, ntxt

        if attn_weights.size() != (batch_size * self.num_heads, tgt_len, src_len):
            raise ValueError(
                f"Attention weights should be of size {(batch_size * self.num_heads, tgt_len, src_len)}, but is {attn_weights.size()}"
            )

        attn_weights = attn_weights - attn_weights.max()
        # Do not increase -50000/50000, data type half has quite limited range
        attn_weights = torch.clamp(attn_weights, min=-50000, max=50000)

        attn_weights_transposed = attn_weights.transpose(1, 2)
        speech_attn_weights = attn_weights_transposed - torch.max(attn_weights_transposed, dim=-1, keepdim=True)[0]

        # Do not increase -50000/50000, data type half has quite limited range
        speech_attn_weights = torch.clamp(speech_attn_weights, min=-50000, max=50000)

        # mask vision for language
        if vision_attention_mask is not None:
            vision_attention_mask = (
                vision_attention_mask[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            )
            speech_attn_weights.masked_fill_(vision_attention_mask, float("-inf"))

        speech_attn_weights = speech_attn_weights.softmax(dim=-1)

        # mask language for vision
        if speech_attention_mask is not None:
            speech_attention_mask = speech_attention_mask[:, None, None, :].repeat(1, self.num_heads, 1, 1).flatten(0, 1)
            attn_weights.masked_fill_(speech_attention_mask, float("-inf"))
        vision_attn_weights = attn_weights.softmax(dim=-1)

        vision_attn_probs = F.dropout(vision_attn_weights, p=self.dropout, training=self.training)
        speech_attn_probs = F.dropout(speech_attn_weights, p=self.dropout, training=self.training)

        vision_attn_output = torch.bmm(vision_attn_probs, speech_value_states)
        speech_attn_output = torch.bmm(speech_attn_probs, vision_value_states)

        if vision_attn_output.size() != (batch_size * self.num_heads, tgt_len, self.head_dim):
            raise ValueError(
                f"`vision_attn_output` should be of size {(batch_size, self.num_heads, tgt_len, self.head_dim)}, but is {vision_attn_output.size()}"
            )

        if speech_attn_output.size() != (batch_size * self.num_heads, src_len, self.head_dim):
            raise ValueError(
                f"`speech_attn_output` should be of size {(batch_size, self.num_heads, src_len, self.head_dim)}, but is {speech_attn_output.size()}"
            )

        vision_attn_output = vision_attn_output.view(batch_size, self.num_heads, tgt_len, self.head_dim)
        vision_attn_output = vision_attn_output.transpose(1, 2)
        vision_attn_output = vision_attn_output.reshape(batch_size, tgt_len, self.embed_dim)

        speech_attn_output = speech_attn_output.view(batch_size, self.num_heads, src_len, self.head_dim)
        speech_attn_output = speech_attn_output.transpose(1, 2)
        speech_attn_output = speech_attn_output.reshape(batch_size, src_len, self.embed_dim)

        vision_attn_output = self.out_vision_proj(vision_attn_output)
        speech_attn_output = self.out_speech_proj(speech_attn_output)

        return (vision_attn_output, vision_attn_weights), (speech_attn_output, speech_attn_weights)

class FusionLayer(nn.Module):
    def __init__(self, fusion_droppath, d_model, layer_norm_eps, encoder_ffn_dim,
                 encoder_attention_heads, fusion_dropout):
        super().__init__()
        drop_path = fusion_droppath

        # pre layer norm
        self.layer_norm_vision = nn.LayerNorm(d_model, layer_norm_eps)
        self.layer_norm_speech = nn.LayerNorm(d_model, layer_norm_eps)
        self.attn = BiMultiHeadAttention(d_model, encoder_ffn_dim,encoder_attention_heads, fusion_dropout)

        # add layer scale for training stability
        self.drop_path = DropPath(drop_path) if drop_path > 0.0 else nn.Identity()
        init_values = 1e-4
        self.vision_param = nn.Parameter(init_values * torch.ones(d_model), requires_grad=True)
        self.speech_param = nn.Parameter(init_values * torch.ones(d_model), requires_grad=True)

    def forward(
        self,
        vision_features: torch.FloatTensor,
        speech_features: torch.FloatTensor,
        attention_mask_vision: torch.BoolTensor | None = None,
        attention_mask_speech: torch.BoolTensor | None = None,
    ) -> tuple[tuple[torch.FloatTensor, torch.FloatTensor], tuple[torch.FloatTensor, torch.FloatTensor]]:
        vision_features = self.layer_norm_vision(vision_features)
        speech_features = self.layer_norm_speech(speech_features)
        (delta_v, vision_attn), (delta_t, speech_attn) = self.attn(
            vision_features,
            speech_features,
            vision_attention_mask=attention_mask_vision,
            speech_attention_mask=attention_mask_speech,
        )
        vision_features = vision_features + self.drop_path(self.vision_param * delta_v)
        speech_features = speech_features + self.drop_path(self.speech_param * delta_t)

        return (vision_features, vision_attn), (speech_features, speech_attn)

class SpeechTransformerEncoderLayer(nn.Module):
    """Transformer encoder layer for acoustic tokens with padding-mask support."""

    def __init__(
        self,
        d_model: int,
        nhead: int,
        dim_feedforward: int = 2048,
        dropout: float = 0.0,
    ) -> None:
        super().__init__()
        self.self_attn = nn.MultiheadAttention(d_model, nhead, dropout=dropout)
        self.linear1 = nn.Linear(d_model, dim_feedforward)
        self.dropout = nn.Dropout(dropout)
        self.linear2 = nn.Linear(dim_feedforward, d_model)
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.dropout1 = nn.Dropout(dropout)
        self.dropout2 = nn.Dropout(dropout)
        self.activation = nn.ReLU()

    def forward(
        self,
        src: Tensor,
        src_mask: Optional[Tensor] = None,
        src_key_padding_mask: Optional[Tensor] = None,
        pos: Optional[Tensor] = None,
    ) -> Tensor:
        if src_mask is not None and src_mask.dim() == 3 and src_mask.shape[0] == src.shape[1]:
            src_mask = src_mask.repeat(self.self_attn.num_heads, 1, 1)

        query = key = src if pos is None else src + pos
        attended = self.self_attn(
            query,
            key,
            value=src,
            attn_mask=src_mask,
            key_padding_mask=src_key_padding_mask,
            need_weights=False,
        )[0]
        src = self.norm1(src + self.dropout1(attended))
        feedforward = self.linear2(self.dropout(self.activation(self.linear1(src))))
        return self.norm2(src + self.dropout2(feedforward))

class VisionSpeechInteraction(nn.Module):
    """Bidirectional visual/acoustic fusion and padding-aware audio self-attention."""

    def __init__(
        self,
        hidden_dim: int,
        nheads: int,
        num_layers: int,
        enhancer_inner_dim: int,
        fusion_speech_dropout: float = 0.0,
        fusion_dropout: float = 0.0,
        fusion_droppath: float = 0.1,
        padding_strategy: str = "key_padding_mask",
    ) -> None:
        super().__init__()

        speech_layer = SpeechTransformerEncoderLayer(
            d_model=hidden_dim,
            nhead=max(1, nheads // 2),          # todo :对吗
            dim_feedforward=enhancer_inner_dim,
            dropout=fusion_speech_dropout,
        )

        fusion_layer = FusionLayer(
            fusion_droppath=fusion_droppath,
            d_model=hidden_dim,
            layer_norm_eps=1e-5,
            encoder_ffn_dim=2 * enhancer_inner_dim, # todo: 对吗
            encoder_attention_heads=nheads,
            fusion_dropout=fusion_dropout,
        )

        self.speech_layer = _get_clones(speech_layer, num_layers)
        self.fusion_layers = _get_clones(fusion_layer, num_layers)
        self.padding_strategy = padding_strategy

    def forward(
        self,
        visual_tokens: torch.Tensor,
        audio_tokens: torch.Tensor,
        audio_key_padding_mask: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        zero_fill = self.padding_strategy == "zero_fill"
        if zero_fill:
            audio_tokens = audio_tokens.masked_fill(audio_key_padding_mask.unsqueeze(-1), 0.0)

        for fusion_layer, audio_layer in zip(self.fusion_layers, self.speech_layer):
            (visual_tokens, _), (audio_tokens, _) = fusion_layer(
                vision_features=visual_tokens,
                speech_features=audio_tokens,
                attention_mask_vision=None,
                attention_mask_speech=audio_key_padding_mask,
            )
            audio_tokens = audio_layer(
                src=audio_tokens.transpose(0, 1),
                src_mask=None,
                src_key_padding_mask=None if zero_fill else audio_key_padding_mask,
                pos=None,
            ).transpose(0, 1)
            if zero_fill:
                audio_tokens = audio_tokens.masked_fill(audio_key_padding_mask.unsqueeze(-1), 0.0)
        return visual_tokens, audio_tokens


class MLP(nn.Module):
    """Very simple multi-layer perceptron (also called FFN)"""

    def __init__(self, input_dim, hidden_dim, output_dim, num_layers):
        super().__init__()
        self.num_layers = num_layers
        h = [hidden_dim] * (num_layers - 1)
        self.layers = nn.ModuleList(
            nn.Linear(n, k) for n, k in zip([input_dim] + h, h + [output_dim])
        )

    def forward(self, x):
        for i, layer in enumerate(self.layers):
            x = F.relu(layer(x)) if i < self.num_layers - 1 else layer(x)
        return x


class DecoderWithHead(nn.Module):
    def __init__(
            self,
            action_dim: int,
            state_dim: int,
            horizon: int,
            num_layers: int,
            mlp_hidden_dim: int,
            dropout: float,
            hidden_dim: int,
            nheads: int,
            dim_feedforward: int,
    ) -> None:
        super().__init__()
        self.hidden_dim = hidden_dim
        # state
        self.state_proj = nn.Linear(state_dim, hidden_dim)

        # decoder
        self.action_queries = nn.Embedding(horizon, hidden_dim)
        decoder_layer = nn.TransformerDecoderLayer(
            d_model=hidden_dim,
            nhead=nheads,
            dim_feedforward=dim_feedforward,
            dropout=dropout,
            batch_first=True,
            norm_first=True,
        )
        self.decoder = nn.TransformerDecoder(decoder_layer, num_layers=num_layers)

        # head
        self.action_head = MLP(hidden_dim, mlp_hidden_dim, action_dim, 3)

    def forward(self, vision_language_tokens: torch.Tensor, state: torch.Tensor) -> torch.Tensor:
        if state.ndim == 2:
            state = state.unsqueeze(1)  # A single rollout observation contributes one state token.
        state_tokens = self.state_proj(state)
        memory = torch.cat([vision_language_tokens, state_tokens], dim=1)
        queries = self.action_queries.weight.unsqueeze(0).expand(memory.shape[0], -1, -1)
        hidden = self.decoder(tgt=queries, memory=memory)
        actions = self.action_head(hidden)
        return actions



class VSA(nn.Module):

    def __init__(self, config: VSAConfig) -> None:
        super().__init__()
        self.config = config
        self.speech_encoder = HubertSpeechEncoder(
            model_name_or_path=self.config.hubert_path,
            vsa_hidden_dim=self.config.hidden_dim,
            local_files_only=self.config.local_files_only,
            normalize_waveform=self.config.normalize_waveform,
            frozen=self.config.freeze_speech_encoder,
        )
        self.vision_encoder = DINOv3VisionEncoder(
            model_name_or_path=self.config.dinov3_path,
            vsa_hidden_dim=self.config.hidden_dim,
            dropout=self.config.vision_dropout,
            local_files_only=self.config.local_files_only,
            frozen=self.config.freeze_vision_encoder,
        )

        self.vision_speech_interaction = VisionSpeechInteraction(
            hidden_dim=self.config.hidden_dim,
            nheads=self.config.nheads,
            num_layers=self.config.vla_feature_enhancer_layers,
            enhancer_inner_dim=self.config.enhancer_inner_dim,
            fusion_speech_dropout=self.config.fusion_speech_dropout,
            fusion_dropout=self.config.fusion_dropout,
            fusion_droppath=self.config.fusion_droppath,
            padding_strategy=self.config.padding_strategy,
        )
        self.action_decoder = DecoderWithHead(
            action_dim=self.config.action_dim,
            state_dim=self.config.state_dim,
            horizon=self.config.horizon,
            num_layers=self.config.act_num_layers,
            mlp_hidden_dim=self.config.act_mlp_hidden_dim,
            dropout=self.config.act_dropout,
            hidden_dim=self.config.hidden_dim,
            nheads=self.config.nheads,
            dim_feedforward=self.config.dim_feedforward,
        )

        self.view_embedding = nn.Parameter(torch.empty(1, config.num_views, config.hidden_dim))
        nn.init.trunc_normal_(self.view_embedding, std=0.02)    # todo：

    def forward(
        self,
        speech: torch.Tensor,
        pixel_values: torch.Tensor,
        state: torch.Tensor,
        audio_attention_mask: torch.Tensor | None = None,   #todo: mask要检查
    ) -> torch.Tensor:
        audio_tokens, audio_key_padding_mask = self.speech_encoder(speech, audio_attention_mask)
        visual_tokens = self.vision_encoder(pixel_values)
        visual_tokens = (visual_tokens + self.view_embedding[:, :, None, :]).flatten(1, 2)
        visual_tokens, audio_tokens = self.vision_speech_interaction(
            visual_tokens=visual_tokens,
            audio_tokens=audio_tokens,
            audio_key_padding_mask=audio_key_padding_mask,
        )
        condition = torch.cat([visual_tokens, audio_tokens], dim=1)
        return self.action_decoder(condition, state)
