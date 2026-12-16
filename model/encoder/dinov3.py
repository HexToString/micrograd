from typing import Optional
import math

import torch
import torch.nn.functional as F
import torch.utils.checkpoint
from torch import Tensor, nn


class LayerScale(nn.Module):
    def __init__(self, dim: int, init_values: float = 1e-5) -> None:
        super().__init__()
        self.gamma = nn.Parameter(torch.full((dim,), init_values))

    def forward(self, x: Tensor) -> Tensor:
        return x * self.gamma


class PatchEmbed(nn.Module):
    def __init__(self, patch_size: int = 16, in_chans: int = 3, embed_dim: int = 384) -> None:
        super().__init__()
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.proj = nn.Conv2d(in_chans, embed_dim, kernel_size=patch_size, stride=patch_size)

    def forward(self, x: Tensor) -> Tensor:
        x = self.proj(x)
        h, w = x.shape[-2:]
        x = x.flatten(2).transpose(1, 2)
        return x.reshape(-1, h, w, self.embed_dim)


class RopePositionEmbedding(nn.Module):
    def __init__(self, embed_dim: int = 384, num_heads: int = 6, base: float = 100.0) -> None:
        super().__init__()
        head_dim = embed_dim // num_heads
        self.register_buffer("periods", torch.empty(head_dim // 4, dtype=torch.float32), persistent=True)
        exponent = 2 * torch.arange(head_dim // 4, dtype=torch.float32) / (head_dim // 2)
        self.periods.copy_(base**exponent)

    def forward(self, h: int, w: int) -> tuple[Tensor, Tensor]:
        device = self.periods.device
        dtype = self.periods.dtype
        coords_h = torch.arange(0.5, h, device=device, dtype=dtype) / h
        coords_w = torch.arange(0.5, w, device=device, dtype=dtype) / w
        coords = torch.stack(torch.meshgrid(coords_h, coords_w, indexing="ij"), dim=-1).flatten(0, 1)
        coords = 2.0 * coords - 1.0

        angles = 2 * math.pi * coords[:, :, None] / self.periods[None, None, :]
        angles = angles.flatten(1, 2).tile(2)
        sin = torch.sin(angles)
        cos = torch.cos(angles)
        return sin, cos


def rope_rotate_half(x: Tensor) -> Tensor:
    x1, x2 = x.chunk(2, dim=-1)
    return torch.cat([-x2, x1], dim=-1)


def rope_apply(x: Tensor, sin: Tensor, cos: Tensor) -> Tensor:
    return (x * cos) + (rope_rotate_half(x) * sin)


class LinearKMaskedBias(nn.Linear):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.register_buffer("bias_mask", torch.ones(self.out_features), persistent=True)
        o = self.out_features
        self.bias_mask[o // 3 : 2 * o // 3] = 0

    def forward(self, input: Tensor) -> Tensor:
        bias = self.bias * self.bias_mask.to(self.bias.dtype) if self.bias is not None else None
        return F.linear(input, self.weight, bias)


class SelfAttention(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6) -> None:
        super().__init__()
        self.num_heads = num_heads
        self.qkv = LinearKMaskedBias(dim, dim * 3, bias=True)
        self.proj = nn.Linear(dim, dim, bias=True)

    def apply_rope(self, q: Tensor, k: Tensor, rope: tuple[Tensor, Tensor]) -> tuple[Tensor, Tensor]:
        sin, cos = rope
        prefix = q.shape[-2] - sin.shape[-2]
        q_prefix, q_patch = q[:, :, :prefix], q[:, :, prefix:]
        k_prefix, k_patch = k[:, :, :prefix], k[:, :, prefix:]
        q_patch = rope_apply(q_patch.to(sin.dtype), sin, cos).to(q.dtype)
        k_patch = rope_apply(k_patch.to(sin.dtype), sin, cos).to(k.dtype)
        return torch.cat((q_prefix, q_patch), dim=-2), torch.cat((k_prefix, k_patch), dim=-2)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        batch_size, num_tokens, channels = x.shape
        qkv = self.qkv(x).reshape(batch_size, num_tokens, 3, self.num_heads, channels // self.num_heads)
        q, k, v = torch.unbind(qkv, dim=2)
        q, k, v = [tensor.transpose(1, 2) for tensor in (q, k, v)]
        if rope is not None:
            q, k = self.apply_rope(q, k, rope)
        x = F.scaled_dot_product_attention(q, k, v)
        x = x.transpose(1, 2).reshape(batch_size, num_tokens, channels)
        return self.proj(x)


class Mlp(nn.Module):
    def __init__(self, dim: int = 384, hidden_dim: int = 1536) -> None:
        super().__init__()
        self.fc1 = nn.Linear(dim, hidden_dim, bias=True)
        self.act = nn.GELU()
        self.fc2 = nn.Linear(hidden_dim, dim, bias=True)

    def forward(self, x: Tensor) -> Tensor:
        return self.fc2(self.act(self.fc1(x)))


class SelfAttentionBlock(nn.Module):
    def __init__(self, dim: int = 384, num_heads: int = 6, mlp_ratio: int = 4) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(dim, eps=1e-5)
        self.attn = SelfAttention(dim=dim, num_heads=num_heads)
        self.ls1 = LayerScale(dim, init_values=1e-5)
        self.norm2 = nn.LayerNorm(dim, eps=1e-5)
        self.mlp = Mlp(dim=dim, hidden_dim=dim * mlp_ratio)
        self.ls2 = LayerScale(dim, init_values=1e-5)

    def forward(self, x: Tensor, rope: tuple[Tensor, Tensor] | None = None) -> Tensor:
        x = x + self.ls1(self.attn(self.norm1(x), rope=rope))
        x = x + self.ls2(self.mlp(self.norm2(x)))
        return x


class DinoVisionTransformerVits16(nn.Module):
    def __init__(
        self, 
        in_chans: int = 3,
        embed_dim: int = 384,
        patch_size: int = 16,
        n_storage_tokens: int = 4,
        num_heads: int = 6,
        n_layer: int = 12,
        mlp_ratio: int = 4,
        gradient_checkpointing: bool = False,
        init_cfg: Optional[dict] = None,
    ) -> None:
        super().__init__(init_cfg)
        self.embed_dim = embed_dim
        self.patch_size = patch_size
        self.num_heads = num_heads
        self.n_storage_tokens = n_storage_tokens
        self.mlp_ratio = mlp_ratio
        self.n_layer = n_layer
        self.gradient_checkpointing = gradient_checkpointing
        self.out_feat = "x_norm_patchtokens"
        
        self.patch_embed = PatchEmbed(patch_size=patch_size, in_chans=in_chans, embed_dim=self.embed_dim)
        self.cls_token = nn.Parameter(torch.zeros(1, 1, self.embed_dim))
        self.storage_tokens = nn.Parameter(torch.zeros(1, self.n_storage_tokens, self.embed_dim))
        # Keep the checkpoint key, but exclude this unused token from DDP grads.
        self.register_buffer("mask_token", torch.zeros(1, self.embed_dim), persistent=True)
        self.rope_embed = RopePositionEmbedding(embed_dim=self.embed_dim, num_heads=self.num_heads, base=100.0)
        self.blocks = nn.ModuleList([
            SelfAttentionBlock(dim=self.embed_dim, num_heads=self.num_heads, mlp_ratio=self.mlp_ratio) 
            for _ in range(self.n_layer)])
        self.norm = nn.LayerNorm(self.embed_dim, eps=1e-5)

    def prepare_tokens(self, x: Tensor) -> tuple[Tensor, tuple[int, int]]:
        x = self.patch_embed(x)
        batch_size, h, w, _ = x.shape
        x = x.flatten(1, 2)
        x = torch.cat(
            [
                self.cls_token.expand(batch_size, -1, -1),
                self.storage_tokens.expand(batch_size, -1, -1),
                x,
            ],
            dim=1,
        )
        return x, (h, w)

    def _run_block(self, block: SelfAttentionBlock, x: Tensor, rope: tuple[Tensor, Tensor]) -> Tensor:
        if self.gradient_checkpointing and self.training:
            return torch.utils.checkpoint.checkpoint(
                lambda hidden_states, current_block=block: current_block(hidden_states, rope=rope),
                x,
                use_reentrant=False,
            )
        return block(x, rope=rope)

    def forward_features(self, x: Tensor) -> dict[str, Tensor]:
        x, (h, w) = self.prepare_tokens(x)
        rope = self.rope_embed(h, w)
        for block in self.blocks:
            x = self._run_block(block, x, rope)
        x_norm = self.norm(x)
        cls_and_regs = x_norm[:, : self.n_storage_tokens + 1]
        patches = x_norm[:, self.n_storage_tokens + 1 :]
        # resize to [B, h, w, C]
        patches = patches.view(x.shape[0], h, w, self.embed_dim)
        return {
            "x_norm_clstoken": cls_and_regs[:, 0],
            "x_storage_tokens": cls_and_regs[:, 1:],
            "x_norm_patchtokens": patches,
            "x_prenorm": x,
        }

    def get_intermediate_layers(self, x: Tensor, n=1, reshape: bool = False, norm: bool = True):
        x, (h, w) = self.prepare_tokens(x)
        rope = self.rope_embed(h, w)
        outputs = []
        blocks_to_take = range(len(self.blocks) - n, len(self.blocks)) if isinstance(n, int) else n
        for idx, block in enumerate(self.blocks):
            x = block(x, rope=rope)
            if idx in blocks_to_take:
                outputs.append(self.norm(x) if norm else x)
        patch_outputs = [out[:, self.n_storage_tokens + 1 :] for out in outputs]
        if reshape:
            batch_size = x.shape[0]
            patch_outputs = [
                out.reshape(batch_size, h, w, self.embed_dim).permute(0, 3, 1, 2).contiguous() for out in patch_outputs
            ]
        return tuple(patch_outputs)

    def forward(self, x: Tensor) -> Tensor:
        return self.forward_features(x)[self.out_feat]