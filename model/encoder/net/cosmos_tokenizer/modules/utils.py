# SPDX-FileCopyrightText: Copyright (c) 2024 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
# http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.
"""Shared utilities for the networks module."""

from typing import Any, Tuple

import torch
from einops import pack, rearrange, unpack


def time2batch(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    batch_size = x.shape[0]
    return rearrange(x, "b c t h w -> (b t) c h w"), batch_size


def batch2time(x: torch.Tensor, batch_size: int) -> torch.Tensor:
    return rearrange(x, "(b t) c h w -> b c t h w", b=batch_size)


def space2batch(x: torch.Tensor) -> Tuple[torch.Tensor, int]:
    batch_size, height = x.shape[0], x.shape[-2]
    return rearrange(x, "b c t h w -> (b h w) c t"), batch_size, height


def batch2space(x: torch.Tensor, batch_size: int, height: int) -> torch.Tensor:
    return rearrange(x, "(b h w) c t -> b c t h w", b=batch_size, h=height)


def cast_tuple(t: Any, length: int = 1) -> Any:
    return t if isinstance(t, tuple) else ((t,) * length)


def replication_pad(x):
    return torch.cat([x[:, :, :1, ...], x], dim=2)
    # for trace
    # return torch.cat([x[:, :, :1, :, :], x], dim=2)


def divisible_by(num: int, den: int) -> bool:
    return (num % den) == 0


def is_odd(n: int) -> bool:
    return not divisible_by(n, 2)


def nonlinearity(x):
    return x * torch.sigmoid(x)


class GroupNorm(torch.nn.GroupNorm):
    def __init__(self, num_groups, num_channels, eps=1e-6, use_hpc=False):
        super().__init__(num_groups=num_groups, num_channels=num_channels, eps=eps, affine=True)
        self.num_groups = num_groups
        self.num_channels = num_channels
        self.eps = eps

        # trace时使用hpc版本
        from hpc_nn_ops.torch_manager import PluginManager
        GroupNormOpCls = PluginManager().GroupNormOp
        self.hpc_op = GroupNormOpCls(self.num_groups, self.num_channels, self.eps)
        self.use_hpc = use_hpc

    def forward(self, x):
        # print('hpc')
        # import os
        # import pickle
        # output = self.hpc_op(x, self.weight, self.bias)
        # root = '/home/zeqi.li1/git/Cosmos-Tokenizer-main/checkpoint/hpc/groupnorm_io_real'
        # name = f"{len(os.listdir(root))}.pckl"
        # path = os.path.join(root, name)
        # io = {
        #     'input': x,
        #     'output': output,
        #     'weight': self.weight,
        #     'bias': self.bias,
        # }
        # with open(path, 'wb') as handle:
        #     pickle.dump(io, handle, protocol=pickle.HIGHEST_PROTOCOL)

        # print('no hpc')
        # output_gt = super().forward(x)
        # root = '/home/zeqi.li1/git/Cosmos-Tokenizer-main/checkpoint/hpc/groupnorm_io_real_gt'
        # name = f"{len(os.listdir(root))}.pckl"
        # path = os.path.join(root, name)
        # io = {
        #     'input': x,
        #     'output': output_gt,
        #     'weight': self.weight,
        #     'bias': self.bias,
        # }
        # with open(path, 'wb') as handle:
        #     pickle.dump(io, handle, protocol=pickle.HIGHEST_PROTOCOL)
        # return output
    
        if not self.use_hpc:
            # print('no hpc')
            return  super().forward(x)
        else:
            # print('hpc')
            # import os
            # import pickle
            # output = self.hpc_op(x, self.weight, self.bias)
            # root = '/home/zeqi.li1/git/Cosmos-Tokenizer-main/checkpoint/hpc/groupnorm_io'
            # name = f"{len(os.listdir(root))}.pckl"
            # path = os.path.join(root, name)
            # io = {
            #     'input': x,
            #     'output': output,
            #     'weight': self.weight,
            #     'bias': self.bias,
            # }
            # with open(path, 'wb') as handle:
            #     pickle.dump(io, handle, protocol=pickle.HIGHEST_PROTOCOL)
            # return output
            return self.hpc_op(x, self.weight, self.bias)


def Normalize(in_channels, num_groups=32, use_hpc=False):
    if use_hpc:
        return GroupNorm(
                num_groups=num_groups, num_channels=in_channels, eps=1e-6, use_hpc=use_hpc,
            )
    else:
        return torch.nn.GroupNorm(
                num_groups=num_groups, num_channels=in_channels, eps=1e-6, affine=True
            )


class CausalNormalize(torch.nn.Module):
    def __init__(self, in_channels, num_groups=1):
        super().__init__()
        self.norm = torch.nn.GroupNorm(
            num_groups=num_groups,
            num_channels=in_channels,
            eps=1e-6,
            affine=True,
        )
        self.num_groups = num_groups

    def forward(self, x):
        # if num_groups !=1, we apply a spatio-temporal groupnorm for backward compatibility purpose.
        # All new models should use num_groups=1, otherwise causality is not guaranteed.
        if self.num_groups == 1:
            x, batch_size = time2batch(x)
            return batch2time(self.norm(x), batch_size)
        return self.norm(x)


def exists(v):
    return v is not None


def default(*args):
    for arg in args:
        if exists(arg):
            return arg
    return None


def pack_one(t, pattern):
    return pack([t], pattern)


def unpack_one(t, ps, pattern):
    return unpack(t, ps, pattern)[0]


def round_ste(z: torch.Tensor) -> torch.Tensor:
    """Round with straight through gradients."""
    # zhat = z.round()
    # for trace
    zhat = torch.floor(z + 0.5)
    return z + (zhat - z).detach()


def log(t, eps=1e-5):
    return t.clamp(min=eps).log()


def entropy(prob):
    return (-prob * log(prob)).sum(dim=-1)
