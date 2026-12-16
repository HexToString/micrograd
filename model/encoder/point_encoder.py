import torch
import torch.nn as nn
from torch.nn import functional as F

from plannn3.model.common import gen_sineembed_for_position

class LayerNorm(nn.Module):
    """LayerNorm but with an optional bias. PyTorch doesn't support simply bias=False"""

    def __init__(self, ndim, bias):
        super().__init__()
        self.weight = nn.Parameter(torch.ones(ndim))
        self.bias = nn.Parameter(torch.zeros(ndim)) if bias else None

    def forward(self, input):
        return F.layer_norm(input, self.weight.shape, self.weight, self.bias, 1e-5)


def build_mlps(c_in, mlp_channels=None, ret_before_act=False, without_norm=False):
    layers = []
    num_layers = len(mlp_channels)

    for k in range(num_layers):
        if k + 1 == num_layers and ret_before_act:
            layers.append(nn.Linear(c_in, mlp_channels[k], bias=True))
        else:
            if without_norm:
                layers.extend([nn.Linear(c_in, mlp_channels[k], bias=True), nn.GELU()])
            else:
                layers.extend(
                    [nn.Linear(c_in, mlp_channels[k], bias=False), LayerNorm(mlp_channels[k], bias=False), nn.GELU()]
                )
            c_in = mlp_channels[k]

    return nn.Sequential(*layers)


class PointEncoder(nn.Module):
    def __init__(self, in_channels, hidden_dim, scale=0.1):
        super().__init__()
        self.hidden_dim = hidden_dim
        self.scale = scale
        self.mlps = build_mlps(
            c_in=in_channels, mlp_channels=[hidden_dim//2, hidden_dim, hidden_dim], ret_before_act=True, without_norm=True
        )
        self.fuse_mlps = build_mlps(
            c_in=hidden_dim*2, mlp_channels=[hidden_dim, hidden_dim], ret_before_act=True, without_norm=True
        )

    def forward(self, points, points_mask=None):
        """
        Args:
            points (batch_size, num_points, 2):
            points_mask (batch_size, num_points):

        Returns:
            feature (batch_size, num_points, hidden_dim)
        """
        batch_size, num_points, C = points.shape
        scaled_points = points.float() * self.scale

        point_feature_mlp = self.mlps(scaled_points) # (B, N, D)
        point_feature_pe = gen_sineembed_for_position(scaled_points, self.hidden_dim).to(scaled_points) # (B, N, D)
        if points_mask is not None:
            points_mask = points_mask.float()
            point_feature_mlp = point_feature_mlp * points_mask[..., None]
            point_feature_pe = point_feature_pe * points_mask[..., None]

        point_embed = self.fuse_mlps(torch.cat([point_feature_mlp, point_feature_pe], dim=-1))
        return point_embed


class PointEncoderV2(nn.Module):
    def __init__(self, in_channels, hidden_dim, scale=(1.0, 1.0), num_head=1):
        super().__init__()
        """
        scale: normalize to (0, 1) range.
        """
        self.hidden_dim = hidden_dim
        self.num_head = num_head
        self.scale = scale if isinstance(scale, tuple) else (scale, scale)

    def forward(self, points, points_mask=None):
        """
        Args:
            points (batch_size, num_points, 2):
            points_mask (batch_size, num_points):

        Returns:
            feature (batch_size, num_points, hidden_dim)
        """
        batch_size, num_points, C = points.shape
        scaled_points = points.float().clone()

        scaled_points[..., 0] *= self.scale[0]
        scaled_points[..., 1] *= self.scale[1]

        point_feature_pe = gen_sineembed_for_position(scaled_points, self.hidden_dim).to(scaled_points) # (B, N, D)
        if points_mask is not None:
            points_mask = points_mask.float()
            point_feature_pe = point_feature_pe * points_mask[..., None]

        if self.num_head > 1:
            point_feature_pe = point_feature_pe.unsqueeze(2).expand(-1, -1, self.num_head, -1).flatten(2, 3) # B, T, hd -> B, T, C 
        return point_feature_pe