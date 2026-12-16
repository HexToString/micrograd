import os
import json
import logging
import numpy as np

import torch
from torch.autograd import Function
from torch.autograd.function import once_differentiable

from plannn3.data.constant import camera_mapper, raw_multiview_cam_size
from plannn3.model.encoder.point_encoder import PointEncoder
from plannn3.utils.build import build_from_cfg
from plannn3.utils.misc import point2corner

logger = logging.getLogger(__name__)

is_pygaussian_available = False
try:
    import pygaussian
    is_pygaussian_available = True
except Exception as e:
    logger.warning(f"import pygaussian failed, {e}, please install it !")


class ProbSample(Function):
    @staticmethod
    def forward(ctx, probs, token_embedding):
        # probs: B, pred_action_num, vocab_size
        # token_embedding: vocab_size, action_dim
        ctx.save_for_backward(token_embedding)
        tokens = torch.argmax(probs, dim=-1) # B, pred_action_num
        actions = token_embedding[tokens] # B, pred_action_num, action_dim
        return actions

    @staticmethod
    @once_differentiable
    def backward(ctx, grad_actions):
        # grad_actions: B, pred_action_num, action_dim
        token_embedding, = ctx.saved_tensors  # vocab_size, action_dim
        grad_probs = grad_actions @ token_embedding.T  # B, pred_action_num, vocab_size
        return grad_probs, None

class Trajectory:
    def __init__(
        self,
        token_file="/perception-hl/jin.chen4/world_model/trajectory_tokenizer/stage2_Gen_cluster2048_rules_realfilter_hierarchical_fix.json",
        use_corner=False,
        encoder_type="opt",
    ) -> None:
        if token_file.endswith(".json"):
            init_embedding = torch.Tensor(json.load(open(token_file))).float().cuda() # N, 3
        elif token_file.endswith(".npy"):
            init_embedding = torch.from_numpy(np.load(token_file)).float().cuda() # N, 3
        token_num, token_dim = init_embedding.shape
        self.token_embedding = torch.nn.Embedding(token_num, token_dim, _freeze=True, dtype=torch.float32).cuda()
        self.token_embedding.load_state_dict({"weight": init_embedding})

        self.encoder_type = encoder_type
        logger.info(f"Trajectory encoder type: {self.encoder_type}")
        self.use_corner = use_corner
        self.token_corner = None
        if self.use_corner:
            logger.info("Use corner distance for trajectory tokenizer")
            self.token_corner = point2corner(init_embedding.unsqueeze(0)).squeeze(0).permute(1, 0, 2) # 4, N, 2

    @staticmethod
    def transfer_points(base_vector, target_vector):
        # base_vector, target_vector: B, 3
        # base_vector, target_vector are in the same coordinate, return new_vector of target_vector based on base_vector coordinate
        delta_vector = target_vector - base_vector
        x = delta_vector[:, 0] * torch.cos(base_vector[:, 2]) + delta_vector[:, 1] * torch.sin(base_vector[:, 2])
        y = -delta_vector[:, 0] * torch.sin(base_vector[:, 2]) + delta_vector[:, 1] * torch.cos(base_vector[:, 2])
        yaw = delta_vector[:, 2]
        new_vector = torch.stack([x, y, yaw], dim=-1)
        return new_vector

    def opt_encode(self, next_wp_trajectory, reverse=False):
        # next_wp_trajectory: B, N, 3(x, y, yaw)
        input_dtype = next_wp_trajectory.dtype
        next_wp_trajectory = next_wp_trajectory.float()
        encode_next_wps = torch.zeros_like(next_wp_trajectory) # B, N, 3
        encode_tokens = torch.zeros_like(next_wp_trajectory[:, :, 0], dtype=torch.int64) # B, N

        gap = torch.zeros_like(next_wp_trajectory[:, 0]) # B, 3(target -> real)
        for i in range(next_wp_trajectory.shape[1]):
            if reverse:
                ind = next_wp_trajectory.shape[1] - i - 1
            else:
                ind = i
            next_wp = next_wp_trajectory[:, ind]
            target_next_wp = self.transfer_points(gap, next_wp) # B, 3
            if self.use_corner:
                dist = torch.cdist(
                    point2corner(target_next_wp.unsqueeze(1)).squeeze(1).permute(1, 0, 2), # 4, B, 2
                    self.token_corner, # 4, N, 2
                ).mean(0) # B, N
            else:
                dist = torch.cdist(target_next_wp[:, :2], self.token_embedding.weight[:, :2]) # B, N
            encode_token = dist.argmin(dim=1) # B
            real_next_wp = self.token_embedding(encode_token) # B, 3
            encode_tokens[:, ind] = encode_token
            encode_next_wps[:, ind] = real_next_wp
            gap = self.transfer_points(target_next_wp, real_next_wp)
        encode_next_wps = encode_next_wps.to(input_dtype)
        return encode_next_wps, encode_tokens

    def simple_encode(self, next_wp_trajectory):
        # next_wp_trajectory: B, N, 3(x, y, yaw)
        batch, point_num = next_wp_trajectory.shape[:2]

        if self.use_corner:
            dist = torch.cdist(
                point2corner(next_wp_trajectory).flatten(0, 1).permute(1, 0, 2), # 4, B*K, 2
                self.token_corner, # 4, N, 2
            ).mean(0) # B*K, N
        else:
            dist = torch.cdist(next_wp_trajectory.float().flatten(0, 1)[:, :2], self.token_embedding.weight[:, :2]) # B*K, N
        encode_tokens = dist.argmin(dim=1) # B*K
        encode_tokens = encode_tokens.reshape(batch, point_num) # B, K

        return next_wp_trajectory, encode_tokens

    def encode(self, next_wp_trajectory, reverse=False):
        if self.encoder_type == "opt":
            return self.opt_encode(next_wp_trajectory, reverse=reverse)
        else:
            return self.simple_encode(next_wp_trajectory)

    def ids_to_wp(self, encode_tokens):
        next_wp_trajectory = self.token_embedding(encode_tokens)
        return next_wp_trajectory

    def differentiable_probs_to_wp(self, probs):
        next_wp_trajectory = ProbSample.apply(probs, self.token_embedding.weight)
        return next_wp_trajectory

    def decode(self, encode_tokens=None, encode_next_wps=None):
        if encode_tokens is not None:
            next_wp_trajectory = self.token_embedding(encode_tokens)
        elif encode_next_wps is not None:
            next_wp_trajectory = encode_next_wps
        
        input_dtype = next_wp_trajectory.dtype
        next_wp_trajectory = next_wp_trajectory.float()

        # next_wp_trajectory: B, N, 3
        yaw = torch.cumsum(next_wp_trajectory[:, :, 2], dim=1) # B, N 
        delta_yaw = torch.arctan2(next_wp_trajectory[:, :, 1], next_wp_trajectory[:, :, 0]) # B, N
        line_yaw = torch.cat([delta_yaw[:, 0:1], delta_yaw[:, 1:] + yaw[:, :-1]], dim=-1) # B, N
        line_length = torch.sqrt((next_wp_trajectory[:, :, :2]**2).sum(-1)) # B, N
        x_delta = line_length * torch.cos(line_yaw) # B, N
        y_delta = line_length * torch.sin(line_yaw) # B, N
        x = torch.cumsum(x_delta, dim=1)
        y = torch.cumsum(y_delta, dim=1)
        trajectory = torch.stack([x, y, yaw], dim=-1) # B, N, 3

        trajectory = trajectory.to(input_dtype)
        next_wp_trajectory = next_wp_trajectory.to(input_dtype)
        return trajectory, next_wp_trajectory

class TrajTokenizer(torch.nn.Module):
    def __init__(
        self,
        token_file="/perception-hl/jin.chen4/world_model/trajectory_tokenizer/stage2_Gen_cluster2048_rules_realfilter_hierarchical_fix.json",
        vocab_size=2085,
        hidden_size=1024,
        traj_size=2048,
        begin_size=1,
        learnable_size=35,
        end_size=1,
        sequence_size=36,
        use_default_prob=1.0,
        encoder_type="opt",
        use_corner=False,
        projection_pe=False,
        use_rec_traj=True,
        multiview_cams=None,
        resize_target_size=None,
        crop_target_size=None,
        point_encoder_cfg={
            "type": "plannn3.model.encoder.point_encoder.PointEncoder",
            "in_channels": 2,
            "hidden_dim": 1024,
            "scale": 0.1,
        },
        mode="train",
    ) -> None:
        """
        embeds: waypoint embedding
        labels: next waypoint token ids
        masks: traj_masks
        """
        super().__init__()
        self.mode = mode
        self.encoder_type = encoder_type
        self.sequence_size = sequence_size
        self.use_default_prob = use_default_prob
        self.has_begin_token = True
        self.begin_index = traj_size

        if traj_size + begin_size + learnable_size + end_size != vocab_size:
            raise ValueError(f"{traj_size + begin_size + learnable_size + end_size} != {vocab_size} !")

        self.Traj = Trajectory(token_file=token_file, use_corner=use_corner, encoder_type=encoder_type)

        if hidden_size is not None:
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)

        self.traj_size = traj_size
        self.begin_size = begin_size
        self.learnable_size = learnable_size
        self.set_default = None # control default outside

        self.projection_pe = projection_pe
        self.use_rec_traj = use_rec_traj
        self.cam_types = None
        self.resize_scale = None
        self.crop_size = None
        self.xcam_interface = None
        self.point_encoder = None
        if self.projection_pe:
            self.cam_types = [camera_mapper[cam] for cam in multiview_cams]
            self.resize_scale = torch.tensor([
                [
                    resize_target_size[cam][1] / raw_multiview_cam_size[camera_mapper[cam]][1],
                    resize_target_size[cam][0] / raw_multiview_cam_size[camera_mapper[cam]][0],
                ]
                for cam in multiview_cams
            ]).float().cuda() # cam, 2(w, h)
            self.crop_size = torch.tensor(
                [
                    [crop_target_size[cam][1], crop_target_size[cam][0], crop_target_size[cam][3], crop_target_size[cam][2]]
                    for cam in multiview_cams
                ]
            ).float().cuda() # cam, 4(w, h, w-offset, h-offset)

            if "hidden_dim" not in point_encoder_cfg:
                point_encoder_cfg["hidden_dim"] = hidden_size
            self.point_encoder = build_from_cfg(point_encoder_cfg)

    def is_init_projection(self):
        return self.xcam_interface is not None

    def init_projection(self, calibration_file):
        if not is_pygaussian_available:
            raise RuntimeError(f"pygaussian is not available !")

        batch_size = len(calibration_file)
        calibration_file = "@".join(calibration_file[0].split(" "))
        xcam_interface = pygaussian.XcamInterface()
        xcam_interface.init(calibration_file)
        self.xcam_interface = [xcam_interface for _ in range(batch_size)]

    def destroy_projection(self):
        if self.xcam_interface is not None:
            for p in self.xcam_interface:
                p.destroy()
            self.xcam_interface = None

    def projection_point_to_image(self, calibration_file, projection_interface, points, cam_extrinsics):
        """
        points: B, N, 2
        cam_extrinsics: B, cam, 4, 4
        return
        multiview_points: B, cam, N, 2
        multiview_points_mask: B, cam, N
        """
        if projection_interface is None:
            if not self.is_init_projection():
                self.init_projection(calibration_file)
            projection_interface = self.xcam_interface

        device = points.device
        type = points.dtype
        batch_size, point_num = points.shape[:2]
        homo_points = torch.cat(
            [
                points,
                torch.zeros_like(points[..., :1]),
                torch.ones_like(points[..., :1])
            ], axis=-1
        ) # B, N, 2 -> B, N, 4(z=0)
        camera_points = homo_points[:, None] @ cam_extrinsics.permute(0, 1, 3, 2) # B, cam, N, 4
        depth_mask = camera_points[:, :, :, 2] > 0

        camera_points = camera_points.float().cpu().numpy() # B, cam, N, 4

        multiview_points = torch.tensor([
            [
                [projection_interface[batch_id].cam2pixel(camera_name, p[:3]) for p in camera_points[batch_id, camera_index]]
                for camera_index, camera_name in enumerate(self.cam_types)
            ]
            for batch_id in range(camera_points.shape[0])
        ], dtype=type, device=device) # # B, cam, N, 2
        

        # scale and crop to align image
        multiview_points = multiview_points * self.resize_scale[None, :, None, :] - self.crop_size[None, :, None, 2:4] # B, cam, N, 2

        wh_mask = (
            (multiview_points[..., 0] >= 0) &
            (multiview_points[..., 0] < self.crop_size[None, :, None, 0]) &
            (multiview_points[..., 1] >= 0) &
            (multiview_points[..., 1] < self.crop_size[None, :, None, 1])
        )
        multiview_points_mask = (depth_mask & wh_mask).float() # B, cam, N
        return multiview_points, multiview_points_mask

    def forward(self, input_dict):
        batch_size = input_dict["batch_size"]
        traj_masks = input_dict["egos_pred_mask"]
        traj_next_waypoint = input_dict.get("traj_next_waypoint", None)
        egos_gt_traj = input_dict.get("egos_gt_traj", None) # B, N, 2

        default_ids = torch.arange(
            self.traj_size,
            self.traj_size + self.begin_size + self.learnable_size,
            device=self.embed_tokens.weight.device
        ).repeat(batch_size, 1)

        extra_output = None
        if traj_next_waypoint is not None:
            _, next_wp_ids = self.encode(traj_next_waypoint)
            labels = torch.cat([torch.ones_like(next_wp_ids[:, :1]) * self.traj_size, next_wp_ids], dim=1)
            rec_egos_gt_traj = self.decode(encode_tokens=next_wp_ids)[0][..., :2]
            extra_output = {"rec_egos_gt_traj": rec_egos_gt_traj}


            traj_ids = torch.clone(labels)
            if self.training:
                default_random_mask = (
                    torch.rand(batch_size, device=traj_next_waypoint.device)
                    < self.use_default_prob
                )
                if self.set_default is not None:
                    default_random_mask[0] = self.set_default
                    self.set_default = None
                num = traj_ids.shape[1]
                traj_ids[default_random_mask] = default_ids[:, :num][default_random_mask]

            embeds = self.embed_tokens(traj_ids) # B, N+1, C        

            if self.projection_pe:
                gt_traj = rec_egos_gt_traj if self.use_rec_traj else egos_gt_traj
                # projection
                if "cali_path" not in input_dict:
                    raise RuntimeError(f"cali_path not in input_dict !")
                img_points, img_points_mask = self.projection_point_to_image(input_dict["cali_path"], input_dict["projection_interface"], gt_traj, input_dict['cam_extrinsics'])
                normalized_img_points = img_points / self.crop_size[None, :, None, :2]
                normalized_img_points = torch.cat([normalized_img_points[:, 0, :, 1:2], normalized_img_points[:, 0, :, 0:1]], dim=-1) # B, N, 2 (x, y)->(y, x)
                traj_pe = self.point_encoder(normalized_img_points) # B, N, C
                extra_output["image_points"] = img_points
                extra_output["image_points_mask"] = img_points_mask
                pe = torch.cat(
                    [
                        torch.zeros_like(embeds[:, :1]), # B, 1, C
                        traj_pe, # B, N, C
                    ], dim=1
                ) # B, N+1, C
            else:
                pe = torch.zeros_like(embeds) # B, N+1, C
        else:
            labels = None
            traj_ids = default_ids
            embeds = self.embed_tokens(traj_ids) # B, N+1, C
            pe = torch.zeros_like(embeds) # B, N+1, C

        extra_output["pe"] = pe

        masks = traj_masks
        if embeds.shape[1] > self.sequence_size:
            raise RuntimeError(f"embeds sequence size is bigger than {self.sequence_size} !")
        return embeds, labels, masks, extra_output
    
    def ids_to_embed(self, encode_tokens, is_begin_index=False, input_dict=None):
        # encode_tokens: B, K
        extra_output = {}
        embed = self.embed_tokens(encode_tokens[:, -1:]) # B, 1, C
        if self.projection_pe:
            if is_begin_index:
                extra_output["pe"] = torch.zeros_like(embed)
            else:
                trajectory = self.decode(encode_tokens=encode_tokens)[0][..., :2] # B, N, 2
                last_trajectory = trajectory[:, -1:] # B, 1, C
                img_points, img_points_mask = self.projection_point_to_image(input_dict["cali_path"], input_dict["projection_interface"], last_trajectory, input_dict['cam_extrinsics'])
                normalized_img_points = img_points / self.crop_size[None, :, None, :2]
                last_trajectory = torch.cat([normalized_img_points[:, 0, :, 1:2], normalized_img_points[:, 0, :, 0:1]], dim=-1) # B, N, 2 (x, y)->(y, x)
                pe = self.point_encoder(last_trajectory) # B, 1, C
                extra_output["pe"] = pe
        return embed, extra_output

    def ids_to_wp(self, encode_tokens):
        next_wp_trajectory = self.Traj.ids_to_wp(encode_tokens)
        return next_wp_trajectory

    def differentiable_probs_to_wp(self, probs):
        next_wp_trajectory = self.Traj.differentiable_probs_to_wp(probs)
        return next_wp_trajectory

    def encode(self, next_wp_trajectory):
        return self.Traj.encode(next_wp_trajectory)

    def decode(self, encode_tokens=None, encode_next_wps=None):
        trajectory, next_wp_trajectory = self.Traj.decode(encode_tokens=encode_tokens, encode_next_wps=encode_next_wps)
        return trajectory, next_wp_trajectory

class TrajTokenizerV2(torch.nn.Module):
    def __init__(
        self,
        token_file="/perception-hl/jin.chen4/world_model/trajectory_tokenizer/stage2_Gen_cluster2048_rules_realfilter_hierarchical_fix.json",
        vocab_size=37,
        hidden_size=None,
        traj_size=2048,
        begin_size=1,
        learnable_size=35,
        end_size=1,
        sequence_size=36,
        use_default_prob=1.0,
        encoder_type="opt",
        use_corner=False,
        mode="train",
    ) -> None:
        """
        embeds: waypoint embedding
        labels: next waypoint token ids
        masks: traj_masks
        """
        super().__init__()
        self.mode = mode
        self.encoder_type = encoder_type
        self.sequence_size = sequence_size
        self.use_default_prob = use_default_prob
        self.has_begin_token = True
        self.begin_index = 0

        if begin_size + learnable_size + end_size != vocab_size:
            raise ValueError(f"{begin_size + learnable_size + end_size} != {vocab_size} !")

        self.Traj = Trajectory(token_file=token_file, use_corner=use_corner, encoder_type=encoder_type)

        if hidden_size is not None:
            self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)

        self.point_encoder = PointEncoder(2, hidden_size)


        self.traj_size = traj_size
        self.begin_size = begin_size
        self.learnable_size = learnable_size
        self.set_default = None # control default outside

    def forward(self, input_dict):
        batch_size = input_dict["batch_size"]
        traj_masks = input_dict["egos_pred_mask"]
        traj_next_waypoint = input_dict.get("traj_next_waypoint", None)
        egos_gt_traj = input_dict.get("egos_gt_traj", None) # B, N, 2

        default_ids = torch.arange(
            0,
            self.begin_size + self.learnable_size,
            device=self.embed_tokens.weight.device
        ).repeat(batch_size, 1)

        extra_output = None
        if traj_next_waypoint is not None:
            _, next_wp_ids = self.encode(traj_next_waypoint)
            rec_egos_gt_traj = self.decode(encode_tokens=next_wp_ids)[0][..., :2]
            labels = torch.cat([torch.zeros_like(next_wp_ids[:, :1]), next_wp_ids], dim=1)
            extra_output = {"rec_egos_gt_traj": rec_egos_gt_traj}
        else:
            labels = None

        if self.training and traj_next_waypoint is not None:
            if traj_next_waypoint is None or labels is None:
                raise RuntimeError(f"label is None !")

            default_random_mask = (
                torch.rand(batch_size, device=traj_next_waypoint.device)
                < self.use_default_prob
            )
            if self.set_default is not None:
                default_random_mask[0] = self.set_default
                self.set_default = None

            traj_ids = torch.clone(labels)

            embeds = torch.cat(
                [
                    self.embed_tokens(traj_ids[:, :1]), # B, 1, C
                    self.point_encoder(egos_gt_traj, points_mask=traj_masks), # B, N, C
                ], dim=1
            ) # B, N, C
            default_embed = self.embed_tokens(default_ids) # B, N, C
            embeds[default_random_mask] = default_embed[default_random_mask]
        else:
            traj_ids = default_ids
            embeds = self.embed_tokens(traj_ids) # B, N, C

        masks = traj_masks
        if embeds.shape[1] != self.sequence_size:
            raise RuntimeError(f"embeds sequence size is not equal to {self.sequence_size}")
        return embeds, labels, masks, extra_output
    
    def ids_to_embed(self, encode_tokens, is_begin_index=False):
        # encode_tokens: B, K
        if is_begin_index:
            embed = self.embed_tokens(encode_tokens[:, -1:]) # B, 1, C
        else:
            trajectory = self.decode(encode_tokens=encode_tokens)[0][..., :2] # B, N, 2
            embed = self.point_encoder(trajectory[:, -1:]) # B, 1, C
        return embed

    def ids_to_wp(self, encode_tokens):
        next_wp_trajectory = self.Traj.ids_to_wp(encode_tokens)
        return next_wp_trajectory

    def differentiable_probs_to_wp(self, probs):
        next_wp_trajectory = self.Traj.differentiable_probs_to_wp(probs)
        return next_wp_trajectory

    def encode(self, next_wp_trajectory):
        return self.Traj.encode(next_wp_trajectory)

    def decode(self, encode_tokens=None, encode_next_wps=None):
        trajectory, next_wp_trajectory = self.Traj.decode(encode_tokens=encode_tokens, encode_next_wps=encode_next_wps)
        return trajectory, next_wp_trajectory


class HisTrajTokenizer(torch.nn.Module):
    def __init__(
        self,
        token_file="/perception-hl/jin.chen4/world_model/trajectory_tokenizer/stage2_Gen_cluster2048_rules_realfilter_hierarchical_fix.json",
        vocab_size=2048,
        hidden_size=1024,
        sequence_size=1,
        encoder_type="opt",
        use_corner=True,
        mask_prob=0.,
        mode="train",
    ) -> None:
        """
        embeds: waypoint embedding
        labels: next waypoint token ids
        masks: traj_masks
        """
        super().__init__()
        self.mode = mode
        self.sequence_size = sequence_size
        self.Traj = Trajectory(token_file=token_file, use_corner=use_corner, encoder_type=encoder_type)
        self.embed_tokens = torch.nn.Embedding(vocab_size, hidden_size)
        self.mask_prob = mask_prob

    def forward(self, input_dict):
        batch_size = input_dict["batch_size"]
        traj_masks = input_dict["egos_his_mask"] # B, N
        his_traj_next_waypoint = input_dict.get("his_traj_next_waypoint", None) # B, N, 3
        # his_egos_gt_traj = input_dict.get("his_egos_gt_traj", None) # B, N, 2

        labels = input_dict.get("speed_gap", None)
        masks = torch.ones_like(labels) if labels is not None else None
        
        if traj_masks is None:
            traj_masks = torch.ones_like(his_traj_next_waypoint[:, :, 0])

        if self.training and self.mask_prob > 0. and torch.rand(1).item() < self.mask_prob:
            traj_masks = torch.zeros_like(his_traj_next_waypoint[:, :, 0])
            masks = torch.zeros_like(labels) if labels is not None else None

        if self.mask_prob == 1:
            traj_masks = torch.zeros_like(his_traj_next_waypoint[:, :, 0])
            masks = torch.zeros_like(labels) if labels is not None else None

        if his_traj_next_waypoint is None:
            raise RuntimeError("his_traj_next_waypoint is None !")
        if his_traj_next_waypoint.shape[1] < self.sequence_size:
            raise RuntimeError(f"his_traj_next_waypoint shape error: {his_traj_next_waypoint.shape[1]} < {self.sequence_size} !")

        _, next_wp_ids = self.encode(his_traj_next_waypoint[:, -self.sequence_size:])
        
    
        embeds = self.embed_tokens(next_wp_ids) # B, N, C

        embeds = embeds * traj_masks[:, -self.sequence_size:, None]

        extra_output = {}
        extra_output["pe"] = torch.zeros_like(embeds)

        if embeds.shape[1] != self.sequence_size:
            raise RuntimeError(f"embeds sequence size is not equal to {self.sequence_size}")
        return embeds, labels, masks, extra_output
    
    def encode(self, next_wp_trajectory, reverse=True):
        return self.Traj.encode(next_wp_trajectory, reverse=reverse)
