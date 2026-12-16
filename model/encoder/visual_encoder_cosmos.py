import torch
import torch.nn as nn
from torch.nn import functional as F

from plannn3.utils.build import build_from_cfg


class VisualTokenizer(nn.Module):
    def __init__(self,
                 cosmos_config=None,
                 patch_size=(8, 8),
                 ignore_index=-1,
                 learnable=False,
                 hidden_size=1024,
                 multiview_cams=None,
                 temporal_multiview_configs=None,
                 video_shape=None,
                 sequence_size=None,):
        super(VisualTokenizer, self).__init__()

        self.multiview_cams = multiview_cams
        self.temporal_multiview_configs = temporal_multiview_configs
        self.video_shape = video_shape
        self.ignore_index = ignore_index
        self.hidden_size = hidden_size
        self.sequence_size = sequence_size
        self.main_view = 'video:/camera/front/main'

        self.cosmos = build_from_cfg(cosmos_config)
        self.cosmos_out_dim = 16
        self.cosmos_patch_size = 16

        self.patch_size = patch_size
        # assert patch_size[0] * patch_size[1] * self.cosmos_out_dim == hidden_size, f"hidden size {hidden_size} is not matched with patch size {patch_size} and cosmos output dim {self.cosmos_out_dim}"
        if patch_size[0] * patch_size[1] * self.cosmos_out_dim != hidden_size:
            self.out_proj = nn.Linear(patch_size[0] * patch_size[1] * self.cosmos_out_dim, hidden_size)
        else:
            self.out_proj = nn.Identity()

        self.view_tokens = nn.Embedding(len(self.multiview_cams) * 2, hidden_size)

        for param in self.cosmos.parameters():
            if param.requires_grad:
                param.requires_grad = learnable

    @staticmethod
    def _split_image(input_image, patch_size):
        bs, c, h, w = input_image.shape
        patch_h, patch_w = patch_size
        
        patches = input_image.unfold(2, patch_h, patch_h).unfold(3, patch_w, patch_w)  # (bs, 3, num_patches_h, num_patches_w, patch_h, patch_w)
        
        patches = patches.permute(0, 2, 3, 1, 4, 5).contiguous()  # (bs, num_patches_h, num_patches_w, 3, patch_h, patch_w)
        num_patches_h, num_patches_w = patches.shape[1: 3]
        patches = patches.view(-1, c, patch_h, patch_w)  # (bs * num_patches_h * num_patches_w, 3, patch_h, patch_w)
        
        return patches, (num_patches_h, num_patches_w)
    
    @staticmethod
    def _combine_image(patches, bs, size, patch_size):
        h, w = size
        patch_h, patch_w = patch_size
        c = patches.shape[1]
        num_patches_h = h // patch_h
        num_patches_w = w // patch_w
        
        patches = patches.view(bs, num_patches_h, num_patches_w, c, patch_h, patch_w)
        
        output = patches.permute(0, 3, 1, 4, 2, 5).contiguous()  # (bs, 3, num_patches_h, patch_h, num_patches_w, patch_w)
        output = output.view(bs, c, h, w)  # (bs, 3, h, w)
        
        return output

    @staticmethod
    def _spatial_interpolate(x, patch_size):
        patch_h, patch_w = patch_size
        x = F.interpolate(x, mode='bilinear', scale_factor=(1 / patch_h, 1 / patch_w))
        return x

    @staticmethod
    def _channel_reshuffle(x, patch_size):
        patch_h, patch_w = patch_size
        B, C, H, W = x.shape
        num_h = H // patch_h
        num_w = W // patch_w
        x_reshaped = x.view(B, C, num_h, patch_h, num_w, patch_w)
        
        x_permuted = x_reshaped.permute(0, 1, 3, 5, 2, 4).contiguous()  # (B, C, ph, pw, num_h, num_w)
        
        shuffled = x_permuted.view(B, C * patch_h * patch_w, num_h, num_w)
        return shuffled

    @staticmethod
    def _channel_inverse_reshuffle(x, original_size, patch_size):
        original_h, original_w = original_size
        patch_h, patch_w = patch_size
        B, C_merged, num_h, num_w = x.shape
        original_C = C_merged // (patch_h * patch_w)
    
        patches = x.view(B, original_C, patch_h, patch_w, num_h, num_w)
        patches = patches.permute(0, 1, 4, 5, 2, 3).contiguous()
        output = patches.reshape(B, original_C, original_h, original_w)
        return output

    def _enocode_image(self, image):
        cosmos_output = self.cosmos(image)
        if self.patch_size != (1, 1):
            cosmos_output = self._channel_reshuffle(cosmos_output, self.patch_size)
        _, _, h, w = cosmos_output.shape
        cosmos_output = self.out_proj(cosmos_output.flatten(2, 3).permute(0, 2, 1))
        cosmos_output = cosmos_output.permute(0, 2, 1).reshape(-1, self.hidden_size, h, w)
        return cosmos_output
        
    def forward(self, input_dict):
        image_data = input_dict['image']
        hist_img_feat = input_dict.get("hist_img_feat", None)
        batch_size = input_dict["batch_size"]

        hist_token_temporal = []
        if hist_img_feat is not None:
            prev = 0
            for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs[:-1]):
                multiview_cam_list, rescale_rate_list = multiview_config
                hist_token_multiview = {}
                for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                    h, w = self.video_shape[multiview_cam][:2]
                    frame_token_len = int((h // self.cosmos_patch_size // self.patch_size[0] * rescale_rate[0]) * (w // self.cosmos_patch_size // self.patch_size[1] * rescale_rate[1]))
                    if prev+frame_token_len > hist_img_feat.shape[1]:
                        raise RuntimeError(f"the size of history image token is not matched !")
                    hist_token_multiview[multiview_cam] = hist_img_feat[:, prev:prev+frame_token_len]
                    prev += frame_token_len
                hist_token_temporal.append(hist_token_multiview)

        feat_list = []
        for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs):
            multiview_cam_list, rescale_rate_list = multiview_config
            temporal_feat_list = []
            hist_token_multiview = {}
            for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                cam_index = self.multiview_cams.index(multiview_cam)
                view_token = self.view_tokens(
                    torch.tensor([cam_index*2, cam_index*2+1], dtype=torch.int64).cuda()
                )[None].repeat(batch_size, 1, 1)
                temporal_feat_list.append(view_token[:, 0:1])
                
                if hist_img_feat is not None and temporal_idx <= len(hist_token_temporal)-1:
                    token = hist_token_temporal[temporal_idx][multiview_cam]
                else:
                    frame = image_data[f'video:{multiview_cam}'][:, -(len(self.temporal_multiview_configs) - temporal_idx)]
                    token = self._enocode_image(frame)
                    token = F.interpolate(token, mode='bilinear', scale_factor=rescale_rate)
                    token = token.flatten(2, 3).permute(0, 2, 1) # B, HW, C
                    hist_token_multiview[multiview_cam] = token

                temporal_feat_list.append(token)
                temporal_feat_list.append(view_token[:, 1:2])

            if len(hist_token_temporal) < temporal_idx + 1 and hist_token_multiview:
                hist_token_temporal.append(hist_token_multiview)

            temporal_feat_list = torch.cat(temporal_feat_list, dim=1)
            feat_list.append(temporal_feat_list)

        embeds = torch.cat(feat_list, dim=1)
        if embeds.shape[1] != self.sequence_size:
            raise RuntimeError(f"embeds sequence size is not equal to {self.sequence_size}")

        # history for cache
        next_hist_img_feat = []
        if len(hist_token_temporal) != len(self.temporal_multiview_configs):
            raise RuntimeError(f"the shape of hist_token_temporal is wrong !")
        for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs[:-1]):
            multiview_cam_list, rescale_rate_list = multiview_config
            for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                h, w = self.video_shape[multiview_cam][:2]
                frame_token_len = int((h // self.cosmos_patch_size // self.patch_size[0] * rescale_rate[0]) * (w // self.cosmos_patch_size // self.patch_size[1] * rescale_rate[1]))
                token = hist_token_temporal[temporal_idx+1][multiview_cam]
                if token.shape[1] != frame_token_len:
                    token = token.permute(0, 2, 1).reshape(-1, self.hidden_size, int(h // self.cosmos_patch_size // self.patch_size[0]), int(w // self.cosmos_patch_size // self.patch_size[1]))
                    token = F.interpolate(token, mode='bilinear', scale_factor=rescale_rate)
                    token = token.flatten(2, 3).permute(0, 2, 1) # B, HW, C
                next_hist_img_feat.append(token)
        next_hist_img_feat = torch.cat(next_hist_img_feat, dim=1)
        if hist_img_feat is not None and hist_img_feat.shape[1] != next_hist_img_feat.shape[1]:
            raise RuntimeError(f"next_hist_img_feat shape is wrong, expect {hist_img_feat.shape}, but got {next_hist_img_feat.shape}")
        extra_output = {"hist_img_feat": next_hist_img_feat}

        return embeds, None, None, extra_output
    

if __name__ == "__main__":
    multiview_cams = [
        "/camera/front/main",
        "/camera/front/narrow",
        "/camera/side/front/left",
        "/camera/side/front/right",
        "/camera/side/rear/left",
        "/camera/side/rear/right",
        "/camera/rear",
    ]

    video_shape = {
        "/camera/front/main": [512, 1536, 224, 0], # heigth, width, top, left
        "/camera/front/narrow": [512, 512, 0, 0],
        "/camera/side/front/left": [512, 512, 0, 0],
        "/camera/side/front/right": [512, 512, 0, 512],
        "/camera/side/rear/left": [512, 512, 0, 0],
        "/camera/side/rear/right": [512, 512, 0, 512],
        "/camera/rear": [512, 512, 0, 0],
    }

    temporal_multiview_configs = [
        [['/camera/front/main'], [(0.5, 0.5)]],
        [['/camera/front/main'], [(0.5, 0.5)]],
        [['/camera/front/main'], [(0.5, 0.5)]],
        [['/camera/front/main'], [(0.5, 0.5)]],
        [
            [
                "/camera/front/main",
                "/camera/front/narrow",
                "/camera/side/front/left",
                "/camera/side/front/right",
                "/camera/side/rear/left",
                "/camera/side/rear/right",
                "/camera/rear",
            ],
            [(1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1), (1, 1)],
        ],
    ]

    cosmos_patch_size = 16
    patch_size = (2, 2)

    view_start_token_len = 1
    view_end_token_len = 1
    visual_sequence_size = 0 # 2836
    history_visual_sequence_size = 0 # 768
    for temporal_index, multiview_config in enumerate(temporal_multiview_configs):
        multiview_cam_list, rescale_rate_list = multiview_config
        for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
            h, w = video_shape[multiview_cam][:2]
            visual_sequence_size += view_start_token_len
            frame_token_len = int((h // cosmos_patch_size // patch_size[0] * rescale_rate[0]) * (w // cosmos_patch_size // patch_size[1] * rescale_rate[1]))
            visual_sequence_size += frame_token_len
            visual_sequence_size += view_end_token_len
            if temporal_index < len(temporal_multiview_configs) - 1:
                history_visual_sequence_size += frame_token_len

    print(f"visual sequence size is {visual_sequence_size}, history visual sequence size is {history_visual_sequence_size}")

    model = VisualTokenizer(
        cosmos_config={
            "type": "plannn3.model.encoder.net.cosmos_continuous_student.CosmosEncoder",
            "checkpoint": "/perception-hl/jialing.fang/CI16_16_student_checkpoint_512_512_step_20000.pth",
            "use_hpc": False,
        },
        patch_size=patch_size,
        ignore_index=-1,
        learnable=True,
        hidden_size=1024,
        multiview_cams=multiview_cams,
        temporal_multiview_configs=temporal_multiview_configs,
        video_shape=video_shape,
        sequence_size=visual_sequence_size,
    )
    model = model.cuda()
    model.eval()

    stream_image_data = {
        'video:/camera/front/main': torch.randn(1, 6, 3, 512, 1536).cuda(),
        'video:/camera/front/narrow': torch.randn(1, 2, 3, 512, 512).cuda(),
        'video:/camera/side/front/left': torch.randn(1, 2, 3, 512, 512).cuda(),
        'video:/camera/side/front/right': torch.randn(1, 2, 3, 512, 512).cuda(),
        'video:/camera/side/rear/left': torch.randn(1, 2, 3, 512, 512).cuda(),
        'video:/camera/side/rear/right': torch.randn(1, 2, 3, 512, 512).cuda(),
        'video:/camera/rear': torch.randn(1, 2, 3, 512, 512).cuda(),
    }

    input_dict_0 = {
        "batch_size": 1,
        "image": {
            'video:/camera/front/main': stream_image_data['video:/camera/front/main'][:, :-1],
            'video:/camera/front/narrow': stream_image_data['video:/camera/front/narrow'][:, :-1],
            'video:/camera/side/front/left': stream_image_data['video:/camera/side/front/left'][:, :-1],
            'video:/camera/side/front/right': stream_image_data['video:/camera/side/front/right'][:, :-1],
            'video:/camera/side/rear/left': stream_image_data['video:/camera/side/rear/left'][:, :-1],
            'video:/camera/side/rear/right': stream_image_data['video:/camera/side/rear/right'][:, :-1],
            'video:/camera/rear': stream_image_data['video:/camera/rear'][:, :-1],
        },
        # "hist_img_feat": torch.randn(1, 4260, 1024).cuda(),
    }

    input_dict_1 = {
        "batch_size": 1,
        "image": {
            'video:/camera/front/main': stream_image_data['video:/camera/front/main'][:, 1:],
            'video:/camera/front/narrow': stream_image_data['video:/camera/front/narrow'][:, 1:],
            'video:/camera/side/front/left': stream_image_data['video:/camera/side/front/left'][:, 1:],
            'video:/camera/side/front/right': stream_image_data['video:/camera/side/front/right'][:, 1:],
            'video:/camera/side/rear/left': stream_image_data['video:/camera/side/rear/left'][:, 1:],
            'video:/camera/side/rear/right': stream_image_data['video:/camera/side/rear/right'][:, 1:],
            'video:/camera/rear': stream_image_data['video:/camera/rear'][:, 1:],
        },
        # "hist_img_feat": torch.randn(1, 4260, 1024).cuda(),
    }

    out1 = model(input_dict_0)
    print(out1[0].shape)

    out2 = model(input_dict_1)
    print(out2[0].shape)

    input_dict_1.update({
        "hist_img_feat": out1[-1]["hist_img_feat"],
    })

    out2_with_hist = model(input_dict_1)
    print(out2_with_hist[0].shape)

    print((out2[0] - out2_with_hist[0]).abs().max())