import torch
import torch.nn as nn
from torch.nn import functional as F
import timm
from functools import partial

from plannn3.utils.build import build_from_cfg
from plannn3.model.encoder.net.ops import image_normalize, channel_reshuffle, spatial_interpolate, maxpool, avgpool, image_tile, image_untile


FEATURE_MERGE_FUNCTION_MAP = {
    'spatial_interpolate': spatial_interpolate,
    'channel_reshuffle': channel_reshuffle,
    'maxpool': maxpool,
    'avgpool': avgpool,
}


class AttentionDownsample(nn.Module):
    def __init__(self, dim, patch_size):
        super().__init__()
        self.query = nn.Conv2d(dim, dim, 1)
        self.key = nn.Conv2d(dim, dim, 1)
        self.value = nn.Conv2d(dim, dim, 1)
        self.patch_size = patch_size

    def forward(self, x):
        B, C, H, W = x.shape
        q = self.query(x)
        k = self.key(x)
        v = self.value(x)
        attn = torch.sigmoid((q * k).sum(dim=1, keepdim=True))  # [B,1,H,W]
        out = F.avg_pool2d(v * attn, self.patch_size)
        return out


class VisualTokenizer(nn.Module):
    def __init__(
        self,
        timm_config=None,
        patch_size=(8, 8),
        ignore_index=-1,
        learnable=False,
        hidden_size=1024,
        multiview_cams=None,
        temporal_multiview_configs=None,
        video_shape=None,
        sequence_size=None,
        feature_merge_method='channel_reshuffle',
        return_pe=True,
        point_encoder_cfg=None,
        freeze=False,
    ):
        super(VisualTokenizer, self).__init__()

        self.multiview_cams = multiview_cams
        self.temporal_multiview_configs = temporal_multiview_configs
        self.video_shape = video_shape
        self.ignore_index = ignore_index
        self.hidden_size = hidden_size
        self.sequence_size = sequence_size
        self.feature_merge_method = feature_merge_method
        if self.feature_merge_method not in ['spatial_interpolate', 'channel_reshuffle', 'maxpool', 'avgpool', 'conv', 'depthwise_conv', 'attention']:
            raise RuntimeError(f"feature_merge_method {self.feature_merge_method} is not supported !")
        
        self.main_view = 'video:/camera/front/main'

        self.timm, self.timm_out_dim, self.timm_patch_size, self.timm_mean, self.timm_std = VisualTokenizer._build_timm_model(timm_config)
        self.layer = timm_config.get('layer', -1)
        self.requires_tile = timm_config['model_name'] in [
            'vit_base_patch16_224',
        ]

        if feature_merge_method == 'conv':
            self.merge_layer = nn.Conv2d(
                in_channels=self.timm_out_dim,
                out_channels=self.timm_out_dim,
                kernel_size=patch_size,
                stride=patch_size,
            )
        elif feature_merge_method == 'depthwise_conv':
            self.merge_layer = nn.Sequential(
                nn.Conv2d(
                    in_channels=self.timm_out_dim,
                    out_channels=self.timm_out_dim,
                    kernel_size=patch_size,
                    stride=patch_size,
                    groups=self.timm_out_dim,
                ),
                nn.Conv2d(
                    in_channels=self.timm_out_dim,
                    out_channels=self.timm_out_dim,
                    kernel_size=(1, 1),
                ),
            )
        elif feature_merge_method == 'attention':
            self.merge_layer = AttentionDownsample(
                dim=self.timm_out_dim,
                patch_size=patch_size,
            )
        
        if feature_merge_method not in FEATURE_MERGE_FUNCTION_MAP:
            self.feature_merge_func = self.merge_layer
        else:
            self.feature_merge_func = partial(FEATURE_MERGE_FUNCTION_MAP[feature_merge_method], patch_size=patch_size)

        self.patch_size = patch_size
        if self.feature_merge_method == 'channel_reshuffle':
            out_dim = patch_size[0] * patch_size[1] * self.timm_out_dim
        else:
            out_dim = self.timm_out_dim
        if out_dim != hidden_size:
            self.out_proj = nn.Linear(out_dim, hidden_size)
        else:
            self.out_proj = nn.Identity()

        self.view_tokens = nn.Embedding(len(self.multiview_cams) * 2, hidden_size)

        for param in self.timm.parameters():
            if param.requires_grad:
                param.requires_grad = learnable

        self.return_pe = return_pe
        if self.return_pe:
            self.point_encoder = build_from_cfg(point_encoder_cfg)
        else:
            self.point_encoder = None
        self.pe_embedding = None

        for param in self.parameters():
            if param.requires_grad and freeze:
                param.requires_grad = False

    def build_pe_embedding(self, height, width, device, dtype):
        pe = torch.stack(
            torch.meshgrid(
                [
                    torch.arange(height),
                    torch.arange(width),
                ]
            ), dim=-1
        ).to(dtype).to(device) + 0.5 # H, W, 2
        pe = pe.flatten(0, 1).unsqueeze(0) # 1, HW, 2
        # normalize
        pe[..., 0] = pe[..., 0] / height
        pe[..., 1] = pe[..., 1] / width
        
        pe_embedding = self.point_encoder(pe) # 1, HW, C
        return pe_embedding

    @staticmethod
    def _build_timm_model(timm_config):
        model = timm.create_model(timm_config['model_name'], pretrained=False)
        if 'checkpoint' in timm_config and timm_config['checkpoint'] is not None:
            ckpt = torch.load(timm_config['checkpoint'])
            model.load_state_dict(ckpt, strict=True)
        mean, std = model.pretrained_cfg['mean'], model.pretrained_cfg['std']
        with torch.no_grad():
            dummy_input = torch.randn(1, 3, 224, 224)
            _, intermediates = model.forward_intermediates(dummy_input)
        layer = timm_config.get('layer', -1)
        out_dim = intermediates[layer].shape[1]
        patch_size = dummy_input.shape[2] // intermediates[layer].shape[2]
        model.train()
        return model, out_dim, patch_size, mean, std

    def _enocode_image(self, image):
        image = image_normalize(image, self.timm_mean, self.timm_std)
        original_shape = image.shape
        if self.requires_tile:
            image = image_tile(image)
        _, intermediates = self.timm.forward_intermediates(image)
        selected_feat = intermediates[self.layer]
        if self.requires_tile:
            selected_feat = image_untile(selected_feat, original_shape)
        if self.patch_size != (1, 1):
            selected_feat = self.feature_merge_func(selected_feat)
        _, _, h, w = selected_feat.shape
        selected_feat = self.out_proj(selected_feat.flatten(2, 3).permute(0, 2, 1).contiguous())
        selected_feat = selected_feat.permute(0, 2, 1).reshape(-1, self.hidden_size, h, w).contiguous()
        return selected_feat
        
    def forward(self, input_dict):
        image_data = input_dict["image"]
        batch_size = image_data[f"video:{self.multiview_cams[0]}"].shape[0]
        hist_img_feat = input_dict.get("hist_img_feat", None)

        hist_token_temporal = []
        if hist_img_feat is not None:
            prev = 0
            for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs[:-1]):
                multiview_cam_list, rescale_rate_list = multiview_config
                hist_token_multiview = {}
                for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                    h, w = self.video_shape[multiview_cam][:2]
                    frame_token_len = int((h // self.timm_patch_size // self.patch_size[0] * rescale_rate[0]) * (w // self.timm_patch_size // self.patch_size[1] * rescale_rate[1]))
                    if prev+frame_token_len > hist_img_feat.shape[1]:
                        raise RuntimeError(f"the size of history image token is not matched !")
                    hist_token_multiview[multiview_cam] = hist_img_feat[:, prev:prev+frame_token_len]
                    prev += frame_token_len
                hist_token_temporal.append(hist_token_multiview)

        feat_list = []
        pe_list = []
        extra_output = {}
        for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs):
            multiview_cam_list, rescale_rate_list = multiview_config
            temporal_feat_list = []
            temporal_pe_list = []
            hist_token_multiview = {}
            for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                cam_index = self.multiview_cams.index(multiview_cam)
                view_token = self.view_tokens(
                    torch.tensor([cam_index*2, cam_index*2+1], dtype=torch.int64).cuda()
                )[None].repeat(batch_size, 1, 1)
                temporal_feat_list.append(view_token[:, 0:1])
                temporal_pe_list.append(torch.zeros_like(temporal_feat_list[-1]))
                
                if hist_img_feat is not None and temporal_idx <= len(hist_token_temporal)-1:
                    token = hist_token_temporal[temporal_idx][multiview_cam]
                else:
                    frame = image_data[f'video:{multiview_cam}'][:, -(len(self.temporal_multiview_configs) - temporal_idx)]
                    token = self._enocode_image(frame)
                    token = F.interpolate(token, mode='bilinear', scale_factor=rescale_rate)
                    token_height, token_width = token.shape[2:]
                    token = token.flatten(2, 3).permute(0, 2, 1).contiguous() # B, HW, C
                    hist_token_multiview[multiview_cam] = token

                if self.return_pe and temporal_idx == len(self.temporal_multiview_configs)-1 and multiview_cam == "/camera/front/main":
                    if self.pe_embedding is None:
                        self.pe_embedding = self.build_pe_embedding(token_height, token_width, token.device, token.dtype)

                temporal_feat_list.append(token)
                if self.return_pe and temporal_idx == len(self.temporal_multiview_configs)-1 and multiview_cam == "/camera/front/main":
                    temporal_pe_list.append(self.pe_embedding.expand(token.shape[0], -1, -1))
                else:
                    temporal_pe_list.append(torch.zeros_like(temporal_feat_list[-1]))
                temporal_feat_list.append(view_token[:, 1:2])
                temporal_pe_list.append(torch.zeros_like(temporal_feat_list[-1]))

            if len(hist_token_temporal) < temporal_idx + 1 and hist_token_multiview:
                hist_token_temporal.append(hist_token_multiview)

            temporal_feat_list = torch.cat(temporal_feat_list, dim=1)
            feat_list.append(temporal_feat_list)
            temporal_pe_list = torch.cat(temporal_pe_list, dim=1)
            pe_list.append(temporal_pe_list)

        embeds = torch.cat(feat_list, dim=1)
        pe = torch.cat(pe_list, dim=1)
        extra_output["pe"] = pe
        if embeds.shape[1] != self.sequence_size:
            raise RuntimeError(f"embeds sequence size {embeds.shape[1]} is not equal to {self.sequence_size}")

        # history for cache
        next_hist_img_feat = []
        if len(hist_token_temporal) != len(self.temporal_multiview_configs):
            raise RuntimeError(f"the shape of hist_token_temporal is wrong !")
        for temporal_idx, multiview_config in enumerate(self.temporal_multiview_configs[:-1]):
            multiview_cam_list, rescale_rate_list = multiview_config
            for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
                h, w = self.video_shape[multiview_cam][:2]
                frame_token_len = int((h // self.timm_patch_size // self.patch_size[0] * rescale_rate[0]) * (w // self.timm_patch_size // self.patch_size[1] * rescale_rate[1]))
                token = hist_token_temporal[temporal_idx+1][multiview_cam]
                if token.shape[1] != frame_token_len:
                    token = token.permute(0, 2, 1).reshape(-1, self.hidden_size, int(h // self.timm_patch_size // self.patch_size[0]), int(w // self.timm_patch_size // self.patch_size[1])).contiguous()
                    token = F.interpolate(token, mode='bilinear', scale_factor=rescale_rate)
                    token = token.flatten(2, 3).permute(0, 2, 1).contiguous() # B, HW, C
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

    base_res = 512
    start = base_res // 4 + base_res // 8 + base_res // 16

    video_shape = {
        "/camera/front/main": [base_res, base_res * 3, start, 0], # heigth, width, top, left
        "/camera/front/narrow": [base_res, base_res, 0, 0],
        "/camera/side/front/left": [base_res, base_res, 0, 0],
        "/camera/side/front/right": [base_res, base_res, 0, base_res],
        "/camera/side/rear/left": [base_res, base_res, 0, 0],
        "/camera/side/rear/right": [base_res, base_res, 0, base_res],
        "/camera/rear": [base_res, base_res, 0, 0],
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

    timm_patch_size = 16
    patch_size = (4, 4)

    view_start_token_len = 1
    view_end_token_len = 1
    visual_sequence_size = 0 # 2836
    history_visual_sequence_size = 0 # 768
    for temporal_index, multiview_config in enumerate(temporal_multiview_configs):
        multiview_cam_list, rescale_rate_list = multiview_config
        for multiview_cam, rescale_rate in zip(multiview_cam_list, rescale_rate_list):
            h, w = video_shape[multiview_cam][:2]
            visual_sequence_size += view_start_token_len
            frame_token_len = int((h // timm_patch_size // patch_size[0] * rescale_rate[0]) * (w // timm_patch_size // patch_size[1] * rescale_rate[1]))
            visual_sequence_size += frame_token_len
            visual_sequence_size += view_end_token_len
            if temporal_index < len(temporal_multiview_configs) - 1:
                history_visual_sequence_size += frame_token_len

    print(f"visual sequence size is {visual_sequence_size}, history visual sequence size is {history_visual_sequence_size}")

    model = VisualTokenizer(
        timm_config={
            "model_name": "vit_small_plus_patch16_dinov3.lvd1689m",
            "checkpoint": "/share-global/zeqi.li1/plannn3_shared/timm_pretrain_weight/vit_small_plus_patch16_dinov3.lvd1689m.bin",
            "layer": -1,
        },
        patch_size=patch_size,
        ignore_index=-1,
        learnable=True,
        hidden_size=1024,
        multiview_cams=multiview_cams,
        temporal_multiview_configs=temporal_multiview_configs,
        video_shape=video_shape,
        sequence_size=visual_sequence_size,
        feature_merge_method='spatial_interpolate',
    )
    model = model.cuda()
    model.eval()

    stream_image_data = {
        'video:/camera/front/main': torch.randn(1, 6, 3, base_res, base_res * 3).cuda(),
        'video:/camera/front/narrow': torch.randn(1, 2, 3, base_res, base_res).cuda(),
        'video:/camera/side/front/left': torch.randn(1, 2, 3, base_res, base_res).cuda(),
        'video:/camera/side/front/right': torch.randn(1, 2, 3, base_res, base_res).cuda(),
        'video:/camera/side/rear/left': torch.randn(1, 2, 3, base_res, base_res).cuda(),
        'video:/camera/side/rear/right': torch.randn(1, 2, 3, base_res, base_res).cuda(),
        'video:/camera/rear': torch.randn(1, 2, 3, base_res, base_res).cuda(),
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

    with torch.no_grad():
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
