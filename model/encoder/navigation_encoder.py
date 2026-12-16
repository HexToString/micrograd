import json
import torch
from torch import nn

from plannn3.model.common import gen_sineembed_for_position

class NaviTokenizer(torch.nn.Module):
    def __init__(
        self,
        use_traffic_info=False,
        use_guide_group=False,
        use_highlight_lane_info=False,
        hidden_size=1024,
        sequence_size=8,
        order=["traffic_info", "guide_group"], # ["highlight_lane_info", "traffic_info", "guide_group", "guide_line", "guide_line_v2"]
        mode="train",
    ) -> None:
        super().__init__()
        self.mode = mode

        self.use_traffic_info = use_traffic_info
        self.use_guide_group = use_guide_group
        self.use_highlight_lane_info = use_highlight_lane_info

        self.sequence_size = sequence_size
        self.hidden_size = hidden_size
        self.order = order
        print("-"*30 + f"navi info order: {order}" + "-"*30)


        if "traffic_info" in self.order:
            self.traffic_light_direction_embeds = nn.Embedding(
                5, hidden_size
            )
            self.traffic_light_type_embeds = nn.Embedding(
                4, hidden_size
            )
            self.traffic_light_countdown_embeds = nn.Embedding(
                201, hidden_size
            )

        if "guide_group" in self.order:
            self.guide_mainaction_embeds = nn.Embedding(
                21, hidden_size
            )
            self.guide_assisaction_embeds = nn.Embedding(
                92, hidden_size
            )

        if "highlight_lane_info" in self.order:
            self.highlight_lane_candrive_id_embeds = nn.Embedding(11, hidden_size)
            self.highlight_lane_change_type_embeds = nn.Embedding(5, hidden_size)
        
        if "guide_line" in self.order:
            self.guide_line_mlp = nn.Sequential(nn.Linear(2, 20), nn.GELU(), nn.Linear(20, 20))
            self.guide_line_fusion_mlp = nn.Sequential(nn.Linear(400, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))
        
        if "guide_line_v2" in self.order:
            self.guide_line_mlp_v2 = nn.Sequential(nn.Linear(20, 200), nn.GELU(), nn.Linear(200, 200))
            self.guide_line_fusion_mlp_v2 = nn.Sequential(nn.Linear(400, hidden_size), nn.GELU(), nn.Linear(hidden_size, hidden_size))

    def tokenizer_traffic_info(self, input_dict):
        # B, 5
        traffic_info = input_dict["planner_navi_input"][:, 7:]
        traffic_info = traffic_info + 1 # [-1, K] -> [0, K+1]
        traffic_tokens = traffic_info[:, 0:3].to(torch.int64)
        traffic_tokens = torch.cat(
            [
                torch.clip(traffic_tokens[:, 0:1], 0, self.traffic_light_direction_embeds.weight.shape[0] - 1),
                torch.clip(traffic_tokens[:, 1:2], 0, self.traffic_light_type_embeds.weight.shape[0] - 1),
                torch.clip(traffic_tokens[:, 2:3], 0, self.traffic_light_countdown_embeds.weight.shape[0] - 1),
            ],
            dim=1
        )

        traffic_distance = traffic_info[:, 3:4]
        traffic_speedlimit = traffic_info[:, 4:5]

        traffic_light_direction_embed = self.traffic_light_direction_embeds(traffic_tokens[:, 0:1])
        traffic_light_type_embed = self.traffic_light_type_embeds(traffic_tokens[:, 1:2])
        traffic_light_countdown_embed = self.traffic_light_countdown_embeds(traffic_tokens[:, 2:3])

        traffic_light_distance = traffic_distance.unsqueeze(2) / 50.
        traffic_light_points = torch.cat([traffic_light_distance, torch.zeros_like(traffic_light_distance)], dim=-1)
        traffic_light_dis_embed = gen_sineembed_for_position(traffic_light_points, self.hidden_size).to(traffic_light_direction_embed)

        traffic_light_speedlimit = traffic_speedlimit.unsqueeze(2) / 3.6 / 30.
        traffic_light_points = torch.cat([traffic_light_speedlimit, torch.zeros_like(traffic_light_speedlimit)], dim=-1)
        traffic_light_speedlimit_embed = gen_sineembed_for_position(traffic_light_points, self.hidden_size).to(traffic_light_direction_embed)

        traffic_light_embeds = torch.cat(
            [
                traffic_light_direction_embed,
                traffic_light_type_embed,
                traffic_light_countdown_embed,
                traffic_light_dis_embed,
                traffic_light_speedlimit_embed,

            ],
            dim=1,
        )  # [B, 4, hidden_size]
        return traffic_light_embeds

    def tokenizer_guide_group(self, input_dict):
        guide_group = input_dict["planner_navi_input"][:, 4:7]
        guide_tokens = guide_group[:, 0:2].to(torch.int64)
        guide_tokens = torch.cat(
            [
                torch.clip(guide_tokens[:, 0:1], 0, self.guide_mainaction_embeds.weight.shape[0] - 1),
                torch.clip(guide_tokens[:, 1:2], 0, self.guide_assisaction_embeds.weight.shape[0] - 1),
            ],
            dim=1
        )
        guide_distance = guide_group[:, 2:3]

        guide_mainaction_embed = self.guide_mainaction_embeds(guide_tokens[:, 0:1])
        guide_assisaction_embed = self.guide_assisaction_embeds(guide_tokens[:, 1:2])


        guide_distance = guide_distance.unsqueeze(2) / 50.
        guide_points = torch.cat([guide_distance, torch.zeros_like(guide_distance)], dim=-1)
        guide_distance_embed = gen_sineembed_for_position(guide_points, self.hidden_size).to(guide_mainaction_embed)

        guide_embeds = torch.cat(
            [
                guide_mainaction_embed,
                guide_assisaction_embed,
                guide_distance_embed,
            ],
            dim=1,
        )  # [B, 3, hidden_size]
        return guide_embeds

    def tokenizer_highlight_lane_info(self, input_dict):
        # highlight_lane_info = highlight_lane_attrs  # [B, max_num_lane, 6]
        # highlight_lane_dis = highlight_lane_distance  # [B, 1]

        highlight_lane_attrs = input_dict["highlight_lane_attrs"]
        highlight_lane_distance = input_dict["highlight_lane_distance"]

        # highlight_lane_attrs: B, 10, 6
        batch_size = highlight_lane_attrs.shape[0]
        lane_num = (highlight_lane_attrs[:, :, 2] >= 0).sum(-1) # B

        lane_change_type = highlight_lane_attrs[:, :, 5] # B, 10
        lane_change_type = lane_change_type.to(torch.int64)

        lane_candrive = highlight_lane_attrs[:, :, 1] > 0 # B, 10
        lane_id = torch.arange(1, 11, device=highlight_lane_attrs.device).repeat(batch_size, 1) # B, 10
        reverse_lane_id = lane_num.unsqueeze(-1) + 1 - lane_id
        lane_candrive_id = lane_id * lane_candrive # B, 10
        reverse_lane_candrive_id = reverse_lane_id * lane_candrive # B, 10
        lane_candrive_id = lane_candrive_id.to(torch.int64)
        reverse_lane_candrive_id = reverse_lane_candrive_id.to(torch.int64)

        lane_change_type = torch.clip(lane_change_type, 0, self.highlight_lane_change_type_embeds.weight.shape[0] - 1)
        lane_candrive_id = torch.clip(lane_candrive_id, 0, self.highlight_lane_candrive_id_embeds.weight.shape[0] - 1)
        reverse_lane_candrive_id = torch.clip(reverse_lane_candrive_id, 0, self.highlight_lane_candrive_id_embeds.weight.shape[0] - 1)
        
        lane_change_type_embed = self.highlight_lane_change_type_embeds(lane_change_type) # B, 10, hidden_size
        lane_candrive_id_embed = self.highlight_lane_candrive_id_embeds(lane_candrive_id) # # B, 10, hidden_size
        reverse_lane_candrive_id_embed = self.highlight_lane_candrive_id_embeds(reverse_lane_candrive_id) # # B, 10, hidden_size

        highlight_lane_embeds = torch.stack(
            [
                lane_change_type_embed,
                lane_candrive_id_embed,
                reverse_lane_candrive_id_embed,
            ],
            dim=1,
        ).flatten(1, 2)  # [B, 3*10, hidden_size]
        return highlight_lane_embeds
    
    def tokenizer_guide_line(self, input_dict):
        guide_line = input_dict["guide_line"] # B, 20, 2
        mask = guide_line[:, :, 1:2] > -1000 # B, 20, 1
        guide_line = guide_line / 50.

        feats = self.guide_line_mlp(guide_line) * mask
        feats = feats.flatten(1, 2) # B, 20*20
        guide_embeds = self.guide_line_fusion_mlp(feats) # B, embed
        return guide_embeds.unsqueeze(1) # B, 1, embed


    def tokenizer_guide_line_v2(self, input_dict):
        guide_line = input_dict["guide_line"] # B, 20, 2
        mask = guide_line[:, :1, 1:2] > -1000 # B, 1, 1

        guide_line = torch.cat(
            [
                torch.clip(guide_line[:, :, 0:1], -30, 220) / 50.,
                torch.clip(guide_line[:, :, 1:2], -100, 100) / 50.,
            ],
            dim=2
        )

        feats = self.guide_line_mlp_v2(guide_line.permute(0, 2, 1)) * mask
        feats = feats.flatten(1, 2) # B, 200*2
        guide_embeds = self.guide_line_fusion_mlp_v2(feats) # B, embed
        return guide_embeds.unsqueeze(1) # B, 1, embed

    def forward(self, input_dict):
        navi_embeds = []
        for name in self.order:
            embeds = getattr(self, f"tokenizer_{name}")(input_dict)
            navi_embeds.append(embeds)
        
        embeds = torch.cat(navi_embeds, dim=1)
        if embeds.shape[1] != self.sequence_size:
            raise RuntimeError(f"embeds sequence size is not equal to {self.sequence_size}")
        return embeds, None, None, None