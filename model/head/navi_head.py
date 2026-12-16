import torch
from torch import nn

from plannn3.model.network import LayerNorm, RMSNorm  


class NaviHead(torch.nn.Module):
    def __init__(
        self,
        input_dim=1024,
        output_dim=5,
        use_rmsnorm=False,
        use_bias=False,
        num_lanes=13,
        lane_dim=128,
    ):
        super().__init__()
        self.num_lanes = num_lanes
        self.num_classes = output_dim
        self.lane_dim = lane_dim
        self.ln = LayerNorm(input_dim, bias=use_bias) if not use_rmsnorm else RMSNorm(input_dim)
        # 从global feature映射到每个lane embedding
        self.lane_proj = nn.Linear(input_dim, num_lanes * lane_dim, bias=False)
        # lane位置编码（-6 ~ 6）
        self.lane_embedding = nn.Embedding(num_lanes, lane_dim)
        self.head = nn.Linear(lane_dim, output_dim, bias=False)

    def forward(self, hidden_states):
        hidden_state = hidden_states[:, 57:58] # highlight last token
        hidden_state = self.ln(hidden_state)
        
        B = hidden_state.shape[0]
        
        hidden_state = hidden_state.squeeze(1) 
        
        lane_feat = self.lane_proj(hidden_state)  # [B, 13*lane_dim]
        lane_feat = lane_feat.view(B, self.num_lanes, self.lane_dim)  # [B, 13, D]
        
        # 加lane index embedding
        lane_ids = torch.arange(self.num_lanes, device=lane_feat.device)  # [13]
        lane_emb = self.lane_embedding(lane_ids)  # [13, D]
        
        lane_feat = lane_feat + lane_emb.unsqueeze(0)  # [B, 13, D]
        
        navi_logits = self.head(lane_feat) # B, 13, 5
        pred_ids = torch.argmax(navi_logits, dim=-1) # B, 13
        
        output = {
            "logits": navi_logits,
            "pred_ids": pred_ids,
        }
        return output