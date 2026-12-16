import torch
import torch.nn as nn
import torch.nn.functional as F


class AuxCELoss(torch.nn.Module):
    def __init__(self, temporal_weight=0., L2_weight=None, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.temporal_weight = temporal_weight
        self.L2_weight = L2_weight
        self.loss_func = torch.nn.CrossEntropyLoss(reduce=False)
    
    def forward(self, head_outputs, labels, masks):
        # logits: B, L, C
        # labels: B, L
        if labels is None:
            return {}

        logits = head_outputs["logits"]
        logits = logits.flatten(0, 1)

        if masks is None:
            masks = torch.ones_like(labels)

        loss = masks * self.loss_func(logits, labels)
        return {
            "loss": loss.mean() * self.loss_weight
        }
