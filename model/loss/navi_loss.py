import torch

class Navi_CE_Loss(torch.nn.Module):
    def __init__(self, loss_weight=1.0, class_weight=None):
        super().__init__()
        self.loss_weight = loss_weight
        if class_weight is not None:
            weight = torch.tensor(class_weight).float()
        else:
            weight = None
        self.loss_func = torch.nn.CrossEntropyLoss(weight=weight, reduce=False, ignore_index=-1)
    
    def forward(self, head_outputs, labels, masks):
        # logits: B, L, C
        # labels: B, L
        # masks: B, L-1
        if labels is None:
            return {}

        logits = head_outputs["logits"]
        if masks is None:
            masks = torch.ones_like(logits[:, :, 0])
        
        # if a sample's labels are all 0, it means no valid label
        all_zero_mask = (labels.sum(dim=-1) == 0)  # [B]
        if all_zero_mask.any():
            masks[all_zero_mask] = 0
        
        logits = logits.float()
        logits = logits.flatten(0, 1)
        labels = labels.view(-1)
        valid_mask = masks.view(-1) > 0

        if valid_mask.sum().item() > 0:
            navi_loss = self.loss_func(logits, labels) # B*N
            navi_loss = navi_loss[valid_mask]
        else:
            navi_loss = self.loss_func(logits, labels) * 0.

        output = {
            "loss": navi_loss.mean() * self.loss_weight,
        }
        return output