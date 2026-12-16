import torch

class Speed_CE_Loss(torch.nn.Module):
    def __init__(self, loss_weight=1.0):
        super().__init__()
        self.loss_weight = loss_weight
        self.loss_func = torch.nn.CrossEntropyLoss(reduce=False, ignore_index=-1)
    
    def forward(self, head_outputs, labels, masks):
        # logits: B, 1, C
        # speed_gap: B, 1
        # masks: B, 1
        if labels is None:
            return {}

        logits = head_outputs["logits"]
        if masks is None:
            masks = torch.ones_like(logits[:, :, 0])

        logits = logits.float()
        logits = logits.flatten(0, 1)
        labels = labels.view(-1)
        valid_mask = masks.view(-1) > 0
        if valid_mask.sum().item() > 0:
            speed_loss = self.loss_func(logits, labels) # B*N
            speed_loss = speed_loss[valid_mask]
        else:
            speed_loss = self.loss_func(logits, labels) * 0.

        output = {
            "loss": speed_loss.mean() * self.loss_weight,
        }
        return output
