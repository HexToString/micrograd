import torch

class Traj_CE_Loss(torch.nn.Module):
    def __init__(self, temporal_weight=0., L2_weight=None, loss_weight=1.0):
        super().__init__()


        self.loss_weight = loss_weight
        self.temporal_weight = temporal_weight
        self.L2_weight = L2_weight
        self.loss_func = torch.nn.CrossEntropyLoss(reduce=False)
    
    def forward(self, head_outputs, labels, masks):
        # logits: B, L, C
        # labels: B, L
        # masks: B, L-1
        if labels is None:
            return {}

        logits = head_outputs["logits"]
        if masks is None:
            masks = torch.ones_like(logits[:, :-1, 0])

        batch_size, sequence_size, hidden_dim = logits.shape
        logits = logits.float()
        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        # Flatten the tokens
        shift_logits = shift_logits.contiguous()
        shift_labels = shift_labels.contiguous()

        shift_logits = shift_logits.flatten(0, 1)
        shift_labels = shift_labels.view(-1)
        valid_mask = masks.view(-1) > 0

        if valid_mask.sum().item() > 0:
            planner_loss = self.loss_func(shift_logits, shift_labels) # B*N
            planner_weight = torch.ones_like(planner_loss.reshape(batch_size, -1)) # B, N
            if self.temporal_weight > 0:
                weight = torch.arange(
                    1 + self.temporal_weight,
                    1 - self.temporal_weight,
                    step=-2 * self.temporal_weight / (sequence_size - 1),
                    device=self.device,
                ).repeat(batch_size, 1) # B, N
                planner_weight = weight * planner_weight
            if self.L2_weight is not None:
                # predict_next_wps, gt_next_wps: B, N, 3
                # planner_loss: B * N
                L2_weight = predict_next_wps.new_tensor(self.L2_weight) # 3
                L2_error = valid_mask.reshape(batch_size, -1) * ((predict_next_wps - gt_next_wps).abs() * L2_weight).float_power(2).sum(-1).sqrt().float() # B, N
                weight = L2_error * L2_error.shape[1] / L2_error.sum(1, keepdim=True) # B, N
                planner_weight = weight * planner_weight

            planner_weight = planner_weight * planner_weight.shape[1] / planner_weight.sum(1, keepdim=True) # B, N
            planner_loss = planner_weight.flatten() * planner_loss

            # hack traj loss
            tmp_planner_loss = planner_loss.detach().reshape(batch_size, -1)
            pca_loss = tmp_planner_loss[:, 2:].mean()

            planner_loss = planner_loss[valid_mask]
        else:
            planner_loss = self.loss_func(shift_logits, shift_labels) * 0.
            pca_loss = planner_loss.detach().mean() * 0.

        output = {
            "loss": planner_loss.mean() * self.loss_weight,
            "pca_loss": pca_loss.detach()
        }
        return output