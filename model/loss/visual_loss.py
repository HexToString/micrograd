import torch

class Visual_CE_Loss(torch.nn.Module):
    def __init__(self, temporal_weight=0., L2_weight=None, loss_weight=1.0):
        super().__init__()


        self.loss_weight = loss_weight
        self.loss_func = torch.nn.CrossEntropyLoss()
    
    def forward(self, logits, labels, masks):
        # logits: B, L, C
        # labels: B, L    
        batch_size, seq_len, vocab_size = logits.shape
        logits = logits.float()

        shift_logits = logits[:, :-1, :]
        shift_labels = labels[:, 1:]
        shift_logits = shift_logits.contiguous()
        shift_labels = shift_labels.contiguous()

        # loss_fct = FocalLoss()
        shift_logits = shift_logits.flatten(0, 1)
        shift_labels = shift_labels.view(-1)
        shift_labels = shift_labels.to(shift_logits.device)
        loss = self.loss_func(shift_logits, shift_labels) * self.loss_weight
        output = {"loss": loss}
        return output