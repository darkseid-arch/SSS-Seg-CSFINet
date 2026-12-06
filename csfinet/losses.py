"""Class-weighted focal and multiclass soft Dice losses, equations (29)-(31)."""
import torch
from torch import nn
from torch.nn import functional as F


class MixtureLoss(nn.Module):
    def __init__(self, focal_weight=0.5, dice_weight=0.5, gamma=2., alpha=None, ignore_index=255):
        super().__init__()
        if min(focal_weight, dice_weight, gamma) < 0 or focal_weight + dice_weight <= 0:
            raise ValueError("Invalid loss coefficients")
        self.focal_weight, self.dice_weight, self.gamma = focal_weight, dice_weight, gamma
        self.ignore = ignore_index
        self.register_buffer("alpha", torch.tensor(alpha, dtype=torch.float32) if alpha is not None else None)

    def forward(self, output, target):
        logits = output["logits"] if isinstance(output, dict) else output
        valid = target != self.ignore
        if not valid.any():
            return logits.sum() * 0
        n = logits.shape[1]
        clean = target.masked_fill(~valid, 0)
        if ((clean < 0) | (clean >= n)).any():
            raise ValueError("Target class ID outside model output range")
        logp = F.log_softmax(logits, dim=1)
        logpt = logp.gather(1, clean[:, None]).squeeze(1)
        weights = torch.ones_like(logpt)
        if self.alpha is not None:
            if self.alpha.numel() != n or (self.alpha < 0).any():
                raise ValueError("Focal alpha requires one nonnegative weight per class")
            weights = self.alpha[clean]
        focal = (-weights * (1 - logpt.exp()).pow(self.gamma) * logpt)[valid].mean()
        onehot = F.one_hot(clean, n).permute(0, 3, 1, 2).to(logits.dtype) * valid[:, None]
        probability = logp.exp() * valid[:, None]
        intersection = (probability * onehot).sum((0, 2, 3))
        denominator = (probability + onehot).sum((0, 2, 3))
        dice = 1 - ((2 * intersection + 1e-6) / (denominator + 1e-6)).mean()
        return self.focal_weight * focal + self.dice_weight * dice
