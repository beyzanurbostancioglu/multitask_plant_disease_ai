import torch
import torch.nn as nn
import torch.nn.functional as F


class FocalLoss(nn.Module):
    """Focal loss (gamma=0 ise standart Cross-Entropy). ignore_index=-1 desteği."""
    def __init__(self, gamma=2.0, weight=None, ignore_index=-1, label_smoothing=0.0):
        super().__init__()
        self.gamma, self.ii, self.ls = gamma, ignore_index, label_smoothing
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        mask = y != self.ii
        if mask.sum() == 0:
            return logits.sum() * 0.0
        logits, y = logits[mask], y[mask]
        ce = F.cross_entropy(logits, y, weight=self.weight, reduction="none",
                             label_smoothing=self.ls)
        if self.gamma == 0.0:
            return ce.mean()
        pt = torch.exp(-F.cross_entropy(logits, y, reduction="none"))
        return (((1 - pt) ** self.gamma) * ce).mean()


class CoralLoss(nn.Module):
    """CORAL (Consistent Rank Logits) Ordinal Regression kaybı. K=3 sınıf -> 2 eşik."""
    def __init__(self, num_classes=3, weight=None, ignore_index=-1):
        super().__init__()
        self.num_classes = num_classes
        self.ii = ignore_index
        self.register_buffer("weight", weight if weight is not None else None)

    def forward(self, logits, y):
        mask = y != self.ii
        if mask.sum() == 0:
            return logits.sum() * 0.0
        logits, y = logits[mask], y[mask]

        # Seviye etiketlerini ikili kümülatif hedeflere dönüştür:
        # y=0 -> [0, 0], y=1 -> [1, 0], y=2 -> [1, 1]
        levels = torch.arange(self.num_classes - 1, device=y.device).unsqueeze(0)
        targets = (y.unsqueeze(1) > levels).float()

        bce = F.binary_cross_entropy_with_logits(logits, targets, reduction="none").sum(dim=1)
        if self.weight is not None:
            sample_w = self.weight[y]
            bce = bce * sample_w
        return bce.mean()


def class_weights(labels, n_classes, power=0.5):
    """Ters frekansın kökü (aşırı agresif olmasın diye), ortalama=1 normalize."""
    cnt = torch.bincount(labels[labels >= 0], minlength=n_classes).float().clamp(min=1)
    w = (1.0 / cnt) ** power
    return w / w.mean()