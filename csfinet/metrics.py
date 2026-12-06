import torch


class Confusion:
    def __init__(self, classes, ignore=255):
        self.classes, self.ignore = classes, ignore
        self.matrix = torch.zeros(classes, classes, dtype=torch.int64)

    def update(self, prediction, target):
        p, t = prediction.detach().cpu().reshape(-1), target.detach().cpu().reshape(-1)
        valid = (t != self.ignore) & (t >= 0) & (t < self.classes)
        self.matrix += torch.bincount(self.classes * t[valid] + p[valid], minlength=self.classes**2).reshape(self.classes, self.classes)

    def compute(self):
        m = self.matrix.double()
        tp, gt, pred = m.diag(), m.sum(1), m.sum(0)
        union = gt + pred - tp
        def ratio(a, b):
            return torch.where(b > 0, a / b.clamp_min(1), torch.nan)
        def mean(x):
            return float(x.nanmean()) if torch.isfinite(x).any() else None
        iou, recall, f1 = ratio(tp, union), ratio(tp, gt), ratio(2 * tp, gt + pred)
        return {"PA": float(tp.sum() / gt.sum()) if gt.sum() else None,
                "mPA": mean(recall), "macro_F1": mean(f1), "mIoU": mean(iou),
                "class_IoU": [float(v) if torch.isfinite(v) else None for v in iou],
                "confusion": self.matrix.tolist()}
