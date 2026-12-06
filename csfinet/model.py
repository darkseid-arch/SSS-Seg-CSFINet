"""Cross-Scale Feature Interaction Network for side-scan sonar segmentation."""
import math
import torch
from torch import nn
from torch.nn import functional as F


def resize(x, size):
    return F.interpolate(x, size=size, mode="bilinear", align_corners=False)


class Conv(nn.Sequential):
    def __init__(self, a, b, k=3):
        super().__init__(nn.Conv2d(a, b, k, padding=k // 2, bias=False), nn.BatchNorm2d(b), nn.ReLU())


class LayerNorm2d(nn.Module):
    def __init__(self, c):
        super().__init__()
        self.norm = nn.LayerNorm(c)

    def forward(self, x):
        return self.norm(x.permute(0, 2, 3, 1)).permute(0, 3, 1, 2).contiguous()


class VGGEncoder(nn.Module):
    def __init__(self, base=64):
        super().__init__()
        self.stages = nn.ModuleList()
        previous = 3
        self.channels = [base, base * 2, base * 4, base * 8, base * 8]
        for c, depth in zip(self.channels, (2, 2, 3, 3, 3)):
            layers = []
            for _ in range(depth):
                layers.extend((nn.Conv2d(previous, c, 3, padding=1), nn.ReLU()))
                previous = c
            self.stages.append(nn.Sequential(*layers))

    def forward(self, x):
        result = []
        for stage in self.stages:
            x = F.max_pool2d(stage(x), 2)
            result.append(x)
        return result

    def load_vgg16(self, path):
        """Load a local torchvision-style VGG16 state dict without torchvision."""
        state = torch.load(path, map_location="cpu", weights_only=True)
        state = state.get("state_dict", state)
        indices = (0, 2, 5, 7, 10, 12, 14, 17, 19, 21, 24, 26, 28)
        convs = [m for m in self.modules() if isinstance(m, nn.Conv2d)]
        assignments = []
        for conv, index in zip(convs, indices):
            weight, bias = state[f"features.{index}.weight"], state[f"features.{index}.bias"]
            if conv.weight.shape != weight.shape or conv.bias.shape != bias.shape:
                raise ValueError("VGG16 weights require base=64 and matching RGB channels")
            assignments.append((conv, weight, bias))
        with torch.no_grad():
            for conv, weight, bias in assignments:
                conv.weight.copy_(weight)
                conv.bias.copy_(bias)


class CFSM(nn.Module):
    """Five-scale detail/semantic selection with Boolean forward gates."""
    def __init__(self, channels, c, threshold_rate=0.05):
        super().__init__()
        self.detail_semantic = nn.ModuleList(nn.Sequential(Conv(a, c, 1), Conv(c, c)) for a in channels)
        self.attention = nn.ModuleList(nn.Sequential(Conv(a, c, 1), nn.Conv2d(c, c, 3, padding=1)) for a in channels)
        self.fusion = nn.ModuleList(Conv(2 * c, c, 1) for _ in channels)
        self.threshold_rate = threshold_rate
        self.register_buffer("threshold", torch.tensor(0.5))
        self.register_buffer("loss_ema", torch.tensor(float('nan')))

    @torch.no_grad()
    def update_threshold(self, loss):
        value = torch.as_tensor(loss, device=self.threshold.device).detach()
        if not torch.isfinite(value):
            raise ValueError("Threshold update requires a finite loss")
        if torch.isnan(self.loss_ema):
            self.loss_ema.copy_(value)
            return
        improvement = (self.loss_ema - value) / self.loss_ema.abs().clamp_min(1e-6)
        target = (0.5 + self.threshold_rate * improvement.tanh()).clamp(0.1, 0.9)
        self.threshold.lerp_(target, 0.1)
        self.loss_ema.lerp_(value, 0.1)

    def gate(self, attention):
        hard = (attention >= self.threshold).to(attention.dtype)
        # Straight-through gradient preserves the Boolean forward rule.
        return hard + attention - attention.detach() if self.training else hard

    def forward(self, features):
        selected = [head(x) * self.gate(att(x).sigmoid()) for x, head, att in zip(features, self.detail_semantic, self.attention)]
        result = []
        for x, fuse in zip(features, self.fusion):
            size = x.shape[-2:]
            detail = sum(resize(f, size) for f in selected[:3])
            semantic = sum(resize(f, size) for f in selected[3:])
            result.append(fuse(torch.cat((detail, semantic), 1)))
        return result


class MSAM(nn.Module):
    """Group channel fusion, group spatial attention and residual sum."""
    def __init__(self, c, reduction=16):
        super().__init__()
        self.c = c
        self.align = nn.ModuleList(nn.Conv2d(c, c, 1) for _ in range(5))
        self.mlp = nn.Sequential(nn.Linear(5 * c, max(8, 5 * c // reduction)), nn.ReLU(), nn.Linear(max(8, 5 * c // reduction), 5 * c))
        self.alpha = nn.Parameter(torch.zeros(5, c))
        self.spatial = nn.Sequential(nn.Conv2d(5 * c, c, 3, padding=1), nn.ReLU(), nn.Conv2d(c, 5, 1), nn.Sigmoid())
        self.out = Conv(5 * c, c, 1)

    def forward(self, features, size):
        x = torch.cat([resize(layer(f), size) for layer, f in zip(self.align, features)], 1)
        b, _, h, w = x.shape
        omega = self.mlp(x.mean((2, 3))).reshape(b, 5, self.c)
        grouped = (omega * self.alpha.softmax(-1)).sum(-1, keepdim=True).sigmoid()
        channel = (x.reshape(b, 5, self.c, h, w) * grouped[..., None, None]).reshape_as(x)
        spatial = self.spatial(channel)[:, :, None]
        spatial = (channel.reshape(b, 5, self.c, h, w) * spatial).reshape_as(x)
        return self.out(x + channel + spatial)


class SimpleGate(nn.Module):
    def forward(self, x):
        a, b = x.chunk(2, dim=1)
        return a * b


class NAFBlock(nn.Module):
    def __init__(self, c, dropout=0.1):
        super().__init__()
        self.norm1, self.norm2 = LayerNorm2d(c), LayerNorm2d(c)
        self.mbconv = nn.Sequential(nn.Conv2d(c, 2 * c, 1), nn.Conv2d(2 * c, 2 * c, 3, padding=1, groups=2 * c),
                                    SimpleGate(), nn.Dropout(dropout), nn.Conv2d(c, c, 1))
        self.ffn = nn.Sequential(nn.Conv2d(c, 2 * c, 1), SimpleGate(), nn.Dropout(dropout), nn.Conv2d(c, c, 1))

    def forward(self, x):
        x = x + self.mbconv(self.norm1(x))
        return x + self.ffn(self.norm2(x))


class GIMM(nn.Module):
    def __init__(self, c, dropout=0.1):
        super().__init__()
        self.naf, self.norm = NAFBlock(c, dropout), LayerNorm2d(c)
        self.qkv = nn.Sequential(nn.Conv2d(c, 3 * c, 1), nn.Conv2d(3 * c, 3 * c, 3, padding=1, groups=3))
        self.log_scale = nn.Parameter(torch.tensor(math.log(math.sqrt(c))))
        self.project = nn.Conv2d(c, c, 1)

    def forward(self, x):
        y = self.norm(self.naf(x))
        q, k, v = [t.flatten(2) for t in self.qkv(y).chunk(3, dim=1)]
        # CxC transposed attention; spatial mean stabilizes varying input sizes.
        relation = F.relu((k @ q.transpose(1, 2)) / (q.shape[-1] * self.log_scale.exp().clamp_min(1e-4)))
        context = (v.transpose(1, 2) @ relation).transpose(1, 2).reshape_as(y)
        return y + self.project(context)


class BFFM(nn.Module):
    """Spatial main tokens plus four pooled supplement tokens."""
    def __init__(self, c, heads=4, window=32, dropout=0.1):
        super().__init__()
        self.window = window
        self.transformer = nn.TransformerEncoderLayer(c, heads, dim_feedforward=4 * c, dropout=dropout,
                                                       activation="gelu", batch_first=True, norm_first=True)

    def forward(self, main, supplements):
        b, c, h, w = main.shape
        if len(supplements) != 4:
            raise ValueError("BFFM requires four supplement branches")
        context = torch.stack([f.mean((2, 3)) for f in supplements], dim=1)
        window = self.window
        if not window or (h <= window and w <= window):
            tokens = main.flatten(2).transpose(1, 2)
            output = self.transformer(torch.cat((context, tokens), dim=1))[:, 4:]
            return output.transpose(1, 2).reshape_as(main)
        hp, wp = math.ceil(h / window) * window, math.ceil(w / window) * window
        x = F.pad(main, (0, wp - w, 0, hp - h))
        ny, nx = hp // window, wp // window
        tokens = x.reshape(b, c, ny, window, nx, window).permute(0, 2, 4, 3, 5, 1).reshape(b * ny * nx, window ** 2, c)
        context = context[:, None].expand(-1, ny * nx, -1, -1).reshape(b * ny * nx, 4, c)
        valid = main.new_ones((b, 1, h, w))
        valid = F.pad(valid, (0, wp - w, 0, hp - h))
        valid = valid.reshape(b, 1, ny, window, nx, window).permute(0, 2, 4, 3, 5, 1).reshape(b * ny * nx, window ** 2)
        mask = torch.cat((torch.zeros((valid.shape[0], 4), device=valid.device, dtype=torch.bool), valid == 0), dim=1)
        output = self.transformer(torch.cat((context, tokens), dim=1), src_key_padding_mask=mask)[:, 4:]
        return output.reshape(b, ny, nx, window, window, c).permute(0, 5, 1, 3, 2, 4).reshape(b, c, hp, wp)[:, :, :h, :w]


class CSFINet(nn.Module):
    def __init__(self, num_classes=5, base=64, channels=64, fusion_window=32, dropout=0.1,
                 threshold_rate=0.05, selection=True, multiscale=True, global_modeling=True, branch_fusion=True):
        super().__init__()
        if num_classes < 2 or base < 8 or channels < 8 or channels % 4 or fusion_window < 0:
            raise ValueError("Require classes>=2, base>=8, channels>=8 divisible by 4, fusion_window>=0")
        if not 0 <= dropout < 1 or not 0 <= threshold_rate <= 1:
            raise ValueError("Invalid dropout or threshold rate")
        self.config = dict(num_classes=num_classes, base=base, channels=channels, fusion_window=fusion_window,
                           dropout=dropout, threshold_rate=threshold_rate, selection=selection, multiscale=multiscale,
                           global_modeling=global_modeling, branch_fusion=branch_fusion)
        self.encoder = VGGEncoder(base)
        self.cfsm = CFSM(self.encoder.channels, channels, threshold_rate) if selection else None
        self.projections = nn.ModuleList(nn.Conv2d(a, channels, 1) for a in self.encoder.channels) if not selection else None
        self.msam = nn.ModuleList(MSAM(channels) for _ in range(5)) if multiscale else None
        self.gimm = nn.ModuleList(GIMM(channels, dropout) for _ in range(5)) if global_modeling else None
        self.bffm = nn.ModuleList(BFFM(channels, 4, fusion_window, dropout) for _ in range(5)) if branch_fusion else None
        self.decoder = nn.ModuleList(nn.Sequential(Conv(channels * 2, channels), Conv(channels, channels)) for _ in range(4))
        self.classifier = nn.Conv2d(channels, num_classes, 1)
        self.apply(self.initialize)

    @staticmethod
    def initialize(module):
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, nonlinearity="relu")
            if module.bias is not None:
                nn.init.zeros_(module.bias)

    def forward(self, image):
        if image.shape[1] != 3 or min(image.shape[-2:]) < 32:
            raise ValueError("Expected RGB input with height and width >=32")
        features = self.encoder(image)
        selected = self.cfsm(features) if self.cfsm is not None else [p(f) for p, f in zip(self.projections, features)]
        attended = [m(selected, f.shape[-2:]) for m, f in zip(self.msam, selected)] if self.msam is not None else selected
        global_features = [m(f) for m, f in zip(self.gimm, attended)] if self.gimm is not None else attended
        fused = [m(f, [g for j, g in enumerate(global_features) if j != i]) for i, (m, f) in enumerate(zip(self.bffm, global_features))] if self.bffm is not None else global_features
        decoded = fused[-1]
        for i in range(3, -1, -1):
            decoded = self.decoder[i](torch.cat((fused[i], resize(decoded, fused[i].shape[-2:])), dim=1))
        return {"logits": resize(self.classifier(decoded), image.shape[-2:])}

    def update_threshold(self, loss):
        if self.cfsm is not None:
            self.cfsm.update_threshold(loss)
