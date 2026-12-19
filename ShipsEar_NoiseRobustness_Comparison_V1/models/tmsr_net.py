from __future__ import annotations
import torch
import torch.nn as nn

class ResidualBlock(nn.Module):
    def __init__(self, cin, cout, stride=(1, 1)):
        super().__init__()
        self.conv1 = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(cout)
        self.act = nn.SiLU(inplace=True)
        self.conv2 = nn.Conv2d(cout, cout, 3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(cout)
        self.skip = (nn.Identity() if (cin == cout and tuple(stride) == (1, 1))
                     else nn.Sequential(nn.Conv2d(cin, cout, 1, stride=stride, bias=False),
                                        nn.BatchNorm2d(cout)))

    def forward(self, x):
        y = self.act(self.bn1(self.conv1(x)))
        y = self.bn2(self.conv2(y))
        return self.act(y + self.skip(x))


class TMSRNet(nn.Module):
    """Same mean+std TMSR architecture used by the ShipsEar source project."""
    def __init__(self, num_classes=5, channels=(20, 32, 48, 80),
                 dropout=0.2, moment_kernel=5, use_std=True):
        super().__init__()
        c1, c2, c3, c4 = map(int, channels)
        self.use_std = bool(use_std)
        self.embedding_dim = c4
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, 3, stride=(2, 2), padding=1, bias=False),
            nn.BatchNorm2d(c1), nn.SiLU(inplace=True))
        self.stage1 = nn.Sequential(ResidualBlock(c1, c1), ResidualBlock(c1, c1))
        self.stage2 = ResidualBlock(c1, c2, stride=(2, 1))
        self.stage3 = ResidualBlock(c2, c3, stride=(2, 2))
        self.stage4 = ResidualBlock(c3, c4, stride=(2, 1))
        k = int(moment_kernel)
        if k % 2 != 1:
            raise ValueError("moment_kernel must be odd")
        self.moment_project = nn.Sequential(
            nn.Conv1d(2*c4, c4, 1, bias=False),
            nn.BatchNorm1d(c4), nn.SiLU(inplace=True),
            nn.Conv1d(c4, c4, k, padding=k//2, groups=c4, bias=False),
            nn.BatchNorm1d(c4), nn.SiLU(inplace=True))
        self.dropout = nn.Dropout(float(dropout))
        self.classifier = nn.Linear(c4, int(num_classes))

    def forward_features(self, x):
        x = self.stem(x)
        x = self.stage1(x)
        x = self.stage2(x)
        x = self.stage3(x)
        return self.stage4(x)

    def moment_tensor(self, x):
        mean = x.mean(dim=-1)
        std = x.std(dim=-1, unbiased=False) if self.use_std else torch.zeros_like(mean)
        return torch.cat([mean, std], dim=1)

    def embedding_from_features(self, feat):
        return self.moment_project(self.moment_tensor(feat)).mean(dim=-1)

    def logits_from_embedding(self, h):
        return self.classifier(self.dropout(h))

    def logits_from_features(self, feat):
        return self.logits_from_embedding(self.embedding_from_features(feat))

    def forward(self, x):
        return self.logits_from_features(self.forward_features(x))


def build_tmsr(model_cfg):
    variant = str(model_cfg.get("variant", "tmsr_meanstd"))
    if variant not in ("tmsr_mean", "tmsr_meanstd"):
        raise ValueError(f"Unsupported TMSR variant: {variant}")
    return TMSRNet(
        num_classes=int(model_cfg["num_classes"]),
        channels=tuple(model_cfg["channels"]),
        dropout=float(model_cfg["dropout"]),
        moment_kernel=int(model_cfg["moment_project_kernel"]),
        use_std=(variant == "tmsr_meanstd"),
    )
