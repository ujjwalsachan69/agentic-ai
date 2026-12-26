"""Responsibility-specific learnable fusion for individual functions."""

import torch
from torch import nn


class ResponsibilityFusion(nn.Module):
    """One independently learned feature gate for every responsibility head."""

    def __init__(self, function, feature_names, responsibilities):
        super().__init__()
        if function not in {"F3", "F4", "F5", "F6"}:
            raise ValueError("responsibility fusion is defined for F3-F6")
        if not feature_names or len(set(feature_names)) != len(feature_names):
            raise ValueError("feature_names must be nonempty and unique")
        if not responsibilities or len(set(responsibilities)) != len(responsibilities):
            raise ValueError("responsibilities must be nonempty and unique")
        self.function = function
        self.feature_names = tuple(feature_names)
        self.responsibilities = tuple(responsibilities)
        self.logits = nn.Parameter(torch.zeros(len(responsibilities), len(feature_names)))

    def forward(self, values):
        if values.ndim != 2 or values.shape[1] != len(self.feature_names):
            raise ValueError("input does not match responsibility feature contract")
        weights = torch.softmax(self.logits, dim=1) * len(self.feature_names)
        return values[:, None, :] * weights[None, :, :]

    def regularization(self):
        weights = torch.softmax(self.logits, dim=1)
        uniform = torch.full_like(weights, 1.0 / len(self.feature_names))
        return torch.sum(weights * torch.log((weights / uniform).clamp_min(1e-12)), dim=1).mean()
