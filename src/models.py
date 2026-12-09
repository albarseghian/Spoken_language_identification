"""Model definitions: traditional ML baselines, 2D-CNN on log-Mel spectrograms and a
bidirectional GRU with temporal attention pooling on MFCC(+delta) sequences."""
from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from sklearn.calibration import CalibratedClassifierCV
from sklearn.ensemble import RandomForestClassifier
from sklearn.preprocessing import StandardScaler
from sklearn.svm import SVC

from src import config as C


# ======================================================================================
# 1) Traditional ML baselines
# ======================================================================================
def build_baselines() -> tuple[StandardScaler, dict]:
    """StandardScaler + RandomForest + RBF-SVM operating on 480-d MFCC summary statistics."""
    return StandardScaler(), {
        "rf": RandomForestClassifier(**C.RF_PARAMS),
        "svm": CalibratedClassifierCV(SVC(**C.SVM_PARAMS), method="sigmoid",
                                      cv=C.SVM_CALIBRATION_CV, ensemble=False),
    }


# ======================================================================================
# Shared building blocks
# ======================================================================================
class FeatureNormalizer(nn.Module):
    """Per-channel standardisation with statistics fitted on the training set.

    Stored as buffers -> saved in the checkpoint and baked into the ONNX graph, so the
    deployed model consumes raw log-Mel / MFCC features.
    """

    def __init__(self, num_channels: int, utterance_cmn: bool = False):
        super().__init__()
        self.utterance_cmn = utterance_cmn
        self.register_buffer("mean", torch.zeros(num_channels))
        self.register_buffer("std", torch.ones(num_channels))

    def set_stats(self, mean: np.ndarray, std: np.ndarray) -> None:
        self.mean.copy_(torch.as_tensor(mean, dtype=torch.float32))
        self.std.copy_(torch.as_tensor(std, dtype=torch.float32))

    def forward(self, x: torch.Tensor) -> torch.Tensor:  # x: (B, C, T)
        x = (x - self.mean[None, :, None]) / self.std[None, :, None]
        if self.utterance_cmn:  # per-utterance mean normalisation (removes channel offset)
            x = x - x.mean(dim=-1, keepdim=True)
        return x


class SpecAugment(nn.Module):
    """SpecAugment (Park et al., 2019): random frequency and time masking, train-time only.

    Masks are drawn independently per example. Input: (B, F, T) normalised features;
    masked regions are set to 0 (= the training mean after normalisation).
    """

    def __init__(self, freq_mask_param: int = 10, time_mask_param: int = 24,
                 num_freq_masks: int = 2, num_time_masks: int = 2):
        super().__init__()
        self.F, self.T = freq_mask_param, time_mask_param
        self.nF, self.nT = num_freq_masks, num_time_masks

    @staticmethod
    def _mask(x: torch.Tensor, param: int, n_masks: int, dim: int) -> torch.Tensor:
        if param <= 0 or n_masks <= 0:
            return x
        B, size = x.shape[0], x.shape[dim]
        pos = torch.arange(size, device=x.device)[None, :]           # (1, size)
        keep = torch.ones(B, size, dtype=torch.bool, device=x.device)
        for _ in range(n_masks):
            width = torch.randint(0, param + 1, (B, 1), device=x.device)
            start = (torch.rand(B, 1, device=x.device) * (size - width).clamp(min=1)).long()
            keep &= ~((pos >= start) & (pos < start + width))
        shape = [B, 1, 1]
        shape[dim] = size
        return x * keep.view(*shape).to(x.dtype)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if not self.training:
            return x
        x = self._mask(x, self.F, self.nF, dim=1)
        return self._mask(x, self.T, self.nT, dim=2)


# ======================================================================================
# 2) Option A - 2D CNN on log-Mel spectrograms
# ======================================================================================
class ConvBlock(nn.Sequential):
    def __init__(self, c_in: int, c_out: int, dropout2d: float):
        super().__init__(
            nn.Conv2d(c_in, c_out, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(c_out),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Dropout2d(dropout2d),
        )


class LanguageCNN(nn.Module):
    """4 x [Conv2d-BN-ReLU-MaxPool-Dropout2d] -> global average pooling -> MLP head.

    Input: raw log-Mel spectrogram (B, n_mels, T) or (B, 1, n_mels, T). Output: logits.
    """

    def __init__(self, n_mels: int = C.N_MELS, num_classes: int = C.NUM_CLASSES,
                 channels=(32, 64, 128, 256), dropout2d: float = 0.15, fc_hidden: int = 128,
                 dropout: float = 0.4, spec_augment: bool = True, freq_mask_param: int = 10,
                 time_mask_param: int = 24, num_freq_masks: int = 2, num_time_masks: int = 2,
                 utterance_cmn: bool = False):
        super().__init__()
        self.normalizer = FeatureNormalizer(n_mels, utterance_cmn)
        self.spec_augment = (SpecAugment(freq_mask_param, time_mask_param, num_freq_masks,
                                         num_time_masks) if spec_augment else nn.Identity())
        blocks, c_in = [], 1
        for c_out in channels:
            blocks.append(ConvBlock(c_in, c_out, dropout2d))
            c_in = c_out
        self.features = nn.Sequential(*blocks)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c_in, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if x.dim() == 4:
            x = x.squeeze(1)
        x = self.spec_augment(self.normalizer(x))
        x = self.features(x.unsqueeze(1))
        return self.classifier(self.pool(x))


# ======================================================================================
# 3) Option B - BiGRU with temporal attention pooling on MFCC + deltas
# ======================================================================================
class AttentionPooling(nn.Module):
    """Additive (Bahdanau-style) attention over time: sum_t softmax(v^T tanh(W h_t)) h_t."""

    def __init__(self, in_dim: int, attn_dim: int = 128):
        super().__init__()
        self.proj = nn.Linear(in_dim, attn_dim)
        self.score = nn.Linear(attn_dim, 1, bias=False)

    def forward(self, h: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:  # h: (B, T, D)
        weights = torch.softmax(self.score(torch.tanh(self.proj(h))).squeeze(-1), dim=1)
        return torch.bmm(weights.unsqueeze(1), h).squeeze(1), weights


class LanguageBiGRU(nn.Module):
    """2-layer bidirectional GRU + attention pooling + MLP head.

    Input: raw MFCC/delta/delta-delta sequence (B, 120, T). Output: logits.
    """

    def __init__(self, input_dim: int = C.MFCC_FEATURE_DIM, num_classes: int = C.NUM_CLASSES,
                 hidden_size: int = 128, num_layers: int = 2, rnn_dropout: float = 0.3,
                 attn_dim: int = 128, fc_hidden: int = 128, dropout: float = 0.4,
                 time_mask_param: int = 20, num_time_masks: int = 2,
                 utterance_cmn: bool = False):
        super().__init__()
        self.normalizer = FeatureNormalizer(input_dim, utterance_cmn)
        self.augment = SpecAugment(0, time_mask_param, 0, num_time_masks)
        self.gru = nn.GRU(input_dim, hidden_size, num_layers=num_layers, batch_first=True,
                          bidirectional=True, dropout=rnn_dropout if num_layers > 1 else 0.0)
        self.attention = AttentionPooling(2 * hidden_size, attn_dim)
        self.classifier = nn.Sequential(
            nn.LayerNorm(2 * hidden_size),
            nn.Linear(2 * hidden_size, fc_hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(dropout),
            nn.Linear(fc_hidden, num_classes),
        )
        self.last_attention: torch.Tensor | None = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.augment(self.normalizer(x))      # (B, D, T)
        h, _ = self.gru(x.transpose(1, 2))         # (B, T, 2H)
        pooled, weights = self.attention(h)
        self.last_attention = weights.detach()
        return self.classifier(pooled)


# ======================================================================================
# Registry helpers (used for checkpoint (re)construction)
# ======================================================================================
MODEL_REGISTRY = {"cnn": (LanguageCNN, "logmel"), "bigru": (LanguageBiGRU, "mfcc")}


def build_model(name: str, **overrides) -> nn.Module:
    cls, _ = MODEL_REGISTRY[name]
    cfg = dict(C.CNN_CONFIG if name == "cnn" else C.BIGRU_CONFIG) | overrides
    return cls(**cfg)


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)

