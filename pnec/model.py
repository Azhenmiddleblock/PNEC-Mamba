import math
from collections import OrderedDict

import torch
from torch import nn
from torch.nn import functional as F
from mamba_ssm import Mamba


class SpectralDifferenceMambaBlock(nn.Module):
    def __init__(self, channels, group_num=4):
        super().__init__()
        self.mamba = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)
        self.gating_linear = nn.Linear(channels, channels)
        self.act_sigmoid = nn.Sigmoid()
        self.proj = nn.Sequential(nn.GroupNorm(group_num, channels), nn.SiLU())
        self.alpha = nn.Parameter(torch.tensor(0.50))

    def forward(self, x):
        spatial = x.permute(0, 2, 3, 1).contiguous()
        batch, height, width, channels = spatial.shape
        spectra = spatial.view(-1, channels).unsqueeze(1)
        smooth = F.avg_pool1d(
            spectra, kernel_size=5, stride=1, padding=2, count_include_pad=False
        )
        sequence = (spectra - self.alpha * smooth).view(1, -1, channels)
        output = self.mamba(sequence)
        gate = self.act_sigmoid(self.gating_linear(sequence))
        output = (output * gate).view(batch, height, width, channels)
        output = output.permute(0, 3, 1, 2).contiguous()
        return self.proj(output) + x


class SpatialContextMambaBlock(nn.Module):
    def __init__(self, channels, group_num=4):
        super().__init__()
        self.mamba = Mamba(d_model=channels, d_state=16, d_conv=4, expand=2)
        self.gating_linear = nn.Linear(channels, channels)
        self.act_sigmoid = nn.Sigmoid()
        self.proj = nn.Sequential(nn.GroupNorm(group_num, channels), nn.SiLU())

    def forward(self, x):
        spatial = x.permute(0, 2, 3, 1).contiguous()
        batch, height, width, channels = spatial.shape
        sequence = spatial.view(1, -1, channels)
        output = self.mamba(sequence)
        gate = self.act_sigmoid(self.gating_linear(sequence))
        output = (output * gate).view(batch, height, width, channels)
        output = output.permute(0, 3, 1, 2).contiguous()
        return self.proj(output) + x


class DualBranchStateMixer(nn.Module):
    def __init__(self, channels, group_num=4):
        super().__init__()
        self.weights = nn.Parameter(torch.ones(2) / 2)
        self.softmax = nn.Softmax(dim=0)
        self.spa_mamba = SpatialContextMambaBlock(channels, group_num)
        self.diff_mamba = SpectralDifferenceMambaBlock(channels, group_num)

    def forward(self, x):
        return self.spa_mamba(x), self.diff_mamba(x)


class PrototypeBank(nn.Module):
    def __init__(self, num_classes, feat_dim, momentum=0.9, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.momentum = momentum
        self.eps = eps
        self.register_buffer("prototypes", torch.zeros(num_classes, feat_dim))
        self.register_buffer("initialized", torch.zeros(num_classes, dtype=torch.bool))

    @torch.no_grad()
    def update(self, features, labels):
        if labels is None:
            return
        if labels.dim() == 2:
            labels = labels.unsqueeze(0)
        labels = labels.long()
        batch, _, feat_h, feat_w = features.shape
        _, label_h, label_w = labels.shape
        for b in range(batch):
            positions = torch.nonzero(labels[b] >= 0, as_tuple=False)
            if positions.numel() == 0:
                continue
            y, x = positions[:, 0], positions[:, 1]
            fy = torch.clamp((y.float() * feat_h / label_h).long(), 0, feat_h - 1)
            fx = torch.clamp((x.float() * feat_w / label_w).long(), 0, feat_w - 1)
            sampled = features[b, :, fy, fx].transpose(0, 1).contiguous()
            targets = labels[b, y, x]
            for class_id in range(self.num_classes):
                mask = targets == class_id
                if not torch.any(mask):
                    continue
                prototype = F.normalize(sampled[mask].mean(dim=0), dim=0, eps=self.eps)
                if not self.initialized[class_id]:
                    self.prototypes[class_id].copy_(prototype)
                    self.initialized[class_id] = True
                else:
                    updated = (
                        self.momentum * self.prototypes[class_id]
                        + (1 - self.momentum) * prototype
                    )
                    self.prototypes[class_id].copy_(
                        F.normalize(updated, dim=0, eps=self.eps)
                    )

    def similarity(self, features, logit_scale):
        features = F.normalize(features, dim=1, eps=self.eps)
        prototypes = F.normalize(self.prototypes, dim=1, eps=self.eps)
        return torch.einsum("bchw,kc->bkhw", features, prototypes) * logit_scale


class EvidenceHead(nn.Module):
    def __init__(self, channels, group_num=4):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(channels * 4, channels, kernel_size=1),
            nn.GroupNorm(group_num, channels),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x):
        return self.net(x)


class PositiveNegativeEvidenceCalibration(nn.Module):
    def __init__(self, channels, num_classes, gate_floor, group_num=4, eps=1e-6):
        super().__init__()
        self.num_classes = num_classes
        self.eps = eps
        self.gate_floor = gate_floor
        self.logit_scale = nn.Parameter(torch.tensor(math.log(10.0)))
        self.pos_scale = nn.Parameter(torch.tensor(math.log(math.exp(0.05) - 1.0)))
        self.neg_scale = nn.Parameter(torch.tensor(math.log(math.exp(0.02) - 1.0)))
        self.gate_proj = nn.Conv2d(3, 1, kernel_size=1)
        nn.init.constant_(self.gate_proj.weight, 1.0)
        nn.init.constant_(self.gate_proj.bias, -2.0)
        self.pos_head = EvidenceHead(channels, group_num)
        self.neg_head = EvidenceHead(channels, group_num)

    def _entropy_uncertainty(self, logits):
        probability = F.softmax(logits, dim=1)
        entropy = -(probability * torch.log(probability.clamp_min(self.eps))).sum(
            dim=1, keepdim=True
        )
        return (entropy / math.log(self.num_classes)).clamp(0, 1)

    def _branch_uncertainty(self, logits_spa, logits_diff):
        spatial = F.softmax(logits_spa, dim=1)
        spectral = F.softmax(logits_diff, dim=1)
        mean = 0.5 * (spatial + spectral)
        kl_spa = (
            spatial * (torch.log(spatial.clamp_min(self.eps)) - torch.log(mean.clamp_min(self.eps)))
        ).sum(dim=1, keepdim=True)
        kl_diff = (
            spectral * (torch.log(spectral.clamp_min(self.eps)) - torch.log(mean.clamp_min(self.eps)))
        ).sum(dim=1, keepdim=True)
        return (0.5 * (kl_spa + kl_diff) / math.log(2.0)).clamp(0, 1)

    def forward(
        self, f_base, f_spa, f_diff, logits_raw, logits_spa, logits_diff,
        prototypes, proto_logits, calibration_strength=1.0, gt_labels=None
    ):
        probability = F.softmax(proto_logits, dim=1)
        prototypes = F.normalize(prototypes, dim=1, eps=self.eps)
        indices = torch.argmax(probability, dim=1, keepdim=True)
        positive = torch.zeros_like(probability).scatter_(1, indices, 1.0)
        if gt_labels is not None:
            valid = (gt_labels >= 0) & (gt_labels < self.num_classes)
            if torch.any(valid):
                indices = gt_labels.clamp(0, self.num_classes - 1).unsqueeze(1)
                target = torch.zeros_like(probability).scatter_(1, indices, 1.0)
                positive = torch.where(valid.unsqueeze(1), target, positive)
        candidates = probability.masked_fill(positive.bool(), -1.0)
        values, indices = torch.topk(candidates, k=min(3, self.num_classes - 1), dim=1)
        negative = torch.zeros_like(probability).scatter_(1, indices, values.clamp_min(0.0))
        negative = negative / negative.sum(dim=1, keepdim=True).clamp_min(self.eps)
        positive_context = torch.einsum("bkhw,kc->bchw", positive, prototypes)
        negative_context = torch.einsum("bkhw,kc->bchw", negative, prototypes)
        positive_evidence = self.pos_head(torch.cat([f_base, f_spa, f_diff, positive_context], dim=1))
        negative_evidence = self.neg_head(torch.cat([f_base, f_spa, f_diff, negative_context], dim=1))
        entropy = self._entropy_uncertainty(logits_raw)
        disagreement = self._branch_uncertainty(logits_spa, logits_diff)
        top_two = torch.topk(probability, k=2, dim=1).values
        margin = (1.0 - (top_two[:, 0:1] - top_two[:, 1:2])).clamp(0, 1)
        uncertainty = torch.sigmoid(self.gate_proj(torch.cat([entropy, disagreement, margin], dim=1)))
        gate = uncertainty.clamp(0.0, 1.0)
        floor = min(max(float(self.gate_floor), 0.0), 1.0)
        if floor > 0.0:
            gate = floor + (1.0 - floor) * gate
        gate = gate.clamp(0.0, 1.0)
        positive_gain = F.softplus(self.pos_scale).clamp(max=1.0)
        negative_gain = F.softplus(self.neg_scale).clamp(max=1.0)
        correction = positive_gain * positive_evidence - negative_gain * negative_evidence
        calibrated = f_base + calibration_strength * gate * correction
        return calibrated, {
            "uncertainty": uncertainty,
            "calibration_gate": gate,
            "proto_logits": proto_logits,
        }


class PNECMamba(nn.Module):
    def __init__(self, in_channels, num_classes, hidden_dim=128, use_gt_evidence=False, gate_floor=0.5):
        super().__init__()
        self.num_classes = num_classes
        self.use_gt_evidence = use_gt_evidence
        self.patch_embedding = nn.Sequential(
            nn.Conv2d(in_channels, hidden_dim, kernel_size=1),
            nn.GroupNorm(4, hidden_dim),
            nn.SiLU(),
        )
        self.downsample = nn.Sequential(
            nn.Conv2d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.MaxPool2d(kernel_size=2),
            nn.GELU(),
        )
        self.pool = nn.AvgPool2d(kernel_size=2, stride=2, padding=0)
        self.dual_mamba = DualBranchStateMixer(hidden_dim)
        self.cls_head = self._classification_head(hidden_dim, num_classes)
        self.branch_head_spa = self._classification_head(hidden_dim, num_classes)
        self.branch_head_diff = self._classification_head(hidden_dim, num_classes)
        self.prototype_bank = PrototypeBank(num_classes, hidden_dim)
        self.evidence_calibrator = PositiveNegativeEvidenceCalibration(hidden_dim, num_classes, gate_floor)

    @staticmethod
    def _classification_head(channels, num_classes):
        return nn.Sequential(
            nn.Conv2d(channels, 128, kernel_size=1),
            nn.GroupNorm(4, 128),
            nn.SiLU(),
            nn.Conv2d(128, num_classes, kernel_size=1),
        )

    @staticmethod
    def _labels_to_feature_grid(labels, feat_h, feat_w):
        if labels is None:
            return None
        if labels.dim() == 2:
            labels = labels.unsqueeze(0)
        labels = labels.long()
        batch, label_h, label_w = labels.shape
        feature_labels = labels.new_full((batch, feat_h, feat_w), -1)
        for b in range(batch):
            positions = torch.nonzero(labels[b] >= 0, as_tuple=False)
            if positions.numel() == 0:
                continue
            y, x = positions[:, 0], positions[:, 1]
            fy = torch.clamp((y.float() * feat_h / label_h).long(), 0, feat_h - 1)
            fx = torch.clamp((x.float() * feat_w / label_w).long(), 0, feat_w - 1)
            feature_labels[b, fy, fx] = labels[b, y, x]
        return feature_labels

    def load_state_dict(self, state_dict, strict=True):
        unused = {
            "spectral_logit_scale",
            "spectral_prototype_bank.prototypes",
            "spectral_prototype_bank.initialized",
            "evidence_calibrator.unc_weights",
        }
        filtered = OrderedDict((key, value) for key, value in state_dict.items() if key not in unused)
        if hasattr(state_dict, "_metadata"):
            filtered._metadata = state_dict._metadata.copy()
        return super().load_state_dict(filtered, strict=strict)

    def forward(self, x, labels=None, return_aux=False, calibration_strength=1.0, update_prototype=True):
        x = self.pool(self.downsample(self.patch_embedding(x)))
        f_spa, f_diff = self.dual_mamba(x)
        logits_spa = self.branch_head_spa(f_spa)
        logits_diff = self.branch_head_diff(f_diff)
        weights = self.dual_mamba.softmax(self.dual_mamba.weights)
        f_base = f_spa * weights[0] + f_diff * weights[1]
        f_base = f_base + x
        logits_raw = self.cls_head(f_base)
        if labels is not None and self.training and update_prototype:
            self.prototype_bank.update(f_base.detach(), labels)
        scale = self.evidence_calibrator.logit_scale.exp().clamp(max=100.0)
        proto_logits = self.prototype_bank.similarity(f_base, scale)
        targets = None
        if self.training and self.use_gt_evidence:
            targets = self._labels_to_feature_grid(labels, f_base.shape[2], f_base.shape[3])
        f_cal, aux = self.evidence_calibrator(
            f_base, f_spa, f_diff, logits_raw, logits_spa, logits_diff,
            self.prototype_bank.prototypes, proto_logits, calibration_strength, targets
        )
        logits = self.cls_head(f_cal)
        if return_aux:
            aux.update({
                "logits_raw": logits_raw,
                "logits_spa": logits_spa,
                "logits_diff": logits_diff,
                "logits_final": logits,
            })
            return logits, aux
        return logits
