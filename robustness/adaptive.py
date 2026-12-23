"""Adaptive attacks against the layered defenses (Phase 5).

Non-adaptive evaluation generates attacks against the raw classifier and
then squeezes / detects them. An adaptive attacker knows the defenses and
optimises through them:

* :func:`bpda_pgd_attack` — Backward Pass Differentiable Approximation
  through a non-differentiable FeatureSqueezer. The squeezer is treated as
  the identity in the backward pass (straight-through estimator):
  ``x_sq = x + (squeeze(x) - x).detach()`` and the model is evaluated on
  ``x_sq``. The attacker therefore optimises the loss of the *defended*
  pipeline, not of the bare model.
* :func:`detector_aware_pgd_attack` — PGD whose objective trades off
  misclassification against the Mahalanobis detector: maximise the
  classification loss while minimising a differentiable surrogate of the
  detector score (penultimate + input Mahalanobis distances and predictive
  entropy, standardised with the detector's own calibration statistics).
  The goal is a sample that is both misclassified *and* accepted.

Both attacks are multi-restart, domain-masked (immutable features locked),
and bounded by the same [x_min, x_max] projection as the plain PGD.
"""

from __future__ import annotations

from typing import Optional, Union

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from defenses.hardening import FeatureSqueezer, MahalanobisOODDetector
from robustness.gradient_eval import project_domain_perturbation


def _prepare(x, mask, xmin, xmax):
    dev = x.device
    mask_t = torch.as_tensor(mask, dtype=x.dtype, device=dev).view(1, -1)
    xmin_t = torch.as_tensor(xmin, dtype=x.dtype, device=dev).view(1, -1)
    xmax_t = torch.as_tensor(xmax, dtype=x.dtype, device=dev).view(1, -1)
    return mask_t, xmin_t, xmax_t, (mask_t.squeeze(0) == 0.0)


def bpda_pgd_attack(
    model: nn.Module,
    squeezer: FeatureSqueezer,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    mutability_mask,
    x_min=0.0,
    x_max=1.0,
    steps: int = 20,
    alpha: Optional[float] = None,
    restarts: int = 3,
    seed: Optional[int] = None,
    criterion: Optional[nn.Module] = None,
) -> torch.Tensor:
    """PGD through feature squeezing via BPDA (straight-through estimator)."""
    if eps < 0 or steps < 1 or restarts < 1:
        raise ValueError("eps >= 0, steps >= 1 and restarts >= 1 required.")
    mask_t, xmin_t, xmax_t, imm = _prepare(x, mutability_mask, x_min, x_max)
    x_orig = x.detach()
    if eps == 0.0:
        return x_orig.clone()
    step_size = float(alpha) if alpha is not None else max(eps / 4.0, 2.5 * eps / steps)
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss()
    per_sample = nn.CrossEntropyLoss(reduction="none")
    gen = torch.Generator(device=x.device)
    if seed is not None:
        gen.manual_seed(int(seed))

    was_training = model.training
    model.eval()
    best_adv, best_loss = x_orig.clone(), torch.full(
        (x_orig.shape[0],), -float("inf"), device=x.device, dtype=x.dtype
    )
    try:
        for _ in range(restarts):
            noise = torch.empty_like(x_orig).uniform_(-eps, eps, generator=gen)
            x_curr = project_domain_perturbation(x_orig + noise * mask_t, x_orig, eps, mask_t, xmin_t, xmax_t)
            for _ in range(steps):
                with torch.enable_grad():
                    x_in = x_curr.detach().requires_grad_(True)
                    # Forward through the squeezer; gradient flows as if the
                    # squeezer were the identity (BPDA / straight-through).
                    squeezed_np = squeezer.transform_numpy(x_in.detach().cpu().numpy())
                    x_sq = x_in + (
                        torch.as_tensor(squeezed_np, dtype=x_in.dtype, device=x_in.device)
                        - x_in.detach()
                    )
                    loss = loss_fn(model(x_sq), y)
                    grad_x = torch.autograd.grad(loss, x_in)[0]
                x_curr = project_domain_perturbation(
                    x_curr + step_size * (mask_t * torch.sign(grad_x.detach())),
                    x_orig, eps, mask_t, xmin_t, xmax_t,
                )
            with torch.no_grad():
                squeezed_np = squeezer.transform_numpy(x_curr.cpu().numpy())
                x_sq = torch.as_tensor(squeezed_np, dtype=x_curr.dtype, device=x_curr.device)
                losses = per_sample(model(x_sq), y)
                improved = losses > best_loss
                best_loss = torch.where(improved, losses, best_loss)
                best_adv[improved] = x_curr[improved]
        if torch.any(imm):
            best_adv[:, imm] = x_orig[:, imm]
    finally:
        if was_training:
            model.train()
    return best_adv.detach()


def _detector_surrogate_score(
    model: nn.Module, detector: MahalanobisOODDetector, x: torch.Tensor
) -> torch.Tensor:
    """Differentiable surrogate of the composite anomaly score.

    Uses the detector's fitted Gaussian parameters (penultimate and input
    space) and its calibration standardisation, evaluated in torch so the
    attacker can differentiate through it. This mirrors
    ``MahalanobisOODDetector.score_components`` without the numpy extraction.
    """
    logits, z = model(x, return_features=True)
    probs = F.softmax(logits, dim=-1)
    ent = -torch.sum(probs * torch.log(probs.clamp_min(1e-12)), dim=-1) / np.log(probs.shape[1])

    def min_mahalanobis(feats: torch.Tensor, means: np.ndarray, precision: np.ndarray) -> torch.Tensor:
        means_t = torch.as_tensor(means, dtype=feats.dtype, device=feats.device)
        prec_t = torch.as_tensor(precision, dtype=feats.dtype, device=feats.device)
        diffs = feats[:, None, :] - means_t[None, :, :]
        quad = torch.einsum("nci,ij,ncj->nc", diffs, prec_t, diffs)
        return torch.sqrt(torch.clamp(quad, min=0.0)).min(dim=1).values

    d_penult = min_mahalanobis(z, detector.class_means_, detector.precision_)
    pred = torch.argmax(probs, dim=-1)
    d_input_all = torch.stack(
        [
            torch.sqrt(
                torch.clamp(
                    torch.einsum(
                        "ni,ij,nj->n",
                        x - torch.as_tensor(detector.input_means_[c], dtype=x.dtype, device=x.device),
                        torch.as_tensor(detector.input_precision_, dtype=x.dtype, device=x.device),
                        x - torch.as_tensor(detector.input_means_[c], dtype=x.dtype, device=x.device),
                    ),
                    min=0.0,
                )
            )
            for c in range(detector.input_means_.shape[0])
        ],
        dim=1,
    )
    d_input = d_input_all.gather(1, pred[:, None]).squeeze(1)
    mu_p, sd_p = detector._z_stats["penult"]
    mu_i, sd_i = detector._z_stats["input"]
    mu_e, sd_e = detector._z_stats["entropy"]
    return (
        detector.penultimate_weight * (d_penult - mu_p) / sd_p
        + detector.input_manifold_weight * (d_input - mu_i) / sd_i
        + detector.entropy_weight * (ent - mu_e) / sd_e
    )


def detector_aware_pgd_attack(
    model: nn.Module,
    detector: MahalanobisOODDetector,
    x: torch.Tensor,
    y: torch.Tensor,
    eps: float,
    mutability_mask,
    x_min=0.0,
    x_max=1.0,
    steps: int = 20,
    alpha: Optional[float] = None,
    restarts: int = 3,
    score_weight: float = 0.5,
    seed: Optional[int] = None,
    criterion: Optional[nn.Module] = None,
) -> torch.Tensor:
    """PGD maximising CE loss while minimising the detector surrogate score.

    Objective per restart: ascend ``CE(model(x), y) - score_weight * S(x)``.
    Restarts keep the candidate with the best combined objective, so the
    returned samples aim to be both misclassified and accepted.
    """
    if eps < 0 or steps < 1 or restarts < 1:
        raise ValueError("eps >= 0, steps >= 1 and restarts >= 1 required.")
    if not detector._fitted:
        raise RuntimeError("Detector must be fitted before a detector-aware attack.")
    mask_t, xmin_t, xmax_t, imm = _prepare(x, mutability_mask, x_min, x_max)
    x_orig = x.detach()
    if eps == 0.0:
        return x_orig.clone()
    step_size = float(alpha) if alpha is not None else max(eps / 4.0, 2.5 * eps / steps)
    loss_fn = criterion if criterion is not None else nn.CrossEntropyLoss(reduction="none")
    gen = torch.Generator(device=x.device)
    if seed is not None:
        gen.manual_seed(int(seed))

    was_training = model.training
    model.eval()
    best_adv, best_obj = x_orig.clone(), torch.full(
        (x_orig.shape[0],), -float("inf"), device=x.device, dtype=x.dtype
    )
    try:
        for _ in range(restarts):
            noise = torch.empty_like(x_orig).uniform_(-eps, eps, generator=gen)
            x_curr = project_domain_perturbation(x_orig + noise * mask_t, x_orig, eps, mask_t, xmin_t, xmax_t)
            for _ in range(steps):
                with torch.enable_grad():
                    x_in = x_curr.detach().requires_grad_(True)
                    ce = loss_fn(model(x_in), y).mean()
                    score = _detector_surrogate_score(model, detector, x_in).mean()
                    objective = ce - float(score_weight) * score
                    grad_x = torch.autograd.grad(objective, x_in)[0]
                x_curr = project_domain_perturbation(
                    x_curr + step_size * (mask_t * torch.sign(grad_x.detach())),
                    x_orig, eps, mask_t, xmin_t, xmax_t,
                )
            with torch.no_grad():
                ce = loss_fn(model(x_curr), y)
                score = _detector_surrogate_score(model, detector, x_curr)
                obj = ce - float(score_weight) * score
                improved = obj > best_obj
                best_obj = torch.where(improved, obj, best_obj)
                best_adv[improved] = x_curr[improved]
        if torch.any(imm):
            best_adv[:, imm] = x_orig[:, imm]
    finally:
        if was_training:
            model.train()
    return best_adv.detach()
