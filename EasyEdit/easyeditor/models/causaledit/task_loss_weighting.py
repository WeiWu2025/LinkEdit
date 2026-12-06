"""Explicit entity-anchor OPD weighting; no model forward or sampling changes."""
import math


def normalized_task_weights(task_types, entity_anchor_weight):
    if isinstance(entity_anchor_weight, bool):
        raise ValueError('entity anchor loss weight must be a finite positive number')
    value = float(entity_anchor_weight)
    if not math.isfinite(value) or value <= 0:
        raise ValueError('entity anchor loss weight must be a finite positive number')
    raw = [value if kind == 'entity_anchor' else 1.0 for kind in task_types]
    if not raw:
        return []
    mean = math.fsum(raw) / len(raw)
    return [weight / mean for weight in raw]


def weight_loss_rows(loss, weights):
    """Weight numerator only: callers retain their original reduction denominator."""
    if weights is None:
        return loss
    import torch
    weight = torch.as_tensor(weights, dtype=loss.dtype, device=loss.device)
    if weight.ndim != 1 or weight.shape[0] != loss.shape[0]:
        raise ValueError('task loss weights must match rollout rows')
    if weight.requires_grad or not torch.isfinite(weight).all() or (weight <= 0).any():
        raise ValueError('task loss weights must be detached, finite and positive')
    return loss * weight[:, None]
