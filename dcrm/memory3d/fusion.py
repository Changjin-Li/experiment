"""3D-consistency guided multi-visit spectral memory fusion."""

from __future__ import annotations

from typing import Optional, Sequence

import numpy as np

from dcrm.memory.structure import fuse_prototype_with_structure, low_frequency_part


def cosine_similarity(a: np.ndarray, b: np.ndarray) -> float:
    left = np.asarray(a, dtype=np.float64).reshape(-1)
    right = np.asarray(b, dtype=np.float64).reshape(-1)
    if left.size != right.size or left.size == 0:
        return 0.0
    denom = float(np.linalg.norm(left) * np.linalg.norm(right))
    if denom <= 1e-12:
        return 0.0
    return float(np.clip(left @ right / denom, -1.0, 1.0))


def appearance_weights_from_descriptors(
    descriptors: Sequence[Optional[np.ndarray]],
    prototype_appearance: Optional[Sequence[float]],
    floor: float = 0.05,
    power: float = 4.0,
) -> np.ndarray:
    """Down-weight visits whose appearance disagrees with the prototype mode."""
    if prototype_appearance is None:
        return np.ones(len(descriptors), dtype=np.float32)
    weights = []
    for descriptor in descriptors:
        if descriptor is None:
            weights.append(1.0)
            continue
        similarity = cosine_similarity(descriptor, prototype_appearance)
        appearance_score = 0.5 * (similarity + 1.0)
        weights.append(max(float(floor), appearance_score ** float(power)))
    return np.asarray(weights, dtype=np.float32)


def fuse_prototype_with_3d_consensus(
    prototype: np.ndarray,
    visit_latents: Sequence[np.ndarray],
    visit_qualities: Sequence[float],
    static_maps: Optional[Sequence[Optional[np.ndarray]]] = None,
    appearance_weights: Optional[Sequence[float]] = None,
    observed_maps: Optional[Sequence[Optional[np.ndarray]]] = None,
    *,
    bands: int = 4,
    structure_bands: int = 4,
    structure_weight: float = 0.9,
    band_decay: float = 1.0,
    robust_tau: float = 4.0,
    variance_tau: float = 4.0,
    min_effective_visits: float = 1.0,
    support_floor: float = 0.05,
    unobserved_weight: float = 0.5,
) -> tuple[np.ndarray, dict]:
    """Fuse all visits with per-element 3D static consistency weights.

    Static pixels are down-weighted when observed by only one visit but
    unobserved pixels keep a neutral weight instead of being globally
    suppressed, so coverage gaps do not reduce the fusion strength everywhere.
    """
    if not visit_latents:
        raise ValueError("at least one visit latent is required")
    prototype_array = np.asarray(prototype, dtype=np.float32)
    structures = []
    for latent in visit_latents:
        array = np.asarray(latent, dtype=np.float32)
        if array.shape != prototype_array.shape:
            raise ValueError(
                f"visit latent shape {array.shape} != prototype shape {prototype_array.shape}"
            )
        structures.append(
            low_frequency_part(
                array, bands=bands, structure_bands=structure_bands
            )
        )
    structure = np.stack(structures, axis=0).astype(np.float32)
    count = len(visit_latents)
    qualities = np.asarray(visit_qualities, dtype=np.float32).reshape(-1)
    if qualities.size != count:
        raise ValueError("visit_qualities length must match visit_latents")
    qualities = np.clip(qualities, 1e-4, None)
    if appearance_weights is None:
        appearance = np.ones(count, dtype=np.float32)
    else:
        appearance = np.asarray(appearance_weights, dtype=np.float32).reshape(-1)
        if appearance.size != count:
            raise ValueError("appearance_weights length must match visit_latents")
        appearance = np.clip(appearance, 1e-4, None)
    base_weights = (qualities * appearance).astype(np.float32)
    element_shape = prototype_array.shape[1:]

    if static_maps is not None:
        if len(static_maps) != count:
            raise ValueError("static_maps length must match visit_latents")
        static_arrays = []
        observed_arrays = []
        for index, maps in enumerate(static_maps):
            if maps is None:
                static_arrays.append(np.ones(element_shape, dtype=np.float32))
                observed_arrays.append(np.ones(element_shape, dtype=np.float32))
            else:
                array = np.asarray(maps, dtype=np.float32)
                if array.shape != element_shape:
                    raise ValueError(
                        f"static map shape {array.shape} != expected {element_shape}"
                    )
                static_arrays.append(np.clip(array, 0.0, 1.0))
                if observed_maps is not None and observed_maps[index] is not None:
                    observed = np.asarray(observed_maps[index], dtype=np.float32)
                    if observed.shape != element_shape:
                        raise ValueError(
                            f"observed map shape {observed.shape} != expected {element_shape}"
                        )
                    observed_arrays.append(np.clip(observed, 0.0, 1.0))
                else:
                    observed_arrays.append((array > 0.05).astype(np.float32))
        static_stack = np.stack(static_arrays, axis=0).astype(np.float32)
        observed_stack = np.stack(observed_arrays, axis=0).astype(np.float32)
        static_weight = float(support_floor) + (1.0 - float(support_floor)) * static_stack
        conflict = (observed_stack > 0.05) & (static_stack <= 0.05)
        element_weights = np.where(
            conflict,
            float(support_floor),
            np.where(
                observed_stack > 0.05,
                static_weight,
                float(unobserved_weight),
            ),
        ).astype(np.float32)
        weights = base_weights[:, None, None, None] * element_weights
    else:
        static_stack = None
        weights = np.broadcast_to(
            base_weights[:, None, None, None], (count,) + element_shape
        ).copy()

    denominator = np.maximum(weights.sum(axis=0), 1e-8)
    fused_structure = (structure * weights[:, None, :, :, :]).sum(axis=0) / denominator[None]
    signal_scale = float(max(np.mean(fused_structure**2), 1e-6))
    if count > 1:
        residuals = structure - fused_structure[None]
        profile_residual = (residuals**2).mean(axis=1)
        robust = np.exp(
            -profile_residual / max(float(robust_tau) * signal_scale, 1e-6)
        )
        robust = np.maximum(robust, 1e-4)
        weights = weights * robust
        denominator = np.maximum(weights.sum(axis=0), 1e-8)
        fused_structure = (structure * weights[:, None, :, :, :]).sum(axis=0) / denominator[None]

    residuals = structure - fused_structure[None]
    channel_variance = (residuals**2).mean(axis=1)
    variance = (channel_variance * weights).sum(axis=0) / denominator
    variance_confidence = np.exp(
        -variance / max(float(variance_tau) * signal_scale, 1e-6)
    )
    effective = (denominator**2) / np.maximum(
        (weights**2).sum(axis=0), 1e-12
    )
    ess_confidence = effective / (
        effective + max(float(min_effective_visits), 1e-6)
    )
    confidence = np.clip(variance_confidence * ess_confidence, 0.0, 1.0)

    static_mass = None
    if static_stack is not None:
        static_mass = np.clip(
            (base_weights[:, None, None, None] * static_stack).sum(axis=0)
            / max(float(base_weights.sum()), 1e-8),
            0.0,
            1.0,
        )

    fused_prototype = fuse_prototype_with_structure(
        prototype_array,
        fused_structure.astype(np.float32),
        bands=bands,
        structure_bands=structure_bands,
        structure_weight=structure_weight,
        confidence_map=confidence.astype(np.float32),
        band_decay=band_decay,
    )
    diagnostics = {
        "visits": int(count),
        "mean_confidence": round(float(confidence.mean()), 6),
        "mean_effective_visits": round(float(effective.mean()), 4),
        "mean_variance_confidence": round(float(variance_confidence.mean()), 6),
        "signal_scale": round(float(signal_scale), 6),
    }
    if static_mass is not None:
        diagnostics["mean_static_mass"] = round(float(static_mass.mean()), 6)
        diagnostics["static_fraction"] = round(
            float((static_stack > 0.5).mean()), 6
        )
    return fused_prototype.astype(np.float32), diagnostics
