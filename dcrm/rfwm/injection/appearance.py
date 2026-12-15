"""Appearance normalisation of a remembered clip.

Two visits to the same place differ in exposure and white balance and in the
dynamic content that happens to be in view.  :mod:`dcrm.rfwm.injection.geometry`
removes the pose difference; this module removes the part of the remaining
mismatch that is not geometry:

* ``match_moments`` transfers the per-channel mean and std of the current frame
  onto the clip (the anchor only shifts one global offset);
* ``low_pass`` keeps the coarse spatial structure of the clip and drops its
  details, which are the part the frozen model already imagines from the current
  frame.  It is the variant that matters: on trainval pairs it cuts the memory
  error by 41% and the guided rollout gains 74% more than the raw clip
  (see ``docs/RF-WM-Implementation.md``).
"""

from __future__ import annotations

import torch
import torch.nn.functional as F


def match_moments(memory: torch.Tensor, reference: torch.Tensor) -> torch.Tensor:
    """Match the per-channel mean/std of ``memory`` to ``reference``.

    ``memory`` and ``reference`` are ``[B, C, T, h, w]``; the statistics are taken
    per channel over all frames and pixels, so the clip keeps its own motion and
    contrast pattern but takes the current frame's colour calibration.
    """
    dims = (0, 2, 3, 4)
    source = memory.float()
    target = reference.float()
    source_mean = source.mean(dim=dims, keepdim=True)
    source_std = source.std(dim=dims, keepdim=True).clamp_min(1e-6)
    target_mean = target.mean(dim=dims, keepdim=True)
    target_std = target.std(dim=dims, keepdim=True).clamp_min(1e-6)
    return ((source - source_mean) / source_std * target_std + target_mean).to(memory.dtype)


def low_pass(memory: torch.Tensor, factor: int = 4) -> torch.Tensor:
    """Keep the coarse spatial structure of the clip and drop its details.

    Area-downsample by ``factor`` and bilinear upsample back, so the latent grid
    keeps its shape and only the spatial frequencies above ``factor`` pixels are
    removed.
    """
    batch, channels, frames, height, width = memory.shape
    folded = memory.float().reshape(-1, 1, height, width)
    small = F.interpolate(
        folded,
        size=(max(height // factor, 1), max(width // factor, 1)),
        mode="area",
    )
    coarse = F.interpolate(small, size=(height, width), mode="bilinear", align_corners=False)
    return coarse.reshape(batch, channels, frames, height, width).to(memory.dtype)


def appearance_reference(
    memory: torch.Tensor, reference: torch.Tensor, mode: str
) -> torch.Tensor:
    """Apply ``mode`` to an anchored memory clip; ``lowpass``, ``norm`` and ``+`` combine."""
    result = memory
    for part in (mode or "").split("+"):
        if part == "norm":
            result = match_moments(result, reference)
        elif part.startswith("lowpass"):
            factor = int(part[len("lowpass") :] or 4)
            result = low_pass(result, factor)
    return result


def prepare_memory(
    memory: torch.Tensor,
    first_frame: torch.Tensor,
    *,
    anchor: bool = True,
    appearance: str = "",
) -> torch.Tensor:
    """Prepare a remembered clip the same way for training and evaluation.

    ``anchor`` moves the clip's absolute level onto the current observation and
    ``appearance`` applies the normalisation mode from :func:`appearance_reference`.
    """
    if anchor:
        memory = memory + (first_frame - memory[:, :, 0:1])
    if appearance:
        memory = appearance_reference(memory, first_frame, appearance)
    return memory
