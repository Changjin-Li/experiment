import pytest

torch = pytest.importorskip("torch")

from dcrm.rfwm.injection.appearance import (
    appearance_reference,
    low_pass,
    match_moments,
)


def _memory():
    generator = torch.Generator().manual_seed(0)
    return torch.randn(1, 4, 3, 8, 12, generator=generator) + 2.0


def test_match_moments_transfers_per_channel_statistics():
    memory = _memory() * 3.0 - 1.0
    reference = torch.randn(1, 4, 1, 8, 12) * 0.5 + 4.0
    adjusted = match_moments(memory, reference)
    assert adjusted.shape == memory.shape
    assert adjusted.dtype == memory.dtype
    dims = (0, 2, 3, 4)
    assert torch.allclose(adjusted.mean(dim=dims), reference.mean(dim=dims), atol=1e-2)
    assert torch.allclose(
        adjusted.std(dim=dims), reference.std(dim=dims), atol=2e-2
    )


def test_match_moments_keeps_bf16():
    memory = _memory().to(torch.bfloat16)
    reference = _memory().to(torch.bfloat16)
    assert match_moments(memory, reference).dtype == torch.bfloat16


def test_low_pass_preserves_shape_and_constants():
    memory = _memory()
    coarse = low_pass(memory, factor=4)
    assert coarse.shape == memory.shape
    constant = torch.full_like(memory, 3.0)
    assert torch.allclose(low_pass(constant, factor=4), constant, atol=1e-5)


def test_low_pass_removes_high_frequencies():
    grid = torch.zeros(1, 1, 1, 8, 8)
    grid[..., ::2, ::2] = 1.0
    grid[..., 1::2, 1::2] = 1.0
    coarse = low_pass(grid, factor=4)
    assert coarse.std() < 0.1 * grid.std()
    assert torch.allclose(coarse.mean(), grid.mean(), atol=1e-5)


def test_appearance_reference_composes_the_requested_operations():
    memory = _memory()
    reference = _memory()
    assert torch.allclose(appearance_reference(memory, reference, ""), memory)
    named = appearance_reference(memory, reference, "norm")
    assert torch.allclose(named, match_moments(memory, reference))
    coarse = appearance_reference(memory, reference, "lowpass2")
    assert torch.allclose(coarse, low_pass(memory, 2))
    combined = appearance_reference(memory, reference, "norm+lowpass")
    assert torch.allclose(combined, low_pass(match_moments(memory, reference), 4))
