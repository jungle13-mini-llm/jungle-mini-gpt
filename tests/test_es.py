import pytest
import torch

from es import es_adamw_step, es_step


def test_mirrored_step_uses_rewards_and_leaves_frozen_parameters_untouched():
    weight = torch.nn.Parameter(torch.tensor([0.0]))
    frozen = torch.nn.Parameter(torch.tensor([2.0]), requires_grad=False)
    seen = []

    def loss():
        assert not torch.is_grad_enabled()
        assert frozen.item() == 2.0
        seen.append(weight.item())
        return (weight - 1).square().sum()

    es_step([weight, frozen], loss, directions=1, sigma=0.01, lr=0.1,
            generator=torch.Generator().manual_seed(42))
    assert len(seen) == 2 and seen[0] == -seen[1]
    # With a single pair its standardized rewards are +1 and -1.
    assert weight.item() == pytest.approx(0.1 * abs(seen[0]) / 0.01)
    assert weight.grad is None and frozen.item() == 2.0


def test_failed_candidate_restores_center_and_equal_rewards_give_no_direction():
    weight = torch.nn.Parameter(torch.tensor([0.3, -1.7]))
    center = weight.detach().clone()
    rng = torch.Generator().manual_seed(42)
    rewards = iter([0.5])
    with pytest.raises(StopIteration):
        es_step([weight], lambda: next(rewards), directions=1, sigma=0.01, lr=0.1, generator=rng)
    assert torch.equal(weight, center)
    es_step([weight], lambda: 1.0, directions=1, sigma=0.01, lr=0.1, generator=rng)
    assert torch.equal(weight, center)


def test_es_adamw_matches_two_manual_adamw_steps_without_backprop():
    weight = torch.nn.Parameter(torch.tensor([0.75], dtype=torch.float64))
    reference = torch.nn.Parameter(weight.detach().clone())
    optimizer = torch.optim.AdamW([weight], lr=0.01, weight_decay=0.1)
    expected = torch.optim.AdamW([reference], lr=0.01, weight_decay=0.1)
    rng = torch.Generator().manual_seed(42)
    expected_rng = torch.Generator().manual_seed(42)

    for slope in (1.0, -1.0):
        def loss():
            assert not torch.is_grad_enabled()
            return slope * weight.sum()

        # A single mirrored pair has z-scores ±1. For a linear scalar loss
        # the normalized descent gradient is sign(slope) * abs(noise).
        noise = torch.randn(reference.shape, dtype=reference.dtype, generator=expected_rng)
        reference.grad = slope * noise.abs()
        expected.step()
        es_adamw_step(optimizer, loss, directions=1, sigma=0.01, generator=rng)
        torch.testing.assert_close(weight.grad, reference.grad)
        torch.testing.assert_close(weight, reference)
