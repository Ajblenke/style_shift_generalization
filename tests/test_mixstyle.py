import pytest
import torch

from style_shift_generalization.mixstyle import MixStyle


def style(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    return x.mean(dim=[2, 3]), x.std(dim=[2, 3])


def test_eval_mode_is_identity():
    x = torch.randn(8, 4, 5, 5)
    assert torch.equal(MixStyle(p=1.0).eval()(x), x)


def test_p_zero_is_identity_in_training():
    x = torch.randn(8, 4, 5, 5)
    assert torch.equal(MixStyle(p=0.0).train()(x), x)


def test_output_carries_the_mixed_statistics():
    torch.manual_seed(0)
    scale = torch.rand(8, 4, 1, 1) * 3 + 0.5
    x = torch.randn(8, 4, 16, 16) * scale + torch.randn(8, 4, 1, 1)
    ms = MixStyle(p=1.0).train()

    # Replay the module's random draws to know which lambda and pairing it used.
    torch.manual_seed(1)
    out = ms(x)
    torch.manual_seed(1)
    torch.rand(1)
    lmda = ms.beta.sample((8, 1, 1, 1)).view(8, 1)
    perm = torch.randperm(8)

    mu, sig = style(x)
    out_mu, out_sig = style(out)
    assert out.shape == x.shape
    assert out_mu == pytest.approx(lmda * mu + (1 - lmda) * mu[perm], abs=1e-4)
    assert out_sig == pytest.approx(lmda * sig + (1 - lmda) * sig[perm], abs=1e-3)


def test_statistics_are_detached():
    x = torch.randn(8, 4, 5, 5, requires_grad=True)
    torch.manual_seed(0)
    MixStyle(p=1.0).train()(x).sum().backward()
    # With mu and sigma detached, d(out)/dx is sig_mix / sig per element, never zero.
    assert (x.grad != 0).all()
