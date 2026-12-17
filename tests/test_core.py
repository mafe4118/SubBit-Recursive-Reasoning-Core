"""Unit tests for LittleBitLinear, LoopCheck, and RecursiveExpertBlock."""

from __future__ import annotations

import torch

from src.block import RecursiveExpertBlock
from src.device import get_device
from src.littlebit import LittleBitLinear
from src.loop_check import LoopCheck

# Ensure DirectML backend is registered before PyTorch autograd engine initializes
_DML_DEV = get_device("directml")


def test_littlebit_linear_bpw_and_gradients() -> None:
    layer = LittleBitLinear(256, 256, target_bpw=0.5)
    stats = layer.effective_bpw(include_scales=True)
    assert 0.40 <= stats["binary_bpw"] <= 0.60

    x = torch.randn(2, 16, 256, requires_grad=True)
    y = layer(x)
    assert y.shape == (2, 16, 256)

    y.pow(2).mean().backward()
    for name, param in [
        ("U", layer.U),
        ("V", layer.V),
        ("s_row", layer.s_row),
        ("s_lat", layer.s_lat),
        ("s_col", layer.s_col),
    ]:
        assert param.grad is not None, f"{name} has no grad"
        assert torch.isfinite(param.grad).all(), f"{name} grad has non-finite values"
        assert param.grad.abs().sum().item() > 0.0, f"{name} grad is all zero"


def test_loop_check_stability_and_ablation() -> None:
    d_model = 128
    check = LoopCheck(d_model=d_model, max_loops=8, enabled=True)
    h0 = torch.randn(2, 16, d_model)
    h = h0.clone()

    for step in range(8):
        # Deliberately large/spiky delta to verify outlier clamping and norm stability
        delta = torch.randn(2, 16, d_model) * 10.0
        h, metrics = check(h, delta, h0, step_idx=step, return_metrics=True)
        assert metrics is not None
        assert torch.isfinite(h).all()
        assert 0.5 <= metrics["norm_ratio"] <= 2.0

    check_off = LoopCheck(d_model=d_model, max_loops=8, enabled=False)
    delta = torch.ones_like(h0) * 2.0
    h_off, _ = check_off(h0, delta, h0, step_idx=0, return_metrics=False)
    assert torch.allclose(h_off, h0 + delta)


def _run_block_forward_backward(device: torch.device) -> None:
    block = RecursiveExpertBlock(
        d_model=128,
        n_heads=4,
        max_loops=8,
        target_bpw=0.5,
        use_littlebit=True,
        use_loop_check=True,
    ).to(device)

    h0 = torch.randn(2, 32, 128, device=device, requires_grad=True)
    h_out, metrics = block.forward_recursive(h0, num_loops=4, return_metrics=True)
    assert h_out.shape == (2, 32, 128)
    assert len(metrics) == 4
    assert torch.isfinite(h_out).all()

    loss = h_out.pow(2).mean()
    loss.backward()

    for name, p in block.named_parameters():
        assert p.grad is not None, f"Missing grad for {name} on {device}"
        assert torch.isfinite(p.grad).all(), f"Non-finite grad for {name} on {device}"


def test_recursive_expert_block_cpu() -> None:
    _run_block_forward_backward(torch.device("cpu"))


def test_recursive_expert_block_directml() -> None:
    dev = get_device("directml")
    if "privateuseone" not in str(dev):
        return
    _run_block_forward_backward(dev)


def test_expert_cloning_and_bit_stats() -> None:
    block = RecursiveExpertBlock(d_model=256, n_heads=4, target_bpw=0.5)
    stats = block.bit_stats()
    assert stats["logical_params"] > 0
    assert 0.40 <= stats["avg_binary_bpw"] <= 0.60
    assert stats["packed_kb"] > 0

    expert = block.clone_as_expert()
    with torch.no_grad():
        expert.q_proj.s_row.add_(1.0)
    assert not torch.allclose(block.q_proj.s_row, expert.q_proj.s_row)


def test_causal_no_future_leakage() -> None:
    devices = [torch.device("cpu")]
    if "privateuseone" in str(_DML_DEV):
        devices.append(_DML_DEV)

    for dev in devices:
        torch.manual_seed(0)
        block = RecursiveExpertBlock(d_model=128, n_heads=4, max_loops=8).to(dev)
        block.eval()
        with torch.no_grad():
            h1 = torch.randn(1, 16, 128, device=dev)
            h2 = h1.clone()
            h2[:, -1, :] += 5.0
            out1, _ = block.forward_recursive(h1, num_loops=4)
            out2, _ = block.forward_recursive(h2, num_loops=4)
            diff = (out1[:, :-1, :] - out2[:, :-1, :]).abs().max().item()
            assert diff < 1e-4, f"Future token leaked on {dev}: max diff={diff}"


def test_dual_svid_from_linear_approximation() -> None:
    torch.manual_seed(0)
    lin = torch.nn.Linear(128, 128, bias=False)
    # Create a structured low-rank + noise matrix so Dual-SVID beats random init clearly
    u = torch.randn(128, 8)
    v = torch.randn(8, 128)
    with torch.no_grad():
        lin.weight.copy_((u @ v) / 4.0 + 0.02 * torch.randn(128, 128))

    x = torch.randn(4, 16, 128)
    y_true = lin(x)

    lb_rand = LittleBitLinear(128, 128, target_bpw=0.75)
    lb_svid = LittleBitLinear.from_linear(lin, target_bpw=0.75)

    err_rand = (lb_rand(x) - y_true).pow(2).mean().item()
    err_svid = (lb_svid(x) - y_true).pow(2).mean().item()
    assert err_svid < err_rand * 0.55, f"Dual-SVID+ALS err={err_svid:.4f} vs rand={err_rand:.4f}"

    lb_svid(x).pow(2).mean().backward()
    for p in (lb_svid.U, lb_svid.V, lb_svid.s_row, lb_svid.s_lat, lb_svid.s_col):
        assert p.grad is not None and torch.isfinite(p.grad).all()


def test_fp16_numerical_safety_cpu() -> None:
    from src.littlebit import RMSNorm

    norm = RMSNorm(128)
    lin = LittleBitLinear(128, 128, target_bpw=0.75)
    lc = LoopCheck(128, max_loops=4)

    x16 = torch.randn(2, 8, 128, dtype=torch.float16)
    y_norm = norm(x16)
    y_lin = lin(y_norm)
    y_lc, _ = lc(y_norm, y_lin, y_norm, step_idx=0)
    assert y_norm.dtype == torch.float16 and torch.isfinite(y_norm).all()
    assert y_lin.dtype == torch.float16 and torch.isfinite(y_lin).all()
    assert y_lc.dtype == torch.float16 and torch.isfinite(y_lc).all()
