import pytest
import torch
from torch import nn

from icefall.diagnostics import (
    TensorDiagnostic,
    TensorDiagnosticOptions,
    attach_diagnostics,
)


def test_constant_tensor_stddev_has_no_nan():
    diagnostic = TensorDiagnostic(TensorDiagnosticOptions(), "const")
    diagnostic.accumulate(torch.full((10, 4), 1.3))

    ans = diagnostic.print_diagnostics()
    for dim in (0, 1):
        stddev = ans[dim]["stddev"]
        assert torch.isfinite(stddev).all()
        assert torch.allclose(stddev, torch.zeros_like(stddev))


@pytest.mark.parametrize("dtype", [torch.float16, torch.bfloat16])
def test_attach_diagnostics_supports_half_and_bfloat16(dtype):
    model = nn.Linear(8, 4).to(dtype=dtype)
    diagnostic = attach_diagnostics(model)

    x = torch.randn(5, 8, dtype=dtype, requires_grad=True)
    y = model(x)
    y.sum().backward()

    assert "<top-level>.output" in diagnostic.diagnostics
    assert "<top-level>.grad" in diagnostic.diagnostics
    assert "weight.param_value" in diagnostic.diagnostics
    assert "weight.param_grad" in diagnostic.diagnostics

    ans = diagnostic.print_diagnostics()
    for name in ("<top-level>.output", "<top-level>.grad"):
        for dim_stats in ans[name].values():
            for stats in dim_stats.values():
                assert torch.isfinite(stats).all()


def test_accumulate_ignores_empty_tuple():
    diagnostic = TensorDiagnostic(TensorDiagnosticOptions(), "empty_tuple")
    diagnostic.accumulate(())
    assert diagnostic.stats is None


def test_accumulate_preserves_float64_precision():
    diagnostic = TensorDiagnostic(TensorDiagnosticOptions(), "fp64")
    diagnostic.accumulate(torch.randn(4, 6, dtype=torch.float64))

    ans = diagnostic.print_diagnostics()
    assert ans[0]["value"].dtype == torch.float64
