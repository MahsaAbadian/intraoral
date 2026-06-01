"""
DA3-specific bootstrap helpers.

Depth Anything 3 imports ``xformers`` (and ``xformers.ops``) unconditionally,
which doesn't build cleanly on macOS / Apple Silicon. ``ensure_xformers_stub``
installs a dummy ``xformers`` module BEFORE the real DA3 import so it can run
on those platforms.

Call ``ensure_xformers_stub()`` immediately before ``import depth_anything_3``.
"""
from __future__ import annotations

import os
import sys
import types


def ensure_xformers_stub() -> None:
    """
    Register a dummy ``xformers`` stub if the real package isn't installed,
    so DA3's unconditional ``import xformers`` does not crash.

    Follows the official workaround from ByteDance-Seed/Depth-Anything-3 issue
    #11. Works for non-Giant DA3 checkpoints in practice.
    """
    os.environ.setdefault("XFORMERS_DISABLED", "1")
    # macOS multi-OpenMP collision (libomp loaded twice by torch + numpy/open3d/etc).
    # Allow duplicate so the process doesn't abort. Apple-specific issue.
    os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

    try:
        import xformers  # noqa: F401
        return
    except ImportError:
        pass

    fake_xformers = types.ModuleType("xformers")
    fake_ops = types.ModuleType("xformers.ops")

    import torch
    import torch.nn as nn
    import torch.nn.functional as F

    class _FakeSwiGLU(nn.Module):
        def __init__(self, in_features, hidden_features=None, out_features=None, bias=True, *args, **kwargs):
            super().__init__()
            hidden = hidden_features or in_features
            out = out_features or in_features
            self.w12 = nn.Linear(in_features, 2 * hidden, bias=bias)
            self.w3 = nn.Linear(hidden, out, bias=bias)

        def forward(self, x: torch.Tensor) -> torch.Tensor:
            x12 = self.w12(x)
            x1, x2 = x12.chunk(2, dim=-1)
            return self.w3(F.silu(x1) * x2)

    def _memory_efficient_attention(query, key, value, attn_bias=None, *args, **kwargs):
        scale = 1.0 / (query.shape[-1] ** 0.5)
        scores = torch.einsum("...qd,...kd->...qk", query, key) * scale
        if attn_bias is not None:
            scores = scores + attn_bias
        attn = scores.softmax(dim=-1)
        return torch.einsum("...qk,...kd->...qd", attn, value)

    fake_ops.SwiGLU = _FakeSwiGLU
    fake_ops.memory_efficient_attention = _memory_efficient_attention
    fake_ops.MemoryEfficientAttention = _FakeSwiGLU
    fake_ops.flash_attention = lambda *a, **k: None
    fake_ops.unbind = lambda *a, **k: None

    fake_xformers.ops = fake_ops
    sys.modules["xformers"] = fake_xformers
    sys.modules["xformers.ops"] = fake_ops
