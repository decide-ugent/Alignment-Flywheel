"""Let the portal run where torch is installed but broken.

``auto_register`` imports every role module, and a few of them
(locomotion, spatial, the live-agents learner) import torch at module
scope. On the demo machine torch is present but its DLLs fail to
initialise::

    OSError: [WinError 1114] ... Error loading c10.dll

which takes down anything that reaches `auto_register` -- including
`TutorPortal.check`, which touches no tensors at all. The test suite
already worked around this in `conftest`, so the suite passed while the
demo server returned 500 on every request: the stub was installed for
pytest and nowhere else.

This is that workaround as an importable module, so the server and the
suite share one copy. Import it **before** anything that might pull in
torch.

The stub is only installed if the real import raises. Anything that
genuinely needs torch still fails on it, loudly and in its own name,
which is the behaviour we want -- the alternative is a demo that
silently pretends to compute.
"""

from __future__ import annotations

import sys
import types


def _install() -> None:
    torch = types.ModuleType("torch")
    torch.__stub__ = True

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            "torch is unavailable in this environment (DLL load failed); "
            "this code path needs a working install")

    torch.Tensor = object
    torch.device = _unavailable
    torch.tensor = _unavailable
    torch.no_grad = _unavailable
    torch.load = _unavailable
    torch.save = _unavailable

    # Settings calls are no-ops, not compute: a module that only pins
    # thread counts at import time should not bring the process down.
    torch.set_num_threads = lambda *_a, **_k: None
    torch.set_grad_enabled = lambda *_a, **_k: None
    torch.manual_seed = lambda *_a, **_k: None

    nn = types.ModuleType("torch.nn")
    nn.Module = object
    nn.functional = types.ModuleType("torch.nn.functional")
    torch.nn = nn

    cuda = types.ModuleType("torch.cuda")
    cuda.is_available = lambda: False
    torch.cuda = cuda

    sys.modules.setdefault("torch", torch)
    sys.modules.setdefault("torch.nn", nn)
    sys.modules.setdefault("torch.nn.functional", nn.functional)
    sys.modules.setdefault("torch.cuda", cuda)


def install_if_broken() -> bool:
    """Return True if the stub was installed, False if torch is fine."""
    if "torch" in sys.modules:
        return bool(getattr(sys.modules["torch"], "__stub__", False))
    try:
        import torch  # noqa: F401
    except Exception:
        _install()
        return True
    return False
