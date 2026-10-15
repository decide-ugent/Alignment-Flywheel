"""Let the suite run where torch is installed but broken.

``auto_register`` imports every role module, and a handful of them
(locomotion, spatial) import torch at module scope. On this machine
torch is present but its DLLs fail to initialise::

    OSError: [WinError 1114] ... Error loading c10.dll

which takes down collection for every test, including the several
hundred that never touch a tensor. A broken dependency of a module
nobody under test imports should not be able to do that.

So: try the real torch, and only if it raises do we register a stub
that satisfies the import without pretending to compute anything. Any
test that genuinely needs torch will fail on the stub, loudly and in
its own right, rather than being hidden -- which is the behaviour we
want, since the alternative is that it silently passes.
"""

import sys
import types

# The stub now lives in `flywheel.torch_guard` so the demo server shares
# one copy with the suite -- it had its own and the server had none, so
# the tests passed while every portal request 500'd.
try:
    from flywheel.torch_guard import install_if_broken as _guard
except Exception:
    _guard = None


def _install_torch_stub() -> None:
    torch = types.ModuleType("torch")
    torch.__stub__ = True

    def _unavailable(*_args, **_kwargs):
        raise RuntimeError(
            "torch is unavailable in this environment (DLL load failed); "
            "this test needs a working install")

    torch.Tensor = object
    torch.device = _unavailable
    torch.tensor = _unavailable
    torch.no_grad = _unavailable
    torch.load = _unavailable
    torch.save = _unavailable

    # Settings calls are no-ops, not compute. A module that only wants
    # to pin thread counts at import time should not take down
    # collection, whereas anything that tries to *compute* still hits
    # `_unavailable` and fails in its own name.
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


if _guard is not None:
    _guard()
else:
    try:
        import torch  # noqa: F401
    except Exception:
        _install_torch_stub()
