"""Where the local Voice Isolator will run.

Auto selection is left to Inworld when the model loads: CUDA if it is
available, otherwise Apple Metal on a new enough PyTorch, otherwise CPU.
Post-processing and mocking always use the CPU.
"""

from __future__ import annotations


def describe_device() -> str:
    """A short line for ``sumikoe doctor``. Does not load model weights."""
    try:
        import torch
    except ImportError:
        return "cpu (PyTorch is not installed; pip install 'sumikoe[isolate]')"
    if torch.cuda.is_available():
        return "cuda"
    mps = getattr(torch.backends, "mps", None)
    if mps is not None and mps.is_available():
        return "mps available (Voice Isolator uses it on supported PyTorch)"
    return "cpu"
