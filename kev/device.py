"""The accelerator this process uses: cuda, then mps, then cpu."""
import sys

import torch


def default_device():
    # is_available() can be true with every device hidden (CUDA_VISIBLE_DEVICES="" on builds whose driver still
    # loads): device_count() is the count that decides whether a "cuda" pick can actually run.
    if torch.cuda.is_available() and torch.cuda.device_count() > 0: return "cuda"
    if torch.backends.mps.is_available(): return "mps"
    return "cpu"


def block_triton_kernels():
    """Make `import fla` fail so transformers' hub-kernel decorators keep their PyTorch reference implementations.
    Triton has no CPU backend, and the decorators resolve the package once, when the backbone's modeling module is
    imported — so this must run before Checkpoint.load on a device without Triton. fla-less installs already take
    this path; CUDA keeps the package for fused_qwen35 and the hub kernels. Process-wide and fixed at decoration
    time: a process that already imported the modeling module keeps the resolution it got."""
    sys.modules["fla"] = None


def sync(device):
    """Wait for queued kernels, so wall-clock timings around a forward pass are real."""
    if device == "mps": torch.mps.synchronize()
    elif device == "cuda": torch.cuda.synchronize()


def empty_cache(device):
    if device == "mps": torch.mps.empty_cache()
    elif device == "cuda": torch.cuda.empty_cache()


def out_of_memory(e):
    """Whether a torch allocator ran out: CUDA raises torch.OutOfMemoryError, MPS a plain RuntimeError with this message.
    The MLX backend's Metal errors are neither."""
    return isinstance(e, torch.OutOfMemoryError) or isinstance(e, RuntimeError) and str(e).startswith("MPS backend out of memory")


def allocated_bytes(device):
    """Bytes currently allocated on the device (MPS) or the peak since the process started (CUDA); 0 on CPU."""
    if device == "mps": return torch.mps.current_allocated_memory()
    if device == "cuda": return torch.cuda.max_memory_allocated()
    return 0
