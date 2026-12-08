"""Memory fixes that let two bigger readers, Gemma 4 E4B (r9) and Nemotron 3 Nano 4B (r10), run on our 16 GB GPU.

Group members: Madhumita Kolukuluri, Swapnanil Bala and Anupama Kolsur (CS6120, prompt compression on HotpotQA)

Without them, long prompts need far more GPU memory than they should. The notebook (Section 9) applies the fixes
only to these two model types, so runs r1-r8 keep exactly the code they ran with. None of them change the maths:
the answers are the same up to float rounding (check() compares the two Mamba versions).

1. Attention (both models). This Windows build of PyTorch has no flash-attention kernel. For a prompt without
   padding, transformers lets PyTorch handle the shared key/value heads itself (enable_gqa=True), and PyTorch
   then falls back to a plain kernel that builds the whole attention matrix: 5.5 GB for one 3,900-token prompt
   with Nemotron. With the fix, transformers repeats those heads itself (about 40 MB extra) and PyTorch uses its
   memory-efficient kernel.
2. Mamba layers (Nemotron only). Nemotron mixes attention with Mamba layers. If the fast Triton kernels of
   mamba_ssm are installed (see below), they are used. Otherwise transformers' reference version builds huge
   6-dimensional tensors (18 GB for one 1,500-token prompt), so mamba2_chunk_scan_lowmem does the same maths
   with einsum and never builds them.

Installing the Mamba kernels on Windows. mamba_ssm normally needs the CUDA toolkit to build its CUDA extension,
but Nemotron only needs two of its kernels, the chunk scan (reading the prompt) and the state update (each new
token), and both are written in Triton. So the package is installed without the CUDA build, and only those two
kernels are loaded (Git Bash; triton-windows 3.7 matches PyTorch 2.11):

    py -3.12 -m pip install "triton-windows<3.8" einops
    MAMBA_SKIP_CUDA_BUILD=TRUE MAMBA_FORCE_BUILD=TRUE py -3.12 -m pip install --no-deps --no-build-isolation mamba-ssm==2.3.2.post1

On 80 prompts the kernels were 1.5 times faster than the low-memory scan and peaked 2.5 GB lower, with the same
answer for 79 of them (the other one changed through bf16 rounding).

Output: nothing on disk; it patches the loaded reader in memory.
Where it fits: the notebook's Section 9 (the answer test) calls apply() right after loading the reader. It only
acts on Gemma 4 (r9) and Nemotron (r10).
"""
import functools
import importlib.util
import inspect
import sys
import types

import torch
import torch.nn.functional as F
from transformers.integrations import sdpa_attention

MODEL_TYPES = {"gemma4", "nemotron_h"}  # the readers these fixes are for


# ---- Fix 2, fallback: the low-memory Mamba2 scan ----

# Used when the mamba_ssm kernels aren't installed: the same result as transformers, with far less memory
def mamba2_chunk_scan_lowmem(hidden_states, dt, A, B, C, chunk_size, D=None, dt_bias=None, initial_states=None,
                             dt_softplus=False, dt_limit=(0.0, float("inf")), return_final_states=False, **kwargs):
    # Same steps and names as transformers' mamba2_chunk_scan (models/nemotron_h); only the contractions use einsum
    from transformers.models.nemotron_h import modeling_nemotron_h as nh
    batch_size, sequence_length, num_heads, head_dim = hidden_states.shape
    num_groups = B.shape[2]

    # Per-token step sizes, prepared exactly as in transformers
    if dt_bias is not None:
        dt = dt + dt_bias.to(dt.dtype)
    if dt_softplus:
        dt = F.softplus(dt)
    dt = torch.clamp(dt, min=dt_limit[0], max=dt_limit[1])

    hidden_states = hidden_states.float()
    B = B.float().repeat_interleave(num_heads // num_groups, dim=2, output_size=num_heads)
    C = C.float().repeat_interleave(num_heads // num_groups, dim=2, output_size=num_heads)

    pad_size = (chunk_size - sequence_length % chunk_size) % chunk_size  # pad the prompt to a whole number of chunks
    D_residual = None
    if D is not None:
        D_residual = D[..., None] * nh.pad_tensor_by_size(hidden_states, pad_size)

    hidden_states = hidden_states * dt[..., None].float()
    A = A.to(hidden_states.dtype) * dt.float()
    hidden_states, A, B, C = [nh.reshape_into_chunks(t, pad_size, chunk_size) for t in (hidden_states, A, B, C)]
    # shapes: hidden_states (b, c, l, h, p), B and C (b, c, l, h, n), A (b, c, l, h)

    A = A.permute(0, 3, 1, 2)  # (b, h, c, l)
    A_cumsum = torch.cumsum(A, dim=-1)

    # 1. Output within each chunk (diagonal blocks)
    L = torch.exp(nh.segment_sum(A))                          # (b, h, c, l, s)
    G = torch.einsum("bclhn,bcshn->bclsh", C, B)              # (b, c, l, s, h)
    M = G * L.permute(0, 2, 3, 4, 1)                          # (b, c, l, s, h)
    Y_diag = torch.einsum("bclsh,bcshp->bclhp", M, hidden_states)

    # 2. State at the end of each chunk
    decay_states = torch.exp(A_cumsum[:, :, :, -1:] - A_cumsum)  # (b, h, c, l)
    B_decay = B * decay_states.permute(0, 2, 3, 1)[..., None]     # (b, c, l, h, n)
    states = torch.einsum("bclhn,bclhp->bchpn", B_decay, hidden_states)

    # 3. Recurrence between chunks
    previous_states = (initial_states[:, None].to(dtype=states.dtype, device=states.device)
                       if initial_states is not None else torch.zeros_like(states[:, :1]))
    states = torch.cat([previous_states, states], dim=1)       # (b, c+1, h, p, n)
    decay_chunk = torch.exp(nh.segment_sum(F.pad(A_cumsum[:, :, :, -1], (1, 0)))).transpose(1, 3)  # (b, i, j, h)
    new_states = torch.einsum("bijh,bihpn->bjhpn", decay_chunk, states)
    states, final_state = new_states[:, :-1], new_states[:, -1]

    # 4. State to output within each chunk (off-diagonal blocks)
    state_decay_out = torch.exp(A_cumsum)                      # (b, h, c, l)
    Y_off = torch.einsum("bclhn,bchpn->bclhp", C, states) * state_decay_out.permute(0, 2, 3, 1)[..., None]

    output = (Y_diag + Y_off).reshape(batch_size, -1, num_heads, head_dim)
    if D_residual is not None:
        output = output + D_residual
    if pad_size > 0:
        output = output[:, :sequence_length]
    return (output, final_state) if return_final_states else output


# ---- Fix 2: the fast Triton kernels of mamba_ssm, when they are installed ----

def mamba_triton_kernels():
    """mamba_ssm's Triton chunk scan and state update, or None if they can't be loaded here."""
    spec = importlib.util.find_spec("mamba_ssm")
    if spec is None or importlib.util.find_spec("triton") is None:
        return None
    if importlib.util.find_spec("selective_scan_cuda") is None:
        # Without its CUDA extension the package's __init__ fails, so load it as an empty package: only the
        # submodules below run. Drop what an earlier failed import left behind (transformers tries it once).
        for name in [n for n in sys.modules if n == "mamba_ssm" or n.startswith("mamba_ssm.")]:
            del sys.modules[name]
        package = types.ModuleType("mamba_ssm")
        package.__path__ = list(spec.submodule_search_locations)
        sys.modules["mamba_ssm"] = package
    try:
        from mamba_ssm.ops.triton.selective_state_update import selective_state_update
        from mamba_ssm.ops.triton.ssd_combined import mamba_chunk_scan_combined
    except Exception as error:
        print(f"mamba_ssm Triton kernels not usable ({type(error).__name__}: {error})")
        return None
    return mamba_chunk_scan_combined, selective_state_update


# Wrap a kernel so it ignores keyword arguments it doesn't take
def keep_known_kwargs(kernel):
    # As transformers does for these kernels: pass on only the keyword arguments the kernel takes
    params = set(inspect.signature(kernel).parameters)

    @functools.wraps(kernel)
    def call(*args, **kwargs):
        return kernel(*args, **{k: v for k, v in kwargs.items() if k in params})
    return call


# ---- Applying the fixes (the notebook calls this in Section 9) ----

def apply(model_type):
    """Apply the fixes this model type needs; returns a short description of what was changed."""
    applied = []
    if model_type not in MODEL_TYPES:
        return applied
    # Fix 1: without a flash-attention kernel, transformers repeats the key/value heads itself
    if not torch.backends.cuda.is_flash_attention_available():
        sdpa_attention.use_gqa_in_sdpa = lambda *args, **kwargs: False
        applied.append("attention repeats the key/value heads (no flash kernel here)")
    # Fix 2: the Mamba layers get the fast kernels if possible, else the low-memory scan
    if model_type == "nemotron_h":
        from transformers.models.nemotron_h import modeling_nemotron_h as nh
        kernels = mamba_triton_kernels()
        if kernels:
            chunk_scan, state_update = kernels
            nh.mamba2_chunk_scan = keep_known_kwargs(chunk_scan)
            nh.mamba2_selective_state_update = keep_known_kwargs(state_update)
            applied.append("Mamba layers use the Triton kernels of mamba_ssm")
        else:
            nh.mamba2_chunk_scan = mamba2_chunk_scan_lowmem
            applied.append("Mamba layers use the low-memory scan (no mamba_ssm kernels here)")
    return applied


# ---- Self-check: py -3.12 reader_memory_fixes.py ----

@torch.no_grad()
def check(seed=0):
    """Largest difference between transformers' Mamba2 fallback and the low-memory scan on small random inputs."""
    from transformers.models.nemotron_h import modeling_nemotron_h as nh
    original = nh.mamba2_chunk_scan if nh.mamba2_chunk_scan is not mamba2_chunk_scan_lowmem else None
    assert original is not None, "run check() before apply()"
    g = torch.Generator().manual_seed(seed)
    b, s, h, p, groups, n, chunk = 2, 70, 4, 8, 2, 16, 32
    args = dict(hidden_states=torch.randn(b, s, h, p, generator=g), dt=torch.rand(b, s, h, generator=g),
                A=-torch.rand(h, generator=g), B=torch.randn(b, s, groups, n, generator=g),
                C=torch.randn(b, s, groups, n, generator=g), chunk_size=chunk, D=torch.randn(h, generator=g),
                dt_bias=torch.randn(h, generator=g), initial_states=torch.randn(b, h, p, n, generator=g),
                dt_softplus=True, return_final_states=True)
    out_a, state_a = original(**args)
    out_b, state_b = mamba2_chunk_scan_lowmem(**args)
    return max((out_a - out_b).abs().max().item(), (state_a - state_b).abs().max().item())


if __name__ == "__main__":
    print("largest difference from transformers' Mamba2 fallback:", [f"{check(seed):.1e}" for seed in range(5)])
