"""Training-only optimizations for the pinned Anima backend."""

import hashlib
import inspect
import os
import textwrap
from collections import OrderedDict
from pathlib import Path

import torch


def log(message):
    print("[Anima Fast] " + message, flush=True)


def install_rope(models, kernels):
    original = models._apply_rotary_pos_emb_base
    cached = None

    def apply(t, freqs, start_positions=None, tensor_format="sbhd", interleaved=False):
        nonlocal cached
        if (
            tensor_format != "bshd"
            or interleaved
            or start_positions is not None
            or not t.is_cuda
            or freqs.requires_grad
            or freqs.is_inference()
            or t.ndim != 4
            or freqs.shape != (t.shape[1], 1, 1, t.shape[-1])
        ):
            return original(t, freqs, start_positions, tensor_format, interleaved)
        if (
            cached is None
            or cached[0] is not freqs
            or cached[1:3] != (freqs._version, t.dtype)
        ):
            angles = freqs.transpose(0, 1)
            cached = (
                freqs,
                freqs._version,
                t.dtype,
                angles.cos().to(t.dtype),
                angles.sin().to(t.dtype),
            )
        cos, sin = cached[-2:]
        if (
            kernels
            and t.dtype == torch.bfloat16
            and 0 < t.numel() < 2**31
            and t.is_contiguous()
            and t.shape[-1] in (64, 128)
            and cos.is_contiguous()
            and sin.is_contiguous()
        ):
            return kernels.rotate(t, cos, sin)
        return t * cos + models._rotate_half(t, False) * sin

    models._apply_rotary_pos_emb_base = apply


def install_lora(lora):
    # Preserve the upstream dropout draws and their order, including zero probabilities.
    forward = lora.LoRAModule.forward
    source = textwrap.dedent(inspect.getsource(forward))
    line = "return org_forwarded + lx * self.multiplier * scale"
    if source.count(line) != 1:
        return
    body = (
        """if isinstance(self.multiplier, (float, int)) and self.multiplier == 1 and isinstance(scale, (int, float)):
        if scale == 1:
            return org_forwarded + lx
        return org_forwarded + lx * scale
    """
        + line
    )
    namespace = {}
    exec(
        compile(source.replace(line, body), forward.__code__.co_filename, "exec"),
        forward.__globals__,
        namespace,
    )
    lora.LoRAModule.forward = namespace["forward"]


def fingerprint(tensor):
    if tensor is None:
        return None
    raw = tensor.detach().contiguous().view(torch.uint8).cpu().numpy()
    return tensor.shape, tensor.dtype, hashlib.blake2b(raw, digest_size=20).digest()


def install_adapter(models):
    original = models.LLMAdapter.forward
    cache = OrderedDict()
    used = 0
    limit = 256 * 1024**2
    reported = False

    def forward(
        self,
        source_hidden_states,
        target_input_ids,
        target_attention_mask=None,
        source_attention_mask=None,
    ):
        nonlocal used, reported
        x = source_hidden_states
        inputs = (x, target_input_ids, target_attention_mask, source_attention_mask)
        if (
            not self.training
            or not x.is_cuda
            or not x.is_leaf
            or torch.is_inference_mode_enabled()
        ):
            return original(self, *inputs)
        params = tuple(self.parameters())
        if any(p.requires_grad or p.is_inference() for p in params):
            return original(self, *inputs)
        # Only enabled for frozen cached text. Checkpointing marks the cached leaf
        # requires_grad even though there is no trainable encoder upstream.
        key = (
            self,
            tuple((id(p), p._version) for p in params),
            x.device,
            torch.is_autocast_enabled("cuda"),
            torch.get_autocast_dtype("cuda"),
            tuple(map(fingerprint, inputs)),
        )
        if key in cache:
            cache.move_to_end(key)
            if not reported:
                log("Frozen LLM adapter cache hit")
                reported = True
            return cache[key].to(x.device)
        with torch.no_grad():
            result = original(self, *inputs)
        size = result.numel() * result.element_size()
        if size <= limit:
            while cache and (used + size > limit or len(cache) >= 512):
                old = cache.popitem(last=False)[1]
                used -= old.numel() * old.element_size()
            cache[key] = result.cpu()
            used += size
        return result

    models.LLMAdapter.forward = forward


def install(config):
    if os.getenv("ANIMA_FAST", "1") == "0" or config.get("compile"):
        return
    from library import anima_models as models
    from networks import lora_anima

    # The cache bypasses gradients through the frozen adapter. Limit it to the
    # reviewed backend, whose adapter has no training-time stochastic operations.
    source = Path(models.__file__).read_text(encoding="utf-8-sig").encode()
    if hashlib.sha256(source).hexdigest() != (
        "b463e8dbd2b6f213e224e89487b04a96776f29dc01f0112f8e0b62a2bf89149d"
    ):
        log("Using standard training for this sd-scripts version")
        return

    kernels = None
    if torch.cuda.is_available() and torch.cuda.get_device_capability() == (8, 9):
        try:
            import anima_kernels

            if anima_kernels.probe():
                kernels = anima_kernels
        except Exception as exc:
            log(f"Using PyTorch operations ({exc})")
    install_rope(models, kernels)
    install_lora(lora_anima)
    if kernels:
        kernels.install_norm(models)
        log("Triton RoPE and RMSNorm enabled")
    if (
        config.get("network_train_unet_only")
        and config.get("cache_text_encoder_outputs")
        and not any(
            str(arg).startswith("train_llm_adapter=")
            for arg in config.get("network_args", [])
        )
    ):
        install_adapter(models)
    log("RoPE cache and LoRA fast path enabled")
