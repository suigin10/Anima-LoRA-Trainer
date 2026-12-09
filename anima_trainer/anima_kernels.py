"""Optional SM89 kernels. Inputs are dense BF16 tensors with frozen norm weights."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rounded(value):
    # BF16 round-to-nearest-even at the same boundaries as eager PyTorch.
    bits = value.to(tl.uint32, bitcast=True)
    bits = (bits + 0x7fff + ((bits >> 16) & 1)) & 0xffff0000
    return bits.to(tl.float32, bitcast=True)


@triton.jit
def _rope(X, C, S, Y, rows, seq, heads, D: tl.constexpr, BACK: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, D // 2)
    offset = row[:, None] * D + col[None, :]
    pos = ((row // heads) % seq)[:, None] * D + col[None, :]
    mask = row[:, None] < rows
    a = tl.load(X + offset, mask, 0.0).to(tl.float32)
    b = tl.load(X + offset + D // 2, mask, 0.0).to(tl.float32)
    ca = tl.load(C + pos).to(tl.float32)
    cb = tl.load(C + pos + D // 2).to(tl.float32)
    sa = tl.load(S + pos).to(tl.float32)
    sb = tl.load(S + pos + D // 2).to(tl.float32)
    if BACK:
        sa, sb = -sb, -sa
    left = _rounded(a * ca) - _rounded(b * sa)
    right = _rounded(b * cb) + _rounded(a * sb)
    tl.store(Y + offset, left, mask)
    tl.store(Y + offset + D // 2, right, mask)


def _rotate(x, c, s, back):
    y = torch.empty_like(x)
    _, seq, heads, d = x.shape
    rows = x.numel() // d
    _rope[(triton.cdiv(rows, 8),)](x, c, s, y, rows, seq, heads, d, back)
    return y


class Rotary(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, c, s):
        ctx.save_for_backward(c, s)
        return _rotate(x, c, s, False)

    @staticmethod
    def backward(ctx, dy):
        c, s = ctx.saved_tensors
        return _rotate(dy.contiguous(), c, s, True), None, None


rotate = Rotary.apply


@triton.jit
def _norm(X, W, G, Y, rows, eps, D: tl.constexpr, BACK: tl.constexpr):
    row = tl.program_id(0) * 8 + tl.arange(0, 8)
    col = tl.arange(0, D)
    index = row[:, None] * D + col[None, :]
    mask = row[:, None] < rows
    x = tl.load(X + index, mask, 0.0).to(tl.float32)
    w = tl.load(W + col).to(tl.float32)
    inv = tl.rsqrt(tl.sum(x * x, 1) / D + eps)
    z = x * inv[:, None]
    if BACK:
        dy = tl.load(G + index, mask, 0.0).to(tl.float32)
        dz = _rounded(dy * w[None, :])
        out = (dz - z * (tl.sum(dz * z, 1) / D)[:, None]) * inv[:, None]
    else:
        out = _rounded(z) * w[None, :]
    tl.store(Y + index, out, mask)


def _rms(x, w, eps, grad=None):
    y = torch.empty_like(x)
    d = x.shape[-1]
    n = x.numel() // d
    _norm[(triton.cdiv(n, 8),)](
        x, w, x if grad is None else grad, y, n, eps, d, grad is not None
    )
    return y


class Norm(torch.autograd.Function):
    @staticmethod
    def forward(ctx, x, w, eps):
        ctx.save_for_backward(x, w)
        ctx.eps = eps
        return _rms(x, w, eps)

    @staticmethod
    def backward(ctx, dy):
        x, w = ctx.saved_tensors
        return _rms(x, w, ctx.eps, dy.contiguous()), None, None


def install_norm(models):
    original = models.RMSNorm.forward

    def forward(self, x):
        w = self.weight
        if (
            x.is_cuda
            and x.dtype == w.dtype == torch.bfloat16
            and w.device == x.device
            and x.is_contiguous()
            and w.is_contiguous()
            and not w.requires_grad
            and x.shape[-1] in (64, 128)
            and w.shape == (x.shape[-1],)
            and 0 < x.numel() < 2**31
        ):
            return Norm.apply(x, w, self.eps)
        return original(self, x)

    models.RMSNorm.forward = forward


def probe():
    for d in (64, 128):
        x = torch.ones((1, 3, 3, d), device="cuda", dtype=torch.bfloat16)
        c = x[:, :, :1].contiguous()
        w = x[0, 0, 0]
        for back in (False, True):
            _rotate(x, c, c, back)
            _rms(x, w, 1e-6, x if back else None)
    return True
