"""The shared layer of the fused backends (in `_fused.py`), on the CPU with a pure-torch reference backend.

The Triton and Metal kernels need a GPU, but everything around them — the differentiable ops, their
fakes, the autograd wiring and the broadcast reductions — is common code. This file exercises it
with a backend whose `forward` is plain torch and whose `backward` is autograd of that forward.
"""

import pytest
import torch
import torch.nn.functional as F

from nanodrr.camera import make_k_inv, make_rt_inv
from nanodrr.data.subject import Subject
from nanodrr.drr import _fused, renderer
from nanodrr.drr._fused import register_fused_op
from nanodrr.drr.renderer import render

B, N, S, D, H, W = 2, 6, 8, 5, 6, 7


def _forward(vol, lab, M, src, tgt, step, n_samples, n_classes, width, soft_labels):
    """Unclipped midpoint trilinear march, one class: `[B, 1, N]`."""
    t = (torch.arange(n_samples, dtype=src.dtype) + 0.5) / n_samples
    q = src[:, :, None] + t[None, None, :, None] * (tgt - src)[:, :, None]  # [B, N, S, 3] camera space
    p = torch.einsum("bij,bnsj->bnsi", M[:, :, :3], q) + M[:, None, None, :, 3]  # voxel coordinates
    size = torch.tensor([W, H, D], dtype=src.dtype)
    grid = (2 * (p + 0.5) / size - 1)[:, :, :, None]  # [B, N, S, 1, 3]
    img = F.grid_sample(vol[None, None].expand(M.shape[0], -1, -1, -1, -1), grid, align_corners=False)
    return (img[:, 0, :, :, 0].sum(dim=-1) * step)[:, None]


def _backward(go, vol, lab, M, src, tgt, step, n_samples, n_classes, width, need_gvol, need_gcam, soft_labels):
    # `torch.func.vjp`, because autograd is disabled inside a custom op's implementation
    def f(vol, M, src, tgt, step):
        return _forward(vol, lab, M, src, tgt, step, n_samples, n_classes, width, False)

    _, vjp = torch.func.vjp(f, vol, M, src.expand_as(tgt), tgt, step)
    gvol, gM, gsrc, gtgt, gstep = vjp(go.float())
    gvol = gvol if need_gvol else gM.new_empty(0)
    gcam = (gsrc, gtgt, gstep) if need_gcam else [gM.new_empty(0) for _ in range(3)]  # distinct: no aliasing
    return gvol, gM, *gcam


raymarch = register_fused_op("reference", "test_reference_raymarch", _forward, _backward)


def _inputs(src_rays=N, seed=0):
    g = torch.Generator().manual_seed(seed)
    vol = torch.rand(D, H, W, generator=g)
    M = torch.eye(4)[:3].repeat(B, 1, 1) + 0.05 * torch.randn(B, 3, 4, generator=g)
    M[:, :, 3] += torch.tensor([W / 2, H / 2, D / 2])
    src = torch.randn(B, src_rays, 3, generator=g)
    tgt = torch.randn(B, N, 3, generator=g)
    step = torch.rand(B, N, generator=g) + 0.5
    return vol, vol, M, src, tgt, step


def _op(vol, lab, M, src, tgt, step):
    return raymarch(vol, lab, M, src, tgt, step, S, 1, W, False)


@pytest.mark.parametrize("src_rays", [N, 1])
def test_op_gradients_match_autograd_of_the_forward(src_rays):
    """Includes the reduction of per-ray source gradients onto a broadcast `[B, 1, 3]` source."""
    leaves = [x.requires_grad_() for x in (_inputs(src_rays)[i].clone() for i in (0, 2, 3, 4, 5))]
    vol, M, src, tgt, step = leaves
    lab = vol.detach()
    w = torch.randn(B, 1, N, generator=torch.Generator().manual_seed(1))

    (_op(vol, lab, M, src, tgt, step) * w).sum().backward()
    op_grads = [x.grad.clone() for x in leaves]
    for x in leaves:
        x.grad = None
    (_forward(vol, lab, M, src.expand_as(tgt), tgt, step, S, 1, W, False) * w).sum().backward()

    for got, want in zip(op_grads, [x.grad for x in leaves]):
        assert got.shape == want.shape
        torch.testing.assert_close(got, want, rtol=1e-4, atol=1e-5)


def test_op_only_differentiates_what_requires_grad():
    vol, lab, M, src, tgt, step = _inputs()
    M = M.requires_grad_()
    _op(vol, lab, M, src, tgt, step).sum().backward()

    assert M.grad is not None and M.grad.shape == (B, 3, 4)
    assert all(x.grad is None for x in (vol, src, tgt, step))


def test_op_output_has_the_volume_dtype():
    vol, lab, M, src, tgt, step = _inputs()
    out = _op(vol.double(), lab.double(), M.double(), src.double(), tgt.double(), step.double())

    assert out.dtype == torch.float64 and out.shape == (B, 1, N)


def test_volume_gradient_refuses_deterministic_mode():
    vol, lab, M, src, tgt, step = _inputs()
    vol.requires_grad_()
    out = _op(vol, lab, M, src, tgt, step).sum()
    try:
        torch.use_deterministic_algorithms(True, warn_only=True)
        with pytest.raises(RuntimeError, match="nondeterministic atomics"):
            out.backward()
    finally:
        torch.use_deterministic_algorithms(False)


def test_fake_implementations_match_the_real_ones():
    """`torch.compile` relies on the fakes for shapes and dtypes."""
    vol, lab, M, src, tgt, step = _inputs()
    for x in (vol, M, src, tgt, step):
        x.requires_grad_()
    torch.library.opcheck(
        torch.ops.nanodrr.test_reference_raymarch.default, (vol, lab, M, src, tgt, step, S, 1, W, False)
    )


def _cpu_render_setup(monkeypatch):
    """Route CPU `render` calls through the reference `raymarch` custom op."""
    monkeypatch.setitem(_fused.DEVICE_BACKENDS, "cpu", "reference")
    monkeypatch.setattr(_fused, "FUSED_BACKENDS", ("reference",))
    monkeypatch.setattr(renderer, "FUSED_BACKENDS", ("reference",))
    monkeypatch.setattr(_fused, "load_backend", lambda name: raymarch)

    size = 8
    g = torch.Generator().manual_seed(0)
    ramp = torch.linspace(0.0, 1.0, size).view(1, 1, 1, 1, size).expand(1, 1, size, size, size)
    image = ramp + 0.1 * torch.rand(1, 1, size, size, size, generator=g)
    v2w = torch.eye(4, dtype=torch.float32)
    v2w[:3, 3] = -(size - 1) / 2
    subject = Subject(
        imagedata=image,
        labeldata=torch.zeros_like(image),
        voxel_to_world=v2w,
        world_to_voxel=torch.linalg.inv(v2w),
        voxel_to_grid=Subject._make_voxel_to_grid(image.shape),
        isocenter=torch.zeros(3, dtype=torch.float32),
        max_label=0,
        convert_to_mu=False,
    )
    h, w = 4, 4
    k_inv = make_k_inv(100.0, 1.0, 1.0, 0.0, 0.0, h, w)
    rt_inv = make_rt_inv(torch.tensor([[5.0, -3.0, 8.0]]), torch.tensor([[1.0, 40.0, -2.0]]), "AP", torch.zeros(3))
    sdd = torch.tensor([100.0])
    return subject, k_inv, rt_inv, sdd, h, w


@pytest.mark.parametrize("backend", ["reference", "auto"])
@pytest.mark.parametrize("zero_tangent", [False, True])
def test_forward_ad_guard_rejects_pose_tangents_on_cpu(monkeypatch, backend, zero_tangent):
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    d_rt = torch.zeros_like(rt_inv)
    if not zero_tangent:
        d_rt[0, 0, 3] = 2.0

    def f(rt):
        return render(subject, k_inv, rt, sdd, h, w, n_samples=S, backend=backend)

    with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
        torch.func.jvp(f, (rt_inv,), (d_rt,))

    with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
        torch.func.jacfwd(f)(rt_inv)

    with torch.autograd.forward_ad.dual_level():
        rt_dual = torch.autograd.forward_ad.make_dual(rt_inv, d_rt)
        with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
            f(rt_dual)


def test_forward_ad_guard_rejects_all_differentiable_inputs_on_cpu(monkeypatch):
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)

    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jvp(
            lambda k: render(subject, k, rt_inv, sdd, h, w, n_samples=S, backend="reference"),
            (k_inv,),
            (torch.zeros_like(k_inv),),
        )

    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jvp(
            lambda s: render(subject, k_inv, rt_inv, s, h, w, n_samples=S, backend="reference"),
            (sdd,),
            (torch.zeros_like(sdd),),
        )

    def render_with_vol(hu):
        subj = Subject(
            imagedata=hu,
            labeldata=subject.label,
            voxel_to_world=subject.voxel_to_world,
            world_to_voxel=subject.world_to_voxel,
            voxel_to_grid=subject.voxel_to_grid,
            isocenter=subject.isocenter,
            max_label=0,
            convert_to_mu=False,
        )
        return render(subj, k_inv, rt_inv, sdd, h, w, n_samples=S, backend="reference")

    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jvp(render_with_vol, (subject._image_hu,), (torch.zeros_like(subject._image_hu),))

    src = torch.zeros(1, 1, 3)
    tgt = torch.randn(1, h * w, 3)
    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jvp(
            lambda s: render(subject, k_inv, rt_inv, sdd, h, w, n_samples=S, src=s, tgt=tgt, backend="reference"),
            (src,),
            (torch.zeros_like(src),),
        )


def test_forward_ad_guard_holds_under_torch_compile_on_cpu(monkeypatch):
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    d_rt = torch.zeros_like(rt_inv)
    d_rt[0, 0, 3] = 2.0

    def f(rt):
        return render(subject, k_inv, rt, sdd, h, w, n_samples=S, backend="auto")

    # Ordinary forward, backward, and jvp on an unrelated tensor still work under torch.compile
    torch._dynamo.reset()
    f_fg = torch.compile(f, fullgraph=True)
    rt_req = rt_inv.clone().requires_grad_(True)
    f_fg(rt_req).sum().backward()
    assert rt_req.grad is not None

    torch._dynamo.reset()
    z = torch.tensor([1.0])
    _, dz = torch.compile(lambda z_, dz_: torch.func.jvp(lambda a: f(rt_inv) + a, (z_,), (dz_,)))(z, torch.ones_like(z))
    torch.testing.assert_close(dz, torch.ones(1, 1, h, w))

    # Warmed-up compiled `f` must not bypass the guard in jvp, jacfwd, or dual_level
    torch._dynamo.reset()
    f_c = torch.compile(f)
    assert f_c(rt_inv).shape == (1, 1, h, w)

    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jvp(f_c, (rt_inv,), (d_rt,))
    with pytest.raises(NotImplementedError, match="reference"):
        torch.func.jacfwd(f_c)(rt_inv)
    with torch.autograd.forward_ad.dual_level(), pytest.raises(NotImplementedError, match="reference"):
        f_c(torch.autograd.forward_ad.make_dual(rt_inv, d_rt))

    # Specifically guard the case where `f_c` is first traced inside `dual_level()` with a non-dual tensor
    torch._dynamo.reset()
    f_c2 = torch.compile(f)
    with torch.autograd.forward_ad.dual_level():
        assert f_c2(rt_inv).shape == (1, 1, h, w)
        rt_dual = torch.autograd.forward_ad.make_dual(rt_inv, d_rt)
        with pytest.raises(NotImplementedError, match="reference"):
            f_c2(rt_dual)

    torch._dynamo.reset()
    with pytest.raises(NotImplementedError, match="reference"):
        torch.compile(lambda rt, drt: torch.func.jvp(f, (rt,), (drt,)))(rt_inv, d_rt)
    torch._dynamo.reset()
    with pytest.raises(NotImplementedError, match="reference"):
        torch.compile(lambda rt: torch.func.jacfwd(f)(rt))(rt_inv)


def _pose_direction(rt_inv):
    d_rt = torch.zeros_like(rt_inv)
    d_rt[0, 0, 3] = 2.0
    return d_rt


@pytest.mark.parametrize("name", ["k_inv", "sdd", "rt_inv", "image"])
@pytest.mark.parametrize("backend", ["reference", "auto"])
def test_compiled_graph_traced_on_plain_inputs_rejects_dual_inputs(monkeypatch, backend, name):
    """Inside `dual_level`, Dynamo reuses a graph traced on plain tensors for dual ones and drops their
    tangents on entry, including those of `k_inv` and `sdd`, which `render` turns into rays first."""
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    inputs = {"k_inv": k_inv, "sdd": sdd, "rt_inv": rt_inv, "image": subject._image_hu}

    def f(x):
        args = {**inputs, name: x}
        subject._image_hu = args["image"]
        return render(subject, args["k_inv"], args["rt_inv"], args["sdd"], h, w, n_samples=S, backend=backend)

    x = inputs[name]
    torch._dynamo.reset()
    f_c = torch.compile(f)
    with torch.autograd.forward_ad.dual_level():
        assert f_c(x).shape == (1, 1, h, w)
        with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
            f_c(torch.autograd.forward_ad.make_dual(x, torch.ones_like(x)))


def test_nested_jvp_rejects_tangents_of_the_outer_level(monkeypatch):
    """The inner `jvp` differentiates an unrelated scalar, so only the outer level carries a pose tangent."""
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    one = torch.ones(())

    def outer(rt):
        def inner(z):
            return render(subject, k_inv, rt, sdd, h, w, n_samples=S, backend="reference") * z

        return torch.func.jvp(inner, (one,), (one,))[1]

    with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
        torch.func.jvp(outer, (rt_inv,), (_pose_direction(rt_inv),))


def test_vmap_of_render_inside_jvp(monkeypatch):
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    one = torch.ones(())
    poses = rt_inv.repeat(3, 1, 1)
    poses[:, 0, 3] += torch.arange(3.0)

    def f(rt):
        return render(subject, k_inv, rt[None], sdd, h, w, n_samples=S, backend="reference")

    # Plain poses render as usual next to an unrelated tangent
    out = torch.stack([f(rt) for rt in poses])
    _, tangent = torch.func.jvp(lambda z: torch.func.vmap(f)(poses) * z, (one,), (one,))
    torch.testing.assert_close(tangent, out)

    # Pose tangents get the actionable error, whichever way `vmap` and `jvp` nest
    d = _pose_direction(rt_inv)
    with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
        torch.func.jvp(torch.func.vmap(f), (poses,), (d.expand_as(poses),))
    with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
        torch.func.vmap(lambda v: torch.func.jvp(f, (rt_inv[0],), (v,))[1])(d)


def test_reverse_mode_gradients_are_unchanged_inside_forward_ad(monkeypatch):
    """A plain pose takes the wrapped op there; its gradient must equal that of the unwrapped op."""
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    rt = rt_inv.clone().requires_grad_()

    def grad():
        return torch.autograd.grad(render(subject, k_inv, rt, sdd, h, w, n_samples=S).square().sum(), rt)[0]

    want = grad()
    with torch.autograd.forward_ad.dual_level():
        torch.testing.assert_close(grad(), want, rtol=0, atol=0)


def test_backward_of_an_earlier_render_rejects_dual_cotangents(monkeypatch):
    """The render predates `dual_level`, so only its backward pass can see the tangent."""
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    rt = rt_inv.clone().requires_grad_()
    out = render(subject, k_inv, rt, sdd, h, w, n_samples=S)
    v = torch.ones_like(out)
    (want,) = torch.autograd.grad(out, rt, v, retain_graph=True)

    with torch.autograd.forward_ad.dual_level():
        (got,) = torch.autograd.grad(out, rt, v, retain_graph=True)
        torch.testing.assert_close(got, want, rtol=0, atol=0)
        with pytest.raises(NotImplementedError, match=r"reference.*backend='torch'"):
            torch.autograd.grad(out, rt, torch.autograd.forward_ad.make_dual(v, v))


@pytest.mark.skipif(not _fused.DYNAMO_TRACES_JVP, reason="dynamo cannot trace custom jvp rules before PyTorch 2.16")
def test_fullgraph_compile_with_an_unrelated_tangent(monkeypatch):
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)

    def f(z, rt):
        return torch.func.jvp(
            lambda a: render(subject, k_inv, rt, sdd, h, w, n_samples=S, backend="auto") * a, (z,), (z,)
        )

    z = torch.ones(1)
    torch._dynamo.reset()
    f_c = torch.compile(f, fullgraph=True)
    for got, want in zip(f_c(z, rt_inv), f(z, rt_inv)):
        torch.testing.assert_close(got, want)


def test_fullgraph_compile_inside_dual_level_is_an_error(monkeypatch):
    """The check on raw inputs needs a graph break: an error, never a silently dropped tangent."""
    subject, k_inv, rt_inv, sdd, h, w = _cpu_render_setup(monkeypatch)
    torch._dynamo.reset()
    f_c = torch.compile(lambda rt: render(subject, k_inv, rt, sdd, h, w, n_samples=S), fullgraph=True)
    with torch.autograd.forward_ad.dual_level(), pytest.raises(torch._dynamo.exc.Unsupported):
        f_c(rt_inv)
