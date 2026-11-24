"""LSS-inspired multi-camera lift-splat-shoot BEV model with ego-warped ConvGRU fusion (P3 design).

Status: DESIGN + CODE, UNTRAINED. Executed on CPU with torch 2.14.1+cpu (P25-E): tests/test_torch_models.py and
training/shape_check.py. Random initialisation only. No pretrained weights. No claim of performance.

Pipeline (per frame t = 0..T-1, cameras i = 1..N)
    images[t, i]  (3, 144, 256)
      -> shared backbone (stride 8) -> 1x1 neck -> context C=64 and depth logits D=48
      -> depth prob = softmax_D(logits);  frustum feature = prob[d] * context   (C, D, 18, 32)
      -> lift: geometry precomputed in NUMPY with geometry.projection.unproject and
         geometry.frames.transform_points (T_ego_cam from calibration), then indexed to BEV cells
         with geometry.warp.BevGridSpec.metric_to_index
      -> splat: scatter-add into the BEV grid (C, 240, 160) @ 0.25 m
      -> BEV encoder (3x3, stride 2) -> (32, 120, 80) @ 0.5 m
      -> temporal fusion: hidden state h_{t-1} ego-warped with geometry.warp grids, ConvGRU update
      -> heads at (120, 80), bilinear x2 to (240, 160):
         drivable logit, dynamic-occupancy logit, semantic-occupancy logits (K), uncertainty logit

P3-G0 additions (default behaviour unchanged, parameter count 142,219 unchanged; see docs/P3_LSS_AUDIT.md):
    * ``forward_with_aux(images, scatter_index, warp_grids)``: forward + ``depth_logits``/``depth_prob``
      (B, T, N, D, Hf, Wf) and ``warp_valid`` (B, T-1, 1, R_s, C_s) bool. ``forward`` keeps the P26 contract.
    * ``LSSBEV(warp_impl="gather")`` and ``LSSBEV(head_upsample="fixed_conv")``: CUDA-deterministic-friendly
      equivalents (CPU-verified against the defaults). The defaults are unchanged.
    * Helpers ``bilinear_warp_gather``, ``bilinear_upsample2x_fixed``, ``LSSBEV.warp_validity``.
    * Optional heads/losses and the depth-bin target helper live in ``models/p3_heads.py``.

Torch is imported GUARDED: importing this module never fails without torch; constructing a model does.
Parameter counts are mirrored analytically in training/budget.py (lss_bev_budget). A torch-gated test
compares the two when torch is installed.

NumPy helpers (no torch needed) are at the top of this file and are unit-testable.
"""

from __future__ import annotations

from typing import Any, Mapping, Sequence, Tuple

import numpy as np

from ..geometry.frames import invert, transform_points
from ..geometry.projection import unproject
from ..geometry.warp import BevGridSpec

__all__ = [
    "TORCH_AVAILABLE",
    "scale_intrinsics",
    "depth_bin_values",
    "lift_scatter_index",
    "ego_warp_grid",
    "bilinear_warp_gather",
    "bilinear_upsample2x_fixed",
    "LSSBEV",
    "ConvGRUCell",
]

try:  # guarded: this module must import without torch
    import torch
    import torch.nn.functional as F
    from torch import nn

    TORCH_AVAILABLE = True
except Exception:  # pragma: no cover - depends on environment
    torch = None  # type: ignore[assignment]
    F = None  # type: ignore[assignment]
    nn = None  # type: ignore[assignment]
    TORCH_AVAILABLE = False

_Base = nn.Module if TORCH_AVAILABLE else object


# ---------------------------------------------------------------------------------------------
# NumPy geometry (reuses openrealityview.geometry)
# ---------------------------------------------------------------------------------------------

def scale_intrinsics(K: np.ndarray, src_wh: Tuple[int, int], dst_wh: Tuple[int, int]) -> np.ndarray:
    """Intrinsics for an image resized from ``src_wh`` to ``dst_wh`` (pixel-centre convention).

    Pixel centres map as ``u' = (u + 0.5) * sx - 0.5`` so the principal point stays on the same
    physical point of the scene.
    """
    K = np.asarray(K, dtype=float).copy()
    sw, sh = src_wh
    dw, dh = dst_wh
    sx, sy = dw / sw, dh / sh
    K[0, 0] *= sx
    K[1, 1] *= sy
    K[0, 2] = (K[0, 2] + 0.5) * sx - 0.5
    K[1, 2] = (K[1, 2] + 0.5) * sy - 0.5
    return K


def depth_bin_values(min_m: float, max_m: float, num_bins: int) -> np.ndarray:
    """Uniform depth hypotheses (bin centres) for the depth distribution, metres."""
    if num_bins < 2 or not (0 < min_m < max_m):
        raise ValueError("need num_bins >= 2 and 0 < min < max")
    return np.linspace(min_m, max_m, num_bins)


def lift_scatter_index(rig: Any, camera_names: Sequence[str], bev_spec: BevGridSpec,
                       feat_hw: Tuple[int, int], net_image_hw: Tuple[int, int],
                       depth_values: np.ndarray) -> np.ndarray:
    """Flat BEV index for every (camera, depth bin, feature cell): shape (N, D, Hf, Wf) int64.

    Entries outside the BEV grid hold the dummy index ``rows * cols`` (dropped after splatting).
    Points are computed as in geometry/projection.py::chain_pixels_to_virtual:
    ``q_c = unproject(uv, d, K_net)``, ``q_ego = T_ego_cam @ q_c``, then the planar BEV index.
    """
    Hf, Wf = feat_hw
    Hn, Wn = net_image_hw
    rows, cols = bev_spec.rows, bev_spec.cols
    dummy = rows * cols
    # Feature cell c has its receptive-field centre at network pixel c * stride (pixel-index convention, the
    # same convention as K_from_fov). For the k3/s2/p1 chain of the backbone this is exact: measured centroid of
    # the input-gradient map is 8c within 0.5 px (tests/test_torch_models.py::test_feature_cell_receptive_field).
    # The earlier (c + 0.5) * stride - 0.5 placed every cell 3.5 px off, about 0.23 m at 10 m.
    sy, sx = Hn / Hf, Wn / Wf
    v = np.arange(Hf) * sy
    u = np.arange(Wf) * sx
    uu, vv = np.meshgrid(u, v)
    uv = np.stack([uu.reshape(-1), vv.reshape(-1)], axis=-1)
    D = len(depth_values)
    out = np.full((len(camera_names), D, Hf, Wf), dummy, dtype=np.int64)
    for i, name in enumerate(camera_names):
        cam = rig[name]
        K_net = scale_intrinsics(cam.K, (cam.width, cam.height), (Wn, Hn))
        T_ego_cam = np.asarray(cam.T_ego_cam, dtype=float)
        for d_idx, d in enumerate(depth_values):
            pts_cam = unproject(uv, float(d), K_net)
            pts_ego = transform_points(T_ego_cam, pts_cam)
            row, col, inside = bev_spec.metric_to_index(pts_ego[:, 0], pts_ego[:, 1])
            flat = np.where(inside, row * cols + col, dummy)
            out[i, d_idx] = flat.reshape(Hf, Wf)
    return out


def ego_warp_grid(state_spec: BevGridSpec, T_egot_egoprev: np.ndarray) -> np.ndarray:
    """Normalised ``grid_sample`` grid (align_corners=False) mapping CURRENT state cells to PREVIOUS state.

    Returns (rows, cols, 2) float32 where ``[...,0]`` is x (column) and ``[...,1]`` is y (row) in [-1, 1].
    Cells whose source falls outside the previous grid sample zeros in ``grid_sample`` (padding_mode='zeros').
    Mirrors geometry/warp.py::warp_bev (backward mapping, planar, z dropped).
    """
    centers = state_spec.centers().reshape(-1, 2)
    pts_t = np.column_stack([centers, np.zeros(len(centers))])
    pts_prev = transform_points(invert(T_egot_egoprev), pts_t)
    row_f, col_f = state_spec.metric_to_continuous(pts_prev[:, 0], pts_prev[:, 1])
    R, C = state_spec.shape
    x = (col_f + 0.5) / C * 2.0 - 1.0
    y = (row_f + 0.5) / R * 2.0 - 1.0
    return np.stack([x, y], axis=-1).reshape(R, C, 2).astype(np.float32)


# ---------------------------------------------------------------------------------------------
# torch model (guarded)
# ---------------------------------------------------------------------------------------------

def _require_torch() -> None:
    if not TORCH_AVAILABLE:
        raise ImportError(
            "LSS-BEV needs torch, which is NOT installed in this environment. Installing torch is an approval "
            "item (docs/RUN_APPROVAL.md). The numpy geometry helpers in this module work without torch."
        )


class ConvBNReLU(_Base):
    def __init__(self, cin: int, cout: int, stride: int = 1):
        _require_torch()
        super().__init__()
        self.conv = nn.Conv2d(cin, cout, 3, stride=stride, padding=1, bias=False)
        self.bn = nn.BatchNorm2d(cout)

    def forward(self, x: Any) -> Any:
        return F.relu(self.bn(self.conv(x)))


class ConvGRUCell(_Base):
    """Convolutional GRU: h' = (1-z) h + z q, gates from concat(x, h), 3x3 kernels."""

    def __init__(self, cin: int, hidden: int, k: int = 3):
        _require_torch()
        super().__init__()
        self.hidden = hidden
        self.convz = nn.Conv2d(cin + hidden, hidden, k, padding=k // 2)
        self.convr = nn.Conv2d(cin + hidden, hidden, k, padding=k // 2)
        self.convq = nn.Conv2d(cin + hidden, hidden, k, padding=k // 2)

    def forward(self, x: Any, h: Any) -> Any:
        xh = torch.cat([x, h], dim=1)
        z = torch.sigmoid(self.convz(xh))
        r = torch.sigmoid(self.convr(xh))
        q = torch.tanh(self.convq(torch.cat([x, r * h], dim=1)))
        return (1.0 - z) * h + z * q


def bilinear_warp_gather(h: Any, grid: Any) -> Any:
    """Gather-based equivalent of ``F.grid_sample(h, grid, "bilinear", "zeros", align_corners=False)``.

    Why it exists: ``grid_sample`` backward on CUDA is NON-deterministic and raises under
    ``torch.use_deterministic_algorithms(True)`` (torch 2.14 docs). This version uses only ``gather``, whose backward
    (``scatter_add``) is listed as deterministic. It is NOT the default; ``LSSBEV(warp_impl="gather")`` selects it.

    Args:
        h: (B, C, H, W) source features.
        grid: (B, R, Q, 2) normalised ``(x, y)`` sampling locations in [-1, 1] (x = column, y = row).
    Returns:
        (B, C, R, Q). Samples outside the source contribute zero, as with ``padding_mode="zeros"``.
    """
    B, C, H, W = h.shape
    _, R, Q, _ = grid.shape
    x = (grid[..., 0].to(h.dtype) + 1.0) * W / 2.0 - 0.5     # pixel-index coordinates (align_corners=False)
    y = (grid[..., 1].to(h.dtype) + 1.0) * H / 2.0 - 0.5
    x0f, y0f = torch.floor(x), torch.floor(y)
    wx, wy = x - x0f, y - y0f
    flat = h.reshape(B, C, H * W)
    out = h.new_zeros(B, C, R, Q)
    for dy, dx, w in ((0, 0, (1 - wy) * (1 - wx)), (0, 1, (1 - wy) * wx),
                      (1, 0, wy * (1 - wx)), (1, 1, wy * wx)):
        xi = x0f + dx
        yi = y0f + dy
        inside = ((xi >= 0) & (xi <= W - 1) & (yi >= 0) & (yi <= H - 1)).to(h.dtype)
        idx = (yi.clamp(0, H - 1) * W + xi.clamp(0, W - 1)).long().reshape(B, 1, R * Q).expand(B, C, R * Q)
        vals = torch.gather(flat, 2, idx).reshape(B, C, R, Q)
        out = out + vals * (w * inside).unsqueeze(1)
    return out


def bilinear_upsample2x_fixed(x: Any) -> Any:
    """Exact equivalent of ``F.interpolate(x, scale_factor=2, mode="bilinear", align_corners=False)`` built from
    ReplicationPad2d + a FIXED depthwise ConvTranspose2d (stride 2, kernel 4) + crop. No parameters.

    Why: ``interpolate`` bilinear backward on CUDA raises under ``use_deterministic_algorithms(True)`` (torch 2.14
    docs); replication pad and conv_transpose2d are listed as deterministic. Verified equal on CPU in
    tests/test_p3_model.py::test_H1 (max abs diff about 1e-7).

    Args: x (B, C, H, W). Returns (B, C, 2H, 2W).
    """
    B, C, H, W = x.shape
    k = torch.tensor([0.25, 0.75, 0.75, 0.25], dtype=x.dtype, device=x.device)
    kern = (k[:, None] * k[None, :]).expand(C, 1, 4, 4).contiguous()
    xp = F.pad(x, (1, 1, 1, 1), mode="replicate")
    y = F.conv_transpose2d(xp, kern, stride=2, padding=0, groups=C)
    return y[:, :, 3:3 + 2 * H, 3:3 + 2 * W]


class LSSBEV(_Base):
    """Multi-camera lift-splat BEV model. See the module docstring for shapes and the pipeline.

    Args:
        num_cams: number of cameras N (6).
        bev_rows, bev_cols: BEV grid at 0.25 m for the splat (240, 160).
        feat_hw: per-camera feature map (18, 32) for a 144x256 input at stride 8.
        backbone_channels: (stem, block1, block2, block3) widths.
        depth_bins: D.
        context_channels: C (lifted feature channels).
        bev_channels: BEV encoder output = GRU input channels.
        bev_stride: BEV state stride relative to the splat grid (2 => 120 x 80).
        gru_hidden: ConvGRU hidden channels.
        semantic_classes: K.
    """

    def __init__(self, num_cams: int = 6, bev_rows: int = 240, bev_cols: int = 160,
                 feat_hw: Tuple[int, int] = (18, 32), backbone_channels: Sequence[int] = (16, 32, 64, 64),
                 depth_bins: int = 48, context_channels: int = 64, bev_channels: int = 32,
                 bev_stride: int = 2, gru_hidden: int = 32, semantic_classes: int = 8,
                 warp_impl: str = "grid_sample", head_upsample: str = "interpolate"):
        _require_torch()
        super().__init__()
        if warp_impl not in ("grid_sample", "gather"):
            raise ValueError("warp_impl must be 'grid_sample' (default) or 'gather' (deterministic on CUDA)")
        if head_upsample not in ("interpolate", "fixed_conv"):
            raise ValueError("head_upsample must be 'interpolate' (default) or 'fixed_conv' (deterministic on CUDA)")
        self.warp_impl = warp_impl
        self.head_upsample = head_upsample
        c1, c2, c3, c4 = backbone_channels
        self.num_cams = num_cams
        self.bev_rows, self.bev_cols = bev_rows, bev_cols
        self.feat_hw = tuple(feat_hw)
        self.depth_bins = depth_bins
        self.context_channels = context_channels
        self.bev_stride = bev_stride
        self.gru_hidden = gru_hidden
        self.semantic_classes = semantic_classes
        self.head_channels = 1 + 1 + semantic_classes + 1  # drivable, dynamic, semantic, uncertainty
        # image backbone (shared across cameras and frames)
        self.stem = ConvBNReLU(3, c1, stride=2)
        self.block1 = ConvBNReLU(c1, c2, stride=2)
        self.block2 = ConvBNReLU(c2, c3, stride=2)
        self.block3 = ConvBNReLU(c3, c4, stride=1)
        self.neck = nn.Conv2d(c4, context_channels + depth_bins, 1)
        # BEV encoder + temporal fusion + heads
        self.bev_enc = ConvBNReLU(context_channels, bev_channels, stride=bev_stride)
        self.gru = ConvGRUCell(bev_channels, gru_hidden)
        self.heads = nn.Conv2d(gru_hidden, self.head_channels, 1)

    @classmethod
    def from_config(cls, train_cfg: Mapping[str, Any]) -> "LSSBEV":
        """Build from configs/train_bev.yaml (keys mirrored in training/budget.py)."""
        m = train_cfg["model"]
        g = train_cfg["grid"]
        spec = BevGridSpec.from_dict(g)
        H, W = train_cfg["data"]["image_hw"]
        f_h, f_w = (H + 7) // 8, (W + 7) // 8
        return cls(
            num_cams=len(train_cfg["data"]["camera_names"]),
            bev_rows=spec.rows,
            bev_cols=spec.cols,
            feat_hw=(f_h, f_w),
            backbone_channels=m["backbone"]["channels"],
            depth_bins=m["depth"]["num_bins"],
            context_channels=m["context_channels"],
            bev_channels=m["bev_channels"],
            bev_stride=m["bev_stride"],
            gru_hidden=m["gru_hidden"],
            semantic_classes=m["heads"]["semantic_occupancy_classes"],
        )

    def lift(self, images: Any) -> dict:
        """Image features, depth distribution and frustum features for every (batch, frame, camera).

        Args:
            images: (B, T, N, 3, H, W) float tensor, normalised.
        Returns:
            ``features`` (B*T*N, C+D, Hf, Wf) raw neck output, ``depth_prob`` (B*T*N, D, Hf, Wf) softmax over D,
            ``frustum`` (B, T, N, C, D, Hf, Wf) = depth_prob[d] * context[c].
        """
        full = self._lift_full(images)
        return {"features": full["features"], "depth_prob": full["depth_prob_flat"], "frustum": full["frustum"]}

    def _lift_full(self, images: Any) -> dict:
        """As :meth:`lift`, plus the depth LOGITS and the depth probabilities in (B, T, N, D, Hf, Wf) layout.

        ``depth_logits`` is the raw neck channels C..C+D-1 (pre-softmax); ``depth_prob`` is the softmax over D.
        Both are views/reshapes of the same tensors used by the lift, so returning them costs no compute.
        """
        B, T, N = images.shape[:3]
        C, D = self.context_channels, self.depth_bins
        Hf, Wf = self.feat_hw
        x = images.flatten(0, 2)                                   # (B*T*N, 3, H, W)
        f = self.block3(self.block2(self.block1(self.stem(x))))
        out = self.neck(f)                                         # (B*T*N, C+D, Hf, Wf)
        ctx, depth_logits = out[:, :C], out[:, C:]
        prob = depth_logits.softmax(dim=1)
        frustum = prob.unsqueeze(1) * ctx.unsqueeze(2)             # (B*T*N, C, D, Hf, Wf)
        return {"features": out,
                "depth_prob_flat": prob,
                "depth_prob": prob.reshape(B, T, N, D, Hf, Wf),
                "depth_logits": depth_logits.reshape(B, T, N, D, Hf, Wf),
                "frustum": frustum.view(B, T, N, C, D, Hf, Wf)}

    @staticmethod
    def warp_validity(grid: Any) -> Any:
        """Boolean (B, 1, R, Q): True where the bilinear sample of ``grid`` uses ONLY in-grid source cells.

        ``grid_sample`` with zero padding silently blends zeros into boundary cells; this mask tells them apart.
        Computed by sampling a ones-map with the same grid (weight in [0, 1]; 1 iff no out-of-grid neighbour
        carries weight). Carries no gradient.
        """
        B, R, Q, _ = grid.shape
        with torch.no_grad():
            ones = grid.new_ones(B, 1, R, Q)   # previous state has the same (R, Q) grid as the current state
            w = F.grid_sample(ones, grid, mode="bilinear", padding_mode="zeros", align_corners=False)
            return w > 1.0 - 1e-5

    def splat(self, frustum_t: Any, scatter_index: Any) -> Any:
        """Scatter one frame's frustum features into the BEV grid.

        Args:
            frustum_t: (B, N, C, D, Hf, Wf); scatter_index: (N, D, Hf, Wf) int64 (dummy = rows*cols).
        Returns:
            (B, C, rows, cols) BEV features at the splat resolution (0.25 m for configs/bev.yaml).
        """
        B, N, C = frustum_t.shape[:3]
        n_bev = self.bev_rows * self.bev_cols
        src = frustum_t.permute(0, 2, 1, 3, 4, 5).reshape(B, C, -1)   # (B, C, N*D*Hf*Wf), order matches index
        idx = scatter_index.reshape(-1)
        bev = src.new_zeros(B, C, n_bev + 1)
        bev.index_add_(2, idx, src)                                # dummy column collects out-of-grid mass
        return bev[:, :, :n_bev].reshape(B, C, self.bev_rows, self.bev_cols)

    def _step_grid(self, warp_grids: Any, t: int, B: int, dtype: Any) -> Any:
        """Warp grid (B, R_s, C_s, 2) for the step t-1 -> t. Per-sample (5-D) or shared (4-D) input."""
        if warp_grids.dim() == 5:                                  # per-sample grids (B, T-1, R_s, C_s, 2)
            grid = warp_grids[:, t - 1]
        else:                                                      # shared grids (T-1, R_s, C_s, 2)
            grid = warp_grids[t - 1].unsqueeze(0).expand(B, -1, -1, -1)
        return grid.to(dtype)

    def _warp_state(self, h_state: Any, grid: Any) -> Any:
        if self.warp_impl == "gather":
            return bilinear_warp_gather(h_state, grid)
        return F.grid_sample(h_state, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    def _run(self, images: Any, scatter_index: Any, warp_grids: Any, want_aux: bool) -> dict:
        B, T = images.shape[:2]
        lf = self._lift_full(images)
        frustum = lf["frustum"]
        h_state = None
        valid_steps = []
        for t in range(T):
            bev = self.splat(frustum[:, t], scatter_index)          # (B, C, R, C) at 0.25 m
            x_t = self.bev_enc(bev)                                # (B, bev_c, R_s, C_s)
            if h_state is None:
                h_state = x_t.new_zeros(B, self.gru_hidden, x_t.shape[2], x_t.shape[3])
            else:
                grid = self._step_grid(warp_grids, t, B, h_state.dtype)
                h_state = self._warp_state(h_state, grid)
                if want_aux:
                    valid_steps.append(self.warp_validity(grid))
            h_state = self.gru(x_t, h_state)
        heads = self.heads(h_state)
        if self.head_upsample == "fixed_conv":
            if heads.shape[2] * 2 != self.bev_rows or heads.shape[3] * 2 != self.bev_cols:
                raise ValueError("head_upsample='fixed_conv' needs an exact x2 upsample (bev_stride 2)")
            heads = bilinear_upsample2x_fixed(heads)
        else:
            heads = F.interpolate(heads, size=(self.bev_rows, self.bev_cols), mode="bilinear", align_corners=False)
        K = self.semantic_classes
        out = {
            "drivable": heads[:, 0:1],
            "dynamic": heads[:, 1:2],
            "semantic": heads[:, 2:2 + K],
            "uncertainty": heads[:, 2 + K:3 + K],
        }
        if want_aux:
            R_s, C_s = h_state.shape[2], h_state.shape[3]
            out["depth_logits"] = lf["depth_logits"]               # (B, T, N, D, Hf, Wf)
            out["depth_prob"] = lf["depth_prob"]                   # (B, T, N, D, Hf, Wf)
            out["warp_valid"] = (torch.stack(valid_steps, dim=1) if valid_steps else
                                 torch.zeros(B, 0, 1, R_s, C_s, dtype=torch.bool, device=images.device))
        return out

    def forward(self, images: Any, scatter_index: Any, warp_grids: Any) -> dict:
        """
        Args:
            images: (B, T, N, 3, H, W) float tensor, normalised.
            scatter_index: (N, D, Hf, Wf) int64 tensor from :func:`lift_scatter_index` (dummy = rows*cols).
            warp_grids: either (T-1, rows_s, cols_s, 2) shared by the batch, or (B, T-1, rows_s, cols_s, 2)
                per sample (P26: each sample has its own ego motion). Both from :func:`ego_warp_grid`, t-1 -> t.
        Returns:
            dict of logits at the 0.25 m grid: drivable (B,1,R,C), dynamic (B,1,R,C),
            semantic (B,K,R,C), uncertainty (B,1,R,C). Keys and shapes are the P26 contract; unchanged in P3.
        """
        return self._run(images, scatter_index, warp_grids, want_aux=False)

    def forward_with_aux(self, images: Any, scatter_index: Any, warp_grids: Any) -> dict:
        """As :meth:`forward`, plus (opt-in, used by the P3 trainer only):

        depth_logits  (B, T, N, D, Hf, Wf) raw depth logits per frame and camera (pre-softmax, channels C..C+D-1).
        depth_prob    (B, T, N, D, Hf, Wf) softmax over D (the lift weights).
        warp_valid    (B, T-1, 1, R_s, C_s) bool. Index j (0..T-2) is the warp that produces the hidden state
                      entering frame t = j+1 (uses warp_grids[..., j, ...]). True where that warped state used
                      only in-grid source cells. Shape is (B, 0, 1, R_s, C_s) when T = 1.
        Heads are identical to :meth:`forward` (same arithmetic). Kept separate because tests/test_p26_ml_leak.py
        requires ``LSSBEV.forward`` to have exactly the three input parameters.
        """
        return self._run(images, scatter_index, warp_grids, want_aux=True)
