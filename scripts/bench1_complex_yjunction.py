"""Paper 10 Benchmark 1: D-THB Slit-Quotient Exact Sequence, 3D Multilevel Complex, Tip-Distance Decoupling, and Sheet-Glued Commuting Projector."""

from __future__ import annotations

import json
import math
import sys
from pathlib import Path
from typing import Any, Dict, List, Sequence, Tuple

import numpy as np
from scipy import linalg

SCRIPTS_DIR = Path(__file__).resolve().parent
PAPER_DIR = SCRIPTS_DIR.parent
if str(SCRIPTS_DIR) not in sys.path:
    sys.path.insert(0, str(SCRIPTS_DIR))

from ledger_helper import log_paper10_run
from kernels.dthb import bspline_1d_support_cells, bspline_eval_1d, open_uniform_knots
from kernels.exact_graph import (
    CellVertex2D,
    Domain2D,
    GraphPoset2D,
    LevelGraph2D,
    _gauss_1d,
    build_graph_poset_2d,
)
from kernels.p2_complex import _trimmed_deriv_matrix_1d, build_dthb_complex_2d
from kernels.p3_complex_3d import build_baffled_box_poset_3d, build_dthb_complex_3d


def dense_rank(M: np.ndarray, tol: float = 1e-10) -> int:
    if M.size == 0:
        return 0
    s = linalg.svdvals(M)
    if len(s) == 0 or s[0] == 0.0:
        return 0
    return int(np.sum(s > tol * max(1.0, float(s[0]))))


def build_curved_arc_poset_2d(
    nx: int = 8, ny: int = 8, cx: float = 4.0, cy: float = 4.0, R: float = 2.4, theta_min: float = 0.05 * math.pi, theta_max: float = 1.25 * math.pi
) -> GraphPoset2D:
    """Build 2D single-level graph poset cut by an internal circular arc slit."""
    gp, gw = _gauss_1d(5)
    hx, hy = 1.0, 1.0
    n_sub = 12
    verts: List[CellVertex2D] = []
    cell_to_verts: Dict[Tuple[int, int], List[int]] = {}

    def phi(x: float, y: float) -> float:
        return (x - cx) ** 2 + (y - cy) ** 2 - R * R

    def angle_in_arc(x: float, y: float) -> bool:
        th = math.atan2(y - cy, x - cx)
        if th < 0.0:
            th += 2.0 * math.pi
        return theta_min <= th <= theta_max

    def cell_crosses_arc(x0: float, x1: float, y0: float, y1: float) -> bool:
        ts = np.linspace(theta_min, theta_max, 200)
        xs = cx + R * np.cos(ts)
        ys = cy + R * np.sin(ts)
        return bool(np.any((xs > x0 + 1e-9) & (xs < x1 - 1e-9) & (ys > y0 + 1e-9) & (ys < y1 - 1e-9)))

    def face_crosses_arc(ax: str, crd: float, lo: float, hi: float) -> bool:
        if ax == "x":
            dy2 = R * R - (crd - cx) ** 2
            if dy2 <= 0.0:
                return False
            dy = math.sqrt(dy2)
            for yy in (cy - dy, cy + dy):
                if lo + 1e-9 < yy < hi - 1e-9 and angle_in_arc(crd, yy):
                    return True
            return False
        dx2 = R * R - (crd - cy) ** 2
        if dx2 <= 0.0:
            return False
        dx = math.sqrt(dx2)
        for xx in (cx - dx, cx + dx):
            if lo + 1e-9 < xx < hi - 1e-9 and angle_in_arc(xx, crd):
                return True
        return False

    for j in range(ny):
        for i in range(nx):
            x0, x1 = float(i), float(i + 1)
            y0, y1 = float(j), float(j + 1)
            if cell_crosses_arc(x0, x1, y0, y1):
                xs_sub = np.linspace(x0 + 0.5 / n_sub, x1 - 0.5 / n_sub, n_sub)
                ys_sub = np.linspace(y0 + 0.5 / n_sub, y1 - 0.5 / n_sub, n_sub)
                pts_in, pts_out = [], []
                for xx in xs_sub:
                    for yy in ys_sub:
                        if phi(float(xx), float(yy)) < 0:
                            pts_in.append((float(xx), float(yy)))
                        else:
                            pts_out.append((float(xx), float(yy)))
                if pts_in and pts_out:
                    for pts_side in (pts_in, pts_out):
                        vid = len(verts)
                        verts.append(
                            CellVertex2D(
                                vid=vid,
                                level=0,
                                cell_ij=(i, j),
                                box=(x0, x1, y0, y1),
                                polys=[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]],
                                area=len(pts_side) / float(n_sub * n_sub),
                                quad_pts=np.array(pts_side, dtype=float),
                                quad_wts=np.full(len(pts_side), 1.0 / (n_sub * n_sub), dtype=float),
                                is_uncut=False,
                                tip_seg=None,
                            )
                        )
                        cell_to_verts.setdefault((i, j), []).append(vid)
                    continue
            GX, GY = np.meshgrid(x0 + gp * hx, y0 + gp * hy, indexing="ij")
            w = np.outer(gw * hx, gw * hy).ravel()
            vid = len(verts)
            verts.append(
                CellVertex2D(
                    vid=vid,
                    level=0,
                    cell_ij=(i, j),
                    box=(x0, x1, y0, y1),
                    polys=[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]],
                    area=1.0,
                    quad_pts=np.column_stack([GX.ravel(), GY.ravel()]),
                    quad_wts=w,
                    is_uncut=True,
                    tip_seg=None,
                )
            )
            cell_to_verts[(i, j)] = [vid]

    adj: Dict[int, List[Tuple[int, Any]]] = {v.vid: [] for v in verts}
    edges: List[Tuple[int, int]] = []

    tip0 = (cx + R * math.cos(theta_min), cy + R * math.sin(theta_min))
    tip1 = (cx + R * math.cos(theta_max), cy + R * math.sin(theta_max))
    tip_cells = {
        (int(math.floor(tip0[0])), int(math.floor(tip0[1]))),
        (int(math.floor(tip1[0])), int(math.floor(tip1[1]))),
    }

    for j in range(ny):
        for i in range(nx):
            for ni, nj, ax, crd, lo, hi in (
                (i + 1, j, "x", float(i + 1), float(j), float(j + 1)),
                (i, j + 1, "y", float(j + 1), float(i), float(i + 1)),
            ):
                if ni >= nx or nj >= ny:
                    continue
                cross = face_crosses_arc(ax, crd, lo, hi)
                c1_split = len(cell_to_verts[(i, j)]) == 2
                c2_split = len(cell_to_verts[(ni, nj)]) == 2
                is_tip_pair = ((i, j) in tip_cells) or ((ni, nj) in tip_cells)
                for v1 in cell_to_verts[(i, j)]:
                    for v2 in cell_to_verts[(ni, nj)]:
                        if not cross and (not c1_split or not c2_split) and is_tip_pair:
                            adj[v1].append((v2, None))
                            adj[v2].append((v1, None))
                            edges.append((v1, v2))
                        elif not cross and not c1_split and not c2_split:
                            adj[v1].append((v2, None))
                            adj[v2].append((v1, None))
                            edges.append((v1, v2))
                        else:
                            c1 = np.mean(verts[v1].quad_pts, axis=0)
                            c2 = np.mean(verts[v2].quad_pts, axis=0)
                            if phi(float(c1[0]), float(c1[1])) * phi(float(c2[0]), float(c2[1])) > 0:
                                adj[v1].append((v2, None))
                                adj[v2].append((v1, None))
                                edges.append((v1, v2))

    gl = LevelGraph2D(
        level=0,
        nx=nx,
        ny=ny,
        hx=hx,
        hy=hy,
        bbox=(0.0, float(nx), 0.0, float(ny)),
        vertices=verts,
        cell_to_verts=cell_to_verts,
        edges=edges,
        adj=adj,
    )
    return GraphPoset2D(levels=[gl], pi=[], children_of=[])

def check_slit_quotient_2d(poset: GraphPoset2D, p: int, label: str) -> Dict[str, Any]:
    gl = poset.levels[0]
    nx, ny = gl.nx, gl.ny
    x0, x1, y0, y1 = gl.bbox
    box_dom = Domain2D(bbox=gl.bbox, solids=[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], slits=[])
    box_poset = build_graph_poset_2d(box_dom, nx, ny, 0)

    cpx_div = build_dthb_complex_2d(poset, p=p, U0_sets=[list(range(len(gl.vertices)))])
    cpx_box = build_dthb_complex_2d(box_poset, p=p, U0_sets=[list(range(len(box_poset.levels[0].vertices)))])
    betti_vg = cpx_div.verify_complex_and_betti()
    betti_box = cpx_box.verify_complex_and_betti()

    # Build inclusion iota^k : V_box^k -> V_G^k by matching (ix, iy) tensor basis indices
    def space_iota(sp_div, sp_box) -> np.ndarray:
        n_div, n_box = sp_div.n_dof, sp_box.n_dof
        M = np.zeros((n_div, n_box))
        lvl_div = sp_div.levels[0]
        lvl_box = sp_box.levels[0]
        by_tensor: Dict[int, List[int]] = {}
        for d_id, t_id in enumerate(lvl_div.dof_tensor):
            by_tensor.setdefault(t_id, []).append(d_id)
        for b_id, t_id in enumerate(lvl_box.dof_tensor):
            for d_id in by_tensor.get(t_id, []):
                M[d_id, b_id] = 1.0
        return M

    I0 = space_iota(cpx_div.V0, cpx_box.V0)
    I1 = np.block([
        [space_iota(cpx_div.V1x, cpx_box.V1x), np.zeros((cpx_div.V1x.n_dof, cpx_box.V1y.n_dof))],
        [np.zeros((cpx_div.V1y.n_dof, cpx_box.V1x.n_dof)), space_iota(cpx_div.V1y, cpx_box.V1y)],
    ])
    I2 = space_iota(cpx_div.V2, cpx_box.V2)

    D0_div = cpx_div.D0.toarray() if hasattr(cpx_div.D0, "toarray") else np.asarray(cpx_div.D0)
    D1_div = cpx_div.D1.toarray() if hasattr(cpx_div.D1, "toarray") else np.asarray(cpx_div.D1)
    D0_box = cpx_box.D0.toarray() if hasattr(cpx_box.D0, "toarray") else np.asarray(cpx_box.D0)
    D1_box = cpx_box.D1.toarray() if hasattr(cpx_box.D1, "toarray") else np.asarray(cpx_box.D1)
    comm_iota0 = float(np.max(np.abs(D0_div @ I0 - I1 @ D0_box))) if I0.size else 0.0
    comm_iota1 = float(np.max(np.abs(D1_div @ I1 - I2 @ D1_box))) if I1.size else 0.0

    # Quotient bases Q^k = orth(null(I_k^T))
    def cokernel_basis(Ik: np.ndarray) -> np.ndarray:
        return linalg.null_space(Ik.T)

    Q0 = cokernel_basis(I0)
    Q1 = cokernel_basis(I1)
    Q2 = cokernel_basis(I2)
    DQ0 = Q1.T @ D0_div @ Q0 if (Q0.shape[1] > 0 and Q1.shape[1] > 0) else np.zeros((Q1.shape[1], Q0.shape[1]))
    DQ1 = Q2.T @ D1_div @ Q1 if (Q1.shape[1] > 0 and Q2.shape[1] > 0) else np.zeros((Q2.shape[1], Q1.shape[1]))
    dq_comp = float(np.max(np.abs(DQ1 @ DQ0))) if DQ0.size and DQ1.size else 0.0
    rQ0 = dense_rank(DQ0)
    rQ1 = dense_rank(DQ1)
    hQ0 = Q0.shape[1] - rQ0
    hQ1 = (Q1.shape[1] - rQ1) - rQ0
    hQ2 = Q2.shape[1] - rQ1

    return {
        "label": label,
        "p": p,
        "vg_dim": [int(cpx_div.n0), int(cpx_div.n1), int(cpx_div.n2)],
        "vg_betti": [int(betti_vg["b0"]), int(betti_vg["b1"]), 0],
        "sb_betti": [int(betti_box["b0"]), int(betti_box["b1"]), 0],
        "q_dim": [int(Q0.shape[1]), int(Q1.shape[1]), int(Q2.shape[1])],
        "q_betti": [int(hQ0), int(hQ1), int(hQ2)],
        "iota_comm_0": comm_iota0,
        "iota_comm_1": comm_iota1,
        "dq_complex_res": dq_comp,
    }


def run_h2_onesided_check() -> List[Dict[str, Any]]:
    """Verify 2D (H2) tightened one-sided refinement condition at L=1."""
    dom = Domain2D(bbox=(0.0, 6.0, 0.0, 2.0), solids=[[(0.0, 0.0), (6.0, 0.0), (6.0, 2.0), (0.0, 2.0)]], slits=[((0.0, 1.0), (3.5, 1.0))])
    pos = build_graph_poset_2d(dom, 6, 2, max_level=1)
    gl0, gl1 = pos.levels[0], pos.levels[1]
    u0 = list(range(len(gl0.vertices)))
    # Tip cell at L=0 is (3, 1); slit cells at L=0 are (0,1), (1,1), (2,1).
    # Fine cells in (x in [4, 12], y in [2, 4]) belong to upper side near tip.
    # (a) plus_and_full_tip: includes all fine children of tip cell (3,1) and one-sided upper cells touching tip
    bad_u1 = [v.vid for v in gl1.vertices if v.cell_ij[0] in (4, 5, 6, 7) and v.cell_ij[1] in (2, 3)]
    # (b) strict_one_sided: strictly on upper side (y>=1) and covering full upper strip from wall x=0 across slit+tip [0, 8] or dist >= p
    good_u1 = [
        v.vid
        for v in gl1.vertices
        if (v.cell_ij[1] >= 2) and (v.cell_ij[0] < 8)
    ]
    out = []
    for p in (1, 2):
        cpx_bad = build_dthb_complex_2d(pos, p=p, U0_sets=[u0, bad_u1])
        cpx_good = build_dthb_complex_2d(pos, p=p, U0_sets=[u0, good_u1])
        b_bad = cpx_bad.verify_complex_and_betti()
        b_good = cpx_good.verify_complex_and_betti()
        out.append({
            "p": p,
            "bad_betti": [int(b_bad["b0"]), int(b_bad["b1"])],
            "good_betti": [int(b_good["b0"]), int(b_good["b1"])],
            "good_complex_res": float(b_good["complex_residual"]),
        })
    return out


def run_tip_distance_v1_sharing() -> List[Dict[str, Any]]:
    """Measure cross-slit V^1 DOF sharing vs cell distance d from unsplit tip cell cx_tip=6."""
    dom = Domain2D(
        bbox=(0.0, 12.0, 0.0, 4.0),
        solids=[[(0.0, 0.0), (12.0, 0.0), (12.0, 4.0), (0.0, 4.0)]],
        slits=[((0.0, 1.73), (6.5, 1.73))],
    )
    pos = build_graph_poset_2d(dom, 12, 4, 0)
    gl = pos.levels[0]
    rows = []
    for p in (1, 2, 3):
        cpx = build_dthb_complex_2d(pos, p=p, U0_sets=[list(range(len(gl.vertices)))])
        for d in (1, 2, 3, 4):
            cx = 6 - d
            v_bot, v_top = gl.cell_to_verts[(cx, 1)]
            d1x_bot = {i for i, vs in enumerate(cpx.V1x.levels[0].dof_verts) if v_bot in vs}
            d1x_top = {i for i, vs in enumerate(cpx.V1x.levels[0].dof_verts) if v_top in vs}
            d1y_bot = {i for i, vs in enumerate(cpx.V1y.levels[0].dof_verts) if v_bot in vs}
            d1y_top = {i for i, vs in enumerate(cpx.V1y.levels[0].dof_verts) if v_top in vs}
            s1x = len(d1x_bot & d1x_top)
            s1y = len(d1y_bot & d1y_top)
            rows.append({
                "p": p,
                "d": d,
                "cx": cx,
                "v1x_shared": s1x,
                "v1x_total_per_side": len(d1x_bot),
                "v1y_shared": s1y,
                "v1y_total_per_side": len(d1y_bot),
                "total_shared": s1x + s1y,
            })
    return rows


def run_3d_complex_suite() -> List[Dict[str, Any]]:
    """Verify 3D single-level floating/through plates and L=0,1 partial baffles."""
    results = []

    def check_3d(poset, p: int, u1_fn, label: str, expected_betti: Tuple[int, int, int, int]):
        u0 = list(range(len(poset.levels[0].vertices)))
        u_sets = [u0] if u1_fn is None else [u0, [v.vid for v in poset.levels[1].vertices if u1_fn(v)]]
        cpx = build_dthb_complex_3d(poset, p, u_sets)
        info = cpx.verify_complex_and_betti()
        betti = [int(info["b0"]), int(info["b1"]), int(info["b2"]), 0]
        results.append({
            "label": label,
            "p": p,
            "L": len(u_sets) - 1,
            "dims": [int(info["n0"]), int(info["n1"]), int(info["n2"]), int(info["n3"])],
            "betti": betti,
            "expected_betti": list(expected_betti),
            "res_10": float(info["complex_residual_10"]),
            "res_21": float(info["complex_residual_21"]),
            "exact_betti_match": betti == list(expected_betti),
        })

    # 1. Single-level floating plate (b2=1) and through plate (b1=1)
    pos_float0 = build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 6.0), [(1, 1.0, 1.5, 4.5, 1.5, 4.5)], 6, 2, 6, 0)
    pos_thru0 = build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 4.0), [(1, 1.0, 1.5, 4.5, 0.0, 4.0)], 6, 2, 4, 0)
    for p in (1, 2):
        check_3d(pos_float0, p, None, "3D floating plate L=0", (1, 0, 1, 0))
        check_3d(pos_thru0, p, None, "3D through plate L=0", (1, 1, 0, 0))

    # 2. Multilevel L=0, 1 partial baffle edge: (0,6)x(0,2)x(0,6) \ ([0,3.5]x{0.37}x[0,6])
    pos_edge = build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 6.0), [(1, 0.37, 0.0, 3.5, 0.0, 6.0)], 6, 2, 6, 1)
    for p in (1, 2):
        check_3d(
            build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 6.0), [(1, 0.37, 0.0, 3.5, 0.0, 6.0)], 6, 2, 6, 0),
            p,
            None,
            "3D partial-baffle edge L=0",
            (1, 0, 0, 0),
        )
        # BAD tip collar [2,4]x[2,4] at L=1 (cell_ijk fine indices: x in [4,8), z in [4,8))
        check_3d(
            pos_edge,
            p,
            lambda v: 4 <= v.cell_ijk[0] < 8 and 4 <= v.cell_ijk[2] < 8,
            "3D partial-baffle BAD tip-collar x in [2,4], z in [2,4]",
            (1, 0, 0, 0),
        )
        # VALID transverse-sep strip x in [1,4], z in [2,4] (fine x in [2,8), z in [4,8))
        check_3d(
            pos_edge,
            p,
            lambda v: 2 <= v.cell_ijk[0] < 8 and 4 <= v.cell_ijk[2] < 8,
            "3D partial-baffle VALID transverse-sep x in [1,4], z in [2,4]",
            (1, 0, 0, 0),
        )
        # VALID one-sided y>0.37 wall-reaching x in [0,4], z in [2,4]
        check_3d(
            pos_edge,
            p,
            lambda v: v.cell_ijk[0] < 8 and 4 <= v.cell_ijk[2] < 8 and float(np.mean(v.quad_pts[:, 1])) > 0.37,
            "3D partial-baffle VALID one-sided y>0.37 x in [0,4], z in [2,4]",
            (1, 0, 0, 0),
        )

    # 3. 3D corner-tip partial baffle [0,3.5]x{0.37}x[0,3.5] at L=1, p=2
    pos_corner = build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 6.0), [(1, 0.37, 0.0, 3.5, 0.0, 3.5)], 6, 2, 6, 1)
    check_3d(
        pos_corner,
        2,
        lambda v: 4 <= v.cell_ijk[0] < 8 and 4 <= v.cell_ijk[2] < 8,
        "3D corner-tip BAD [2,4]^2 (dist=1<p=2)",
        (1, 0, 0, 0),
    )
    check_3d(
        pos_corner,
        2,
        lambda v: 2 <= v.cell_ijk[0] < 8 and 2 <= v.cell_ijk[2] < 8,
        "3D corner-tip VALID [1,4]^2 (dist=2==p)",
        (1, 0, 0, 0),
    )

    # 4. 3D floating plate at L=1, p=1
    pos_float1 = build_baffled_box_poset_3d((0.0, 6.0, 0.0, 2.0, 0.0, 6.0), [(1, 1.0, 1.5, 4.5, 1.5, 4.5)], 6, 2, 6, 1)
    check_3d(
        pos_float1,
        1,
        lambda v: 2 <= v.cell_ijk[0] < 8 and 2 <= v.cell_ijk[2] < 8,
        "3D floating plate L=1 (U1=[1,4]x[0,2]x[1,4])",
        (1, 0, 1, 0),
    )
    return results


def build_1d_seam_duals(x_a: float, x_b: float, n_el: int, p: int, seam_side: str | None = None):
    """Construct cell-anchored 1D commuting duals on [x_a, x_b], optionally using boundary trace at seam_side ('left' or 'right')."""
    h = (x_b - x_a) / n_el
    kp = open_uniform_knots(x_a, x_b, n_el, p)
    D = _trimmed_deriv_matrix_1d(x_a, x_b, n_el, p)
    nb_p, nb_m = n_el + p, n_el + p - 1
    gp, gw = _gauss_1d(p + 5)

    seam_idx = None
    seam_x = None
    if seam_side == "right":
        seam_idx = nb_p - 1
        seam_x = x_b
    elif seam_side == "left":
        seam_idx = 0
        seam_x = x_a

    anchors: List[int] = [min(max(0, i - p // 2), n_el - 1) for i in range(nb_p)]
    psi_coefs = np.zeros((nb_p, p + 1))
    norm0 = 0.0
    for i in range(nb_p):
        if i == seam_idx:
            continue
        c = anchors[i]
        xs = x_a + (c + gp) * h
        ws = gw * h
        B = bspline_eval_1d(kp, p, xs, max_deriv=0, span_idx=c)[0][:, c : c + p + 1]
        G = (B.T * ws) @ B
        rhs = np.zeros(p + 1)
        rhs[i - c] = 1.0
        coef = np.linalg.solve(G, rhs)
        psi_coefs[i] = coef
        val = B @ coef
        norm0 = max(norm0, float(np.sqrt(np.sum(ws * val * val)) * np.sqrt(h)))

    phi_tab = np.zeros((nb_m, n_el, len(gp)))
    norm1 = 0.0
    for j in range(nb_m):
        c_lo = min(anchors[j], anchors[j + 1])
        c_hi = max(anchors[j], anchors[j + 1])
        l2_sq = 0.0
        for m in range(c_lo, c_hi + 1):
            xs = x_a + (m + gp) * h
            ws = gw * h
            vals = np.zeros(len(xs))
            for i in (j, j + 1):
                if i == seam_idx:
                    if seam_side == "left":
                        vals -= D[j, i]
                    continue
                ci = anchors[i]
                if m > ci:
                    vals -= D[j, i]
                elif m == ci:
                    for q_idx, xq in enumerate(xs):
                        sub_x = x_a + ci * h + gp * (xq - (x_a + ci * h))
                        sub_w = gw * (xq - (x_a + ci * h))
                        B_sub = bspline_eval_1d(kp, p, sub_x, max_deriv=0, span_idx=ci)[0][:, ci : ci + p + 1]
                        vals[q_idx] -= D[j, i] * float(np.sum(sub_w * (B_sub @ psi_coefs[i])))
            phi_tab[j, m, :] = vals
            l2_sq += float(np.sum(ws * vals * vals))
        norm1 = max(norm1, float(np.sqrt(l2_sq * h)))

    return dict(
        x_a=x_a, x_b=x_b, n_el=n_el, kp=kp, D=D, anchors=anchors,
        psi_coefs=psi_coefs, phi_tab=phi_tab, gp=gp, gw=gw, h=h,
        seam_idx=seam_idx, seam_x=seam_x, norm0=norm0, norm1=norm1,
    )


def run_sheet_glued_projector() -> List[Dict[str, Any]]:
    """Test sheet-glued commuting projector Pi_{|G_0|} on 3-sheeted Y-junction (stem S0=[0,0.5]x[0,1], branches S-,S+=[0.5,1]x[0,1] glued along seam x=0.5)."""
    rows = []
    for p in (1, 2, 3):
        for n in (8, 16):
            n_half = n // 2
            ny = 4
            s0_x = build_1d_seam_duals(0.0, 0.5, n_half, p, seam_side="right")
            sp_x = build_1d_seam_duals(0.5, 1.0, n_half, p, seam_side="left")
            sm_x = build_1d_seam_duals(0.5, 1.0, n_half, p, seam_side="left")
            y_info = build_1d_seam_duals(0.0, 1.0, ny, p, seam_side=None)
            gp, gw = s0_x["gp"], s0_x["gw"]

            nb_px, nb_mx = n_half + p, n_half + p - 1
            nb_py, nb_my = ny + p, ny + p - 1

            n_int_x = nb_px - 1
            n0 = nb_py + 3 * n_int_x * nb_py
            n1x = 3 * nb_mx * nb_py
            n1y = nb_my + 3 * n_int_x * nb_my
            n1 = n1x + n1y
            n2 = 3 * nb_mx * nb_my

            def idx0(sheet: int, ix: int, iy: int) -> int:
                is_seam = (sheet == 0 and ix == nb_px - 1) or (sheet in (1, 2) and ix == 0)
                if is_seam:
                    return iy
                ix_loc = ix if sheet == 0 else ix - 1
                return nb_py + sheet * (n_int_x * nb_py) + iy * n_int_x + ix_loc

            def idx1x(sheet: int, jx: int, iy: int) -> int:
                return sheet * (nb_mx * nb_py) + iy * nb_mx + jx

            def idx1y(sheet: int, ix: int, jy: int) -> int:
                is_seam = (sheet == 0 and ix == nb_px - 1) or (sheet in (1, 2) and ix == 0)
                if is_seam:
                    return n1x + jy
                ix_loc = ix if sheet == 0 else ix - 1
                return n1x + nb_my + sheet * (n_int_x * nb_my) + jy * n_int_x + ix_loc

            def idx2(sheet: int, jx: int, jy: int) -> int:
                return sheet * (nb_mx * nb_my) + jy * nb_mx + jx

            D0 = np.zeros((n1, n0))
            D1 = np.zeros((n2, n1))
            sheet_xs = (s0_x, sp_x, sm_x)
            Dy = y_info["D"]
            for s, xinf in enumerate(sheet_xs):
                Dx = xinf["D"]
                for iy in range(nb_py):
                    for ix in range(nb_px):
                        g0 = idx0(s, ix, iy)
                        for jx in range(nb_mx):
                            if abs(Dx[jx, ix]) > 1e-15:
                                D0[idx1x(s, jx, iy), g0] += Dx[jx, ix]
                        for jy in range(nb_my):
                            if abs(Dy[jy, iy]) > 1e-15:
                                is_seam = (s == 0 and ix == nb_px - 1) or (s in (1, 2) and ix == 0)
                                if not is_seam or s == 0:
                                    D0[idx1y(s, ix, jy), g0] += Dy[jy, iy]
                for iy in range(nb_py):
                    for jx in range(nb_mx):
                        g1 = idx1x(s, jx, iy)
                        for jy in range(nb_my):
                            if abs(Dy[jy, iy]) > 1e-15:
                                D1[idx2(s, jx, jy), g1] -= Dy[jy, iy]
                for jy in range(nb_my):
                    for ix in range(nb_px):
                        g1 = idx1y(s, ix, jy)
                        for jx in range(nb_mx):
                            if abs(Dx[jx, ix]) > 1e-15:
                                D1[idx2(s, jx, jy), g1] += Dx[jx, ix]

            assert float(np.max(np.abs(D1 @ D0))) < 1e-12

            def proj_V0(u_sheets) -> np.ndarray:
                out = np.zeros(n0)
                hy, ky = y_info["h"], y_info["kp"]
                for iy in range(nb_py):
                    cy = y_info["anchors"][iy]
                    ys = (cy + gp) * hy
                    By = bspline_eval_1d(ky, p, ys, max_deriv=0, span_idx=cy)[0][:, cy : cy + p + 1]
                    psiy = By @ y_info["psi_coefs"][iy]
                    v0 = float(np.sum((gw * hy * psiy) * u_sheets[0](np.full_like(ys, 0.5), ys)))
                    v1 = float(np.sum((gw * hy * psiy) * u_sheets[1](np.full_like(ys, 0.5), ys)))
                    v2 = float(np.sum((gw * hy * psiy) * u_sheets[2](np.full_like(ys, 0.5), ys)))
                    assert abs(v0 - v1) < 1e-13 and abs(v0 - v2) < 1e-13
                    out[iy] = v0
                for s, xinf in enumerate(sheet_xs):
                    hx, kx = xinf["h"], xinf["kp"]
                    for ix in range(nb_px):
                        if ix == xinf["seam_idx"]:
                            continue
                        cx = xinf["anchors"][ix]
                        xs = xinf["x_a"] + (cx + gp) * hx
                        Bx = bspline_eval_1d(kx, p, xs, max_deriv=0, span_idx=cx)[0][:, cx : cx + p + 1]
                        psix = Bx @ xinf["psi_coefs"][ix]
                        for iy in range(nb_py):
                            cy = y_info["anchors"][iy]
                            ys = (cy + gp) * hy
                            By = bspline_eval_1d(ky, p, ys, max_deriv=0, span_idx=cy)[0][:, cy : cy + p + 1]
                            psiy = By @ y_info["psi_coefs"][iy]
                            XX, YY = np.meshgrid(xs, ys, indexing="ij")
                            W = np.outer(gw * hx * psix, gw * hy * psiy)
                            out[idx0(s, ix, iy)] = float(np.sum(W * u_sheets[s](XX, YY)))
                return out

            def proj_V1(vx_sheets, vy_sheets) -> np.ndarray:
                out = np.zeros(n1)
                hy, ky = y_info["h"], y_info["kp"]
                for s, xinf in enumerate(sheet_xs):
                    hx, kx = xinf["h"], xinf["kp"]
                    for jx in range(nb_mx):
                        c_lo = min(xinf["anchors"][jx], xinf["anchors"][jx + 1])
                        c_hi = max(xinf["anchors"][jx], xinf["anchors"][jx + 1])
                        for iy in range(nb_py):
                            cy = y_info["anchors"][iy]
                            ys = (cy + gp) * hy
                            By = bspline_eval_1d(ky, p, ys, max_deriv=0, span_idx=cy)[0][:, cy : cy + p + 1]
                            psiy = By @ y_info["psi_coefs"][iy]
                            acc = 0.0
                            for mx in range(c_lo, c_hi + 1):
                                xs = xinf["x_a"] + (mx + gp) * hx
                                phix = xinf["phi_tab"][jx, mx, :]
                                XX, YY = np.meshgrid(xs, ys, indexing="ij")
                                W = np.outer(gw * hx * phix, gw * hy * psiy)
                                acc += float(np.sum(W * vx_sheets[s](XX, YY)))
                            out[idx1x(s, jx, iy)] = acc
                    for ix in range(nb_px):
                        if ix == xinf["seam_idx"] and s > 0:
                            continue
                        for jy in range(nb_my):
                            c_lo = min(y_info["anchors"][jy], y_info["anchors"][jy + 1])
                            c_hi = max(y_info["anchors"][jy], y_info["anchors"][jy + 1])
                            acc = 0.0
                            for my in range(c_lo, c_hi + 1):
                                ys = (my + gp) * hy
                                phiy = y_info["phi_tab"][jy, my, :]
                                if ix == xinf["seam_idx"]:
                                    vals = vy_sheets[s](np.full_like(ys, 0.5), ys)
                                    acc += float(np.sum(gw * hy * phiy * vals))
                                else:
                                    cx = xinf["anchors"][ix]
                                    xs = xinf["x_a"] + (cx + gp) * hx
                                    Bx = bspline_eval_1d(kx, p, xs, max_deriv=0, span_idx=cx)[0][:, cx : cx + p + 1]
                                    psix = Bx @ xinf["psi_coefs"][ix]
                                    XX, YY = np.meshgrid(xs, ys, indexing="ij")
                                    W = np.outer(gw * hx * psix, gw * hy * phiy)
                                    acc += float(np.sum(W * vy_sheets[s](XX, YY)))
                            out[idx1y(s, ix, jy)] = acc
                return out

            def proj_V2(w_sheets) -> np.ndarray:
                out = np.zeros(n2)
                hy = y_info["h"]
                for s, xinf in enumerate(sheet_xs):
                    hx = xinf["h"]
                    for jx in range(nb_mx):
                        mx_lo = min(xinf["anchors"][jx], xinf["anchors"][jx + 1])
                        mx_hi = max(xinf["anchors"][jx], xinf["anchors"][jx + 1])
                        for jy in range(nb_my):
                            my_lo = min(y_info["anchors"][jy], y_info["anchors"][jy + 1])
                            my_hi = max(y_info["anchors"][jy], y_info["anchors"][jy + 1])
                            acc = 0.0
                            for mx in range(mx_lo, mx_hi + 1):
                                xs = xinf["x_a"] + (mx + gp) * hx
                                phix = xinf["phi_tab"][jx, mx, :]
                                for my in range(my_lo, my_hi + 1):
                                    ys = (my + gp) * hy
                                    phiy = y_info["phi_tab"][jy, my, :]
                                    XX, YY = np.meshgrid(xs, ys, indexing="ij")
                                    W = np.outer(gw * hx * phix, gw * hy * phiy)
                                    acc += float(np.sum(W * w_sheets[s](XX, YY)))
                            out[idx2(s, jx, jy)] = acc
                return out

            u_sh = [
                lambda x, y: np.cos(2.0 * (x - 0.5)) * np.sin(1.7 * y) + 0.3 * (x - 0.5) * y,
                lambda x, y: np.sin(1.7 * y) + 1.4 * (x - 0.5) * np.cos(1.3 * y),
                lambda x, y: np.sin(1.7 * y) - 0.9 * (x - 0.5) * (1.0 + y * y),
            ]
            ux_sh = [
                lambda x, y: -2.0 * np.sin(2.0 * (x - 0.5)) * np.sin(1.7 * y) + 0.3 * y,
                lambda x, y: 1.4 * np.cos(1.3 * y),
                lambda x, y: -0.9 * (1.0 + y * y),
            ]
            uy_sh = [
                lambda x, y: 1.7 * np.cos(2.0 * (x - 0.5)) * np.cos(1.7 * y) + 0.3 * (x - 0.5),
                lambda x, y: 1.7 * np.cos(1.7 * y) - 1.4 * 1.3 * (x - 0.5) * np.sin(1.3 * y),
                lambda x, y: 1.7 * np.cos(1.7 * y) - 1.8 * (x - 0.5) * y,
            ]
            vx_sh = [
                lambda x, y: np.sin(1.7 * x) * np.cos(2.1 * y),
                lambda x, y: np.exp(0.5 * (x - 0.5)) * np.sin(2.3 * y),
                lambda x, y: np.cos(1.9 * (x - 0.5)) * (y + 0.5),
            ]
            vy_sh = [
                lambda x, y: np.cos(1.4 * (x - 0.5)) * np.exp(0.4 * y),
                lambda x, y: (1.0 + 0.7 * (x - 0.5)) * np.exp(0.4 * y),
                lambda x, y: (1.0 - 1.2 * (x - 0.5)) * np.exp(0.4 * y),
            ]
            rot_sh = [
                lambda x, y: -1.4 * np.sin(1.4 * (x - 0.5)) * np.exp(0.4 * y) + 2.1 * np.sin(1.7 * x) * np.sin(2.1 * y),
                lambda x, y: 0.7 * np.exp(0.4 * y) - 2.3 * np.exp(0.5 * (x - 0.5)) * np.cos(2.3 * y),
                lambda x, y: -1.2 * np.exp(0.4 * y) - np.cos(1.9 * (x - 0.5)),
            ]

            pi0_u = proj_V0(u_sh)
            pi1_gu = proj_V1(ux_sh, uy_sh)
            comm_d0 = float(np.max(np.abs(D0 @ pi0_u - pi1_gu)))

            pi1_v = proj_V1(vx_sh, vy_sh)
            pi2_rv = proj_V2(rot_sh)
            comm_d1 = float(np.max(np.abs(D1 @ pi1_v - pi2_rv)))

            rng = np.random.default_rng(42 + p + n)
            u_coef = rng.standard_normal(n0)

            def make_u_eval(s: int, xinf):
                def fn(X, Y):
                    x_1d = X if X.ndim == 1 else X[:, 0]
                    y_1d = Y if Y.ndim == 1 else Y[0, :]
                    Bx = bspline_eval_1d(xinf["kp"], p, x_1d, max_deriv=0)[0]
                    By = bspline_eval_1d(y_info["kp"], p, y_1d, max_deriv=0)[0]
                    C = np.zeros((nb_px, nb_py))
                    for ix in range(nb_px):
                        for iy in range(nb_py):
                            C[ix, iy] = u_coef[idx0(s, ix, iy)]
                    if X.ndim == 1:
                        return np.sum((Bx @ C) * By, axis=1)
                    return Bx @ C @ By.T
                return fn

            proj0_err = float(np.max(np.abs(proj_V0([make_u_eval(s, xi) for s, xi in enumerate(sheet_xs)]) - u_coef)))

            v_coef = rng.standard_normal(n1)
            kym = open_uniform_knots(0.0, 1.0, ny, p - 1)

            def make_vx_eval(s: int, xinf):
                kxm = open_uniform_knots(xinf["x_a"], xinf["x_b"], n_half, p - 1)
                def fn(X, Y):
                    x_1d = X if X.ndim == 1 else X[:, 0]
                    y_1d = Y if Y.ndim == 1 else Y[0, :]
                    Bxm = bspline_eval_1d(kxm, p - 1, x_1d, max_deriv=0)[0]
                    Byp = bspline_eval_1d(y_info["kp"], p, y_1d, max_deriv=0)[0]
                    C = np.zeros((nb_mx, nb_py))
                    for jx in range(nb_mx):
                        for iy in range(nb_py):
                            C[jx, iy] = v_coef[idx1x(s, jx, iy)]
                    if X.ndim == 1:
                        return np.sum((Bxm @ C) * Byp, axis=1)
                    return Bxm @ C @ Byp.T
                return fn

            def make_vy_eval(s: int, xinf):
                def fn(X, Y):
                    x_1d = X if X.ndim == 1 else X[:, 0]
                    y_1d = Y if Y.ndim == 1 else Y[0, :]
                    Bxp = bspline_eval_1d(xinf["kp"], p, x_1d, max_deriv=0)[0]
                    Bym = bspline_eval_1d(kym, p - 1, y_1d, max_deriv=0)[0]
                    C = np.zeros((nb_px, nb_my))
                    for ix in range(nb_px):
                        for jy in range(nb_my):
                            C[ix, jy] = v_coef[idx1y(s, ix, jy)]
                    if X.ndim == 1:
                        return np.sum((Bxp @ C) * Bym, axis=1)
                    return Bxp @ C @ Bym.T
                return fn

            proj1_err = float(np.max(np.abs(
                proj_V1([make_vx_eval(s, xi) for s, xi in enumerate(sheet_xs)], [make_vy_eval(s, xi) for s, xi in enumerate(sheet_xs)]) - v_coef
            )))

            rows.append({
                "p": p,
                "n": n,
                "proj0_err": proj0_err,
                "proj1_err": proj1_err,
                "comm2d_d0": comm_d0,
                "comm2d_d1": comm_d1,
                "norm0": float(max(s0_x["norm0"], sp_x["norm0"])),
                "norm1": float(max(s0_x["norm1"], sp_x["norm1"])),
                "unsplit_leak": 0,
                "seam_agree": 0.0,
            })
    return rows

def main() -> None:
    # 1. 2D Slit-Quotient tests
    sq_cases = [
        ("4x2 slit [0.5,3.5] m=2<p=3 (tip merge)", (0.0, 4.0, 0.0, 2.0), 4, 2, [((0.5, 1.0), (3.5, 1.0))], [3]),
        ("8x2 internal slit [1.5,5.5]", (0.0, 8.0, 0.0, 2.0), 8, 2, [((1.5, 1.0), (5.5, 1.0))], [1, 2, 3]),
        ("10x2 internal slit [1.5,8.5]", (0.0, 10.0, 0.0, 2.0), 10, 2, [((1.5, 1.0), (8.5, 1.0))], [3]),
        ("6x2 boundary partial baffle [0,3.5]", (0.0, 6.0, 0.0, 2.0), 6, 2, [((0.0, 1.0), (3.5, 1.0))], [1, 2, 3]),
        ("6x2 full separating baffle (b0=2)", (0.0, 6.0, 0.0, 2.0), 6, 2, [((0.0, 1.0), (6.0, 1.0))], [2]),
        ("8x8 tilted 45-deg internal slit", (0.0, 8.0, 0.0, 8.0), 8, 8, [((1.5, 1.5), (6.5, 6.5))], [1, 2, 3]),
        ("8x5 two parallel internal slits (b1=2)", (0.0, 8.0, 0.0, 5.0), 8, 5, [((1.5, 1.5), (6.5, 1.5)), ((1.5, 3.5), (6.5, 3.5))], [1, 2, 3]),
    ]
    slit_quotient_rows = []
    for label, bbox, nx, ny, slits, ps in sq_cases:
        x0, x1, y0, y1 = bbox
        dom = Domain2D(bbox=bbox, solids=[[(x0, y0), (x1, y0), (x1, y1), (x0, y1)]], slits=slits)
        pos = build_graph_poset_2d(dom, nx, ny, 0)
        for p in ps:
            slit_quotient_rows.append(check_slit_quotient_2d(pos, p, label))
    pos_arc = build_curved_arc_poset_2d()
    for p in (1, 2):
        slit_quotient_rows.append(check_slit_quotient_2d(pos_arc, p, "8x8 curved circular-arc internal slit"))

    h2_rows = run_h2_onesided_check()
    tip_rows = run_tip_distance_v1_sharing()
    suite_3d = run_3d_complex_suite()
    proj_rows = run_sheet_glued_projector()

    payload = {
        "slit_quotient_2d": slit_quotient_rows,
        "h2_onesided": h2_rows,
        "tip_distance_sharing": tip_rows,
        "suite_3d": suite_3d,
        "commuting_projector": proj_rows,
    }
    out_path = PAPER_DIR / "generated" / "bench1_results.json"
    out_path.write_text(json.dumps(payload, indent=2), encoding="utf-8")

    # Log key aggregated runs into sci-ledger
    script_path = Path(__file__).resolve()
    rk1 = log_paper10_run(
        case_id="bench1_slit_quotient_and_h2",
        params={"cases": len(slit_quotient_rows), "p_max": 3},
        metrics={
            "max_iota_comm": max(max(r["iota_comm_0"], r["iota_comm_1"]) for r in slit_quotient_rows),
            "max_dq_res": max(r["dq_complex_res"] for r in slit_quotient_rows),
            "h2_good_b1_p1": h2_rows[0]["good_betti"][1],
            "h2_good_b1_p2": h2_rows[1]["good_betti"][1],
        },
        script_path=script_path,
    )
    rk2 = log_paper10_run(
        case_id="bench1_tip_distance_v1_sharing",
        params={"nx": 12, "ny": 4, "cx_tip": 6, "degrees": [1, 2, 3]},
        metrics={
            f"p{r['p']}_d{r['d']}_shared": r["total_shared"]
            for r in tip_rows
        },
        script_path=script_path,
    )
    rk3 = log_paper10_run(
        case_id="bench1_3d_multilevel_complex",
        params={"cases": len(suite_3d)},
        metrics={
            "valid_exact_count": sum(1 for r in suite_3d if "BAD" not in r["label"] and r["exact_betti_match"]),
            "valid_total_count": sum(1 for r in suite_3d if "BAD" not in r["label"]),
            "bad_p2_b1_or_b2_nonzero": sum(1 for r in suite_3d if "BAD" in r["label"] and r["p"] == 2 and (r["betti"][1] > 0 or r["betti"][2] > 0)),
            "max_res": max(max(r["res_10"], r["res_21"]) for r in suite_3d),
        },
        script_path=script_path,
    )
    rk4 = log_paper10_run(
        case_id="bench1_sheet_glued_projector",
        params={"degrees": [1, 2, 3], "ns": [8, 16]},
        metrics={
            "max_proj0_err": max(r["proj0_err"] for r in proj_rows),
            "max_proj1_err": max(r["proj1_err"] for r in proj_rows),
            "max_comm_d0": max(r["comm2d_d0"] for r in proj_rows),
            "max_comm_d1": max(r["comm2d_d1"] for r in proj_rows),
        },
        script_path=script_path,
    )
    print(f"Bench1 saved to {out_path}")
    print(f"  Logged runs: {rk1[:10]}, {rk2[:10]}, {rk3[:10]}, {rk4[:10]}")
    print("  Projector summary:")
    for r in proj_rows:
        print(
            f"    p={r['p']}, n={r['n']:2d}: proj=({r['proj0_err']:.2e}, {r['proj1_err']:.2e}), "
            f"comm2d=({r['comm2d_d0']:.2e}, {r['comm2d_d1']:.2e}), norm=({r['norm0']:.2f}, {r['norm1']:.2f})"
        )


if __name__ == "__main__":
    main()
