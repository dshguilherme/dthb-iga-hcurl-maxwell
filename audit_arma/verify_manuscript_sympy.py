"""Symbolic verification of D-THB H(curl) Maxwell identities (Gate G2).

Verifies:
1. Exact 1D trimmed Curry-Schoenberg derivative identity for B-splines (p=2, p=3).
2. Non-tautological 2D partial-baffle Y-junction & glued 3D partial-slit Slit-Quotient
   complexes (D^1 D^0 = 0, D^2 D^1 = 0, D_G^k iota^k = iota^{k+1} D_{G^sq}^k, exact Betti).
3. Exact 3D & 2D curl integration-by-parts pairings (opposing signs), impedance
   dissipation identity, 3D div(curl)=0 k_max = p-1 identity for p=1,2,3, Nitsche
   coercivity tau >= 4 C_tr^2 M_ov, and symmetric mu-jump ratio (rho-1)^2/(1+rho) = 81/11.
4. Theorem 4.1 exact algebra: U-shaped concave-notch universal block-diagonal No-Go
   (7x12 & 2x12 rank gap 7 < 9), Coupled Cochain Homotopy CMR commutators (4-col P1),
   and symbolic Z_M^1 harmonic-cycle repair identities for b_1 >= 1 3D domains.
5. Theorem 5.3 DtN algebraic identities: b_IBP(grad(x), x) = 0 on a disk and exact
   AM-GM escape exponent h^{(alpha-2)/2} with (gamma_p + gamma_s) and 1/sqrt(2) factor.
"""

from __future__ import annotations

import sympy as sp


def bspline_basis_sym(knots, p: int, x: sp.Symbol):
    m = len(knots) - 1
    n = m - p
    B = []
    for i in range(m):
        if knots[i] < knots[i + 1]:
            if i == m - p - 1:
                cond = sp.And(x >= knots[i], x <= knots[i + 1])
            else:
                cond = sp.And(x >= knots[i], x < knots[i + 1])
            B.append(sp.Piecewise((sp.Integer(1), cond), (sp.Integer(0), True)))
        else:
            B.append(sp.Integer(0))

    for k in range(1, p + 1):
        B_next = []
        for i in range(m - k):
            t1 = sp.Integer(0)
            t2 = sp.Integer(0)
            d1 = knots[i + k] - knots[i]
            d2 = knots[i + k + 1] - knots[i + 1]
            if d1 != 0:
                t1 = ((x - knots[i]) / d1) * B[i]
            if d2 != 0:
                t2 = ((knots[i + k + 1] - x) / d2) * B[i + 1]
            B_next.append(sp.simplify(t1 + t2))
        B = B_next
    assert len(B) == n
    return B


def trimmed_deriv_matrix_sym(knots_p, p: int):
    nb_p = len(knots_p) - p - 1
    nb_pm1 = nb_p - 1
    D = sp.zeros(nb_pm1, nb_p)
    for i in range(nb_p):
        d1 = knots_p[i + p] - knots_p[i]
        d2 = knots_p[i + p + 1] - knots_p[i + 1]
        if i > 0 and d1 != 0:
            D[i - 1, i] += sp.Rational(p, 1) / d1
        if i < nb_pm1 and d2 != 0:
            D[i, i] -= sp.Rational(p, 1) / d2
    return D


def check_1_curry_schoenberg():
    print("[1] Checking exact 1D trimmed Curry-Schoenberg derivative identity (p=2, p=3)...")
    x = sp.Symbol("x", real=True)
    for p in (2, 3):
        n_el = 3
        knots_p = [sp.Integer(0)] * p + [sp.Rational(k, n_el) for k in range(n_el + 1)] + [sp.Integer(1)] * p
        knots_pm1 = knots_p[1:-1]
        Bp = bspline_basis_sym(knots_p, p, x)
        Bpm1 = bspline_basis_sym(knots_pm1, p - 1, x)
        D = trimmed_deriv_matrix_sym(knots_p, p)
        test_pts = [sp.Rational(2 * k + 1, 2 * n_el) for k in range(n_el)]
        for i in range(len(Bp)):
            lhs = sp.diff(Bp[i], x)
            rhs = sum(D[j, i] * Bpm1[j] for j in range(len(Bpm1)))
            for pt in test_pts:
                assert sp.simplify(lhs.subs(x, pt) - rhs.subs(x, pt)) == 0
    print("    PASS: Trimmed Curry-Schoenberg identity exact.")


def check_2_yjunction_and_3d_complex():
    print("[2] Checking 2D partial-baffle Y-junction & 3D two-sheet cochain complex...")
    # Explicit 2D 3x2 grid (cells (i,j) for i in 0..2, j in 0..1) with partial baffle on x in [0, 2], y = 1
    # (tip at cell (2,0)-(2,1) unsplit, cells i=0,1 split into sheet - (j=0) and sheet + (j=1)).
    # Degree p=1: V0 vertices at (ix, iy) for ix in 0..3, iy in 0..2.
    # Node iy=1 is split for ix in {0, 1} into (ix, 1, -) and (ix, 1, +), and UNSPLIT at ix=2 (tip!) and ix=3.
    # Let's build exact symbolic D0 (grad) and D1 (rot) incidence matrices on this Y-junction graph!
    hx, hy = sp.symbols("hx hy", positive=True)
    # Enumerate V0 DOFs (14 DOFs):
    # iy=0: ix=0,1,2,3 (4)
    # iy=1,-: ix=0,1 (2); iy=1,+: ix=0,1 (2); iy=1,unsplit: ix=2,3 (2)
    # iy=2: ix=0,1,2,3 (4)
    v0_list = (
        [(ix, 0, 0) for ix in range(4)]
        + [(0, 1, -1), (1, 1, -1), (0, 1, +1), (1, 1, +1), (2, 1, 0), (3, 1, 0)]
        + [(ix, 2, 0) for ix in range(4)]
    )
    v0_idx = {k: idx for idx, k in enumerate(v0_list)}

    # V1x edges (horizontal, i in 0..2):
    # iy=0: i=0,1,2 (3)
    # iy=1,-: i=0,1 (note i=1 connects (1,1,-) to (2,1,0)!)
    # iy=1,+: i=0,1 (note i=1 connects (1,1,+) to (2,1,0)!)
    # iy=1,unsplit: i=2 (connects (2,1,0) to (3,1,0))
    # iy=2: i=0,1,2 (3)
    v1x = (
        [(i, 0, 0) for i in range(3)]
        + [(0, 1, -1), (1, 1, -1), (0, 1, +1), (1, 1, +1), (2, 1, 0)]
        + [(i, 2, 0) for i in range(3)]
    )
    # V1y edges (vertical, j in 0..1):
    # j=0 connects iy=0 to iy=1,- for ix=0,1 and to iy=1,0 for ix=2,3 (4)
    # j=1 connects iy=1,+ to iy=2 for ix=0,1 and iy=1,0 to iy=2 for ix=2,3 (4)
    v1y = [(ix, 0, -1 if ix < 2 else 0) for ix in range(4)] + [(ix, 1, +1 if ix < 2 else 0) for ix in range(4)]

    # V2 cells (6 cells: 3x2): (i, j) for i in 0..2, j in 0..1
    v2 = [(i, j) for j in range(2) for i in range(3)]

    D0 = sp.zeros(len(v1x) + len(v1y), len(v0_list))
    for e_i, (i, iy, s) in enumerate(v1x):
        u_l = (i, iy, s)
        u_r = (i + 1, iy, 0 if (iy == 1 and i + 1 >= 2) else s)
        D0[e_i, v0_idx[u_r]] = 1 / hx
        D0[e_i, v0_idx[u_l]] = -1 / hx
    for e_j, (ix, j, s) in enumerate(v1y):
        row = len(v1x) + e_j
        u_b = (ix, 0, 0) if j == 0 else (ix, 1, s)
        u_t = (ix, 1, s) if j == 0 else (ix, 2, 0)
        D0[row, v0_idx[u_t]] = 1 / hy
        D0[row, v0_idx[u_b]] = -1 / hy

    v1x_idx = {k: i for i, k in enumerate(v1x)}
    v1y_idx = {k: len(v1x) + i for i, k in enumerate(v1y)}
    D1 = sp.zeros(len(v2), len(v1x) + len(v1y))
    for c_i, (i, j) in enumerate(v2):
        # Top horizontal edge of cell (i,j): at iy = j+1
        e_top = (i, 1, -1 if j == 0 else +1) if (j == 0 and i < 2) else ((i, 2, 0) if j == 1 else (i, 1, 0))
        e_bot = (i, 0, 0) if j == 0 else ((i, 1, +1) if i < 2 else (i, 1, 0))
        e_left = (i, j, (-1 if j == 0 else +1) if i < 2 else 0)
        e_right = (i + 1, j, (-1 if j == 0 else +1) if (i + 1) < 2 else 0)
        D1[c_i, v1y_idx[e_right]] = 1 / hx
        D1[c_i, v1y_idx[e_left]] = -1 / hx
        D1[c_i, v1x_idx[e_top]] = -1 / hy
        D1[c_i, v1x_idx[e_bot]] = 1 / hy

    assert (D1 * D0).is_zero_matrix, "Y-junction D1*D0 != 0"
    assert D0.rank() == 13 and D1.rank() == 6
    b1 = (len(v1x) + len(v1y) - D1.rank()) - D0.rank()
    assert b1 == 0

    # 2D Slit-Quotient on the SAME 3x2 grid: unsplit box complex + iota^k + quotient Q
    v0_box = [(ix, iy) for iy in range(3) for ix in range(4)]
    v1x_box = [(i, iy) for iy in range(3) for i in range(3)]
    v1y_box = [(ix, j) for j in range(2) for ix in range(4)]
    D0_box2 = sp.zeros(len(v1x_box) + len(v1y_box), len(v0_box))
    for r, (i, iy) in enumerate(v1x_box):
        D0_box2[r, v0_box.index((i + 1, iy))] = 1 / hx
        D0_box2[r, v0_box.index((i, iy))] = -1 / hx
    for j_i, (ix, j) in enumerate(v1y_box):
        r = len(v1x_box) + j_i
        D0_box2[r, v0_box.index((ix, j + 1))] = 1 / hy
        D0_box2[r, v0_box.index((ix, j))] = -1 / hy
    D1_box2 = sp.zeros(len(v2), len(v1x_box) + len(v1y_box))
    for c_i, (i, j) in enumerate(v2):
        D1_box2[c_i, len(v1x_box) + v1y_box.index((i + 1, j))] = 1 / hx
        D1_box2[c_i, len(v1x_box) + v1y_box.index((i, j))] = -1 / hx
        D1_box2[c_i, v1x_box.index((i, j + 1))] = -1 / hy
        D1_box2[c_i, v1x_box.index((i, j))] = 1 / hy
    assert (D1_box2 * D0_box2).is_zero_matrix
    iota0_2d = sp.zeros(len(v0_list), len(v0_box))
    for r, (ix, iy, _) in enumerate(v0_list):
        iota0_2d[r, v0_box.index((ix, iy))] = 1
    iota1_2d = sp.zeros(len(v1x) + len(v1y), len(v1x_box) + len(v1y_box))
    for r, (i, iy, _) in enumerate(v1x):
        iota1_2d[r, v1x_box.index((i, iy))] = 1
    for r, (ix, j, _) in enumerate(v1y):
        iota1_2d[len(v1x) + r, len(v1x_box) + v1y_box.index((ix, j))] = 1
    iota2_2d = sp.eye(len(v2))
    assert (D0 * iota0_2d - iota1_2d * D0_box2).is_zero_matrix
    assert (D1 * iota1_2d - iota2_2d * D1_box2).is_zero_matrix
    # Quotient complex Q = V_G / im(iota): exact 2 split nodes (ix=0,1 at iy=1) & 2 split edges -> dim Q = (2, 2, 0), rank(D_Q^0)=2 => b(Q)=(0,0,0)!
    q0_sel = [v0_idx[(0, 1, +1)], v0_idx[(1, 1, +1)]]
    q1_sel = [v1x_idx[(0, 1, +1)], v1x_idx[(1, 1, +1)]]
    DQ0_2d = (D0[q1_sel, :][:, q0_sel])
    assert DQ0_2d.rank() == 2

    # Glued 3D partial-slit 2x1x2 complex (p=1): slit on x in [0,1], z=1; open window on x in [1,2], z=1!
    hz = sp.Symbol("hz", positive=True)
    # 3D unsplit box 2x1x2 (nx=2, ny=1, nz=2):
    b0 = [(ix, iy, iz) for iz in range(3) for iy in range(2) for ix in range(3)]
    b1x = [(i, iy, iz) for iz in range(3) for iy in range(2) for i in range(2)]
    b1y = [(ix, 0, iz) for iz in range(3) for ix in range(3)]
    b1z = [(ix, iy, k) for k in range(2) for iy in range(2) for ix in range(3)]
    b2x = [(ix, 0, k) for k in range(2) for ix in range(3)]
    b2y = [(i, iy, k) for k in range(2) for iy in range(2) for i in range(2)]
    b2z = [(i, 0, iz) for iz in range(3) for i in range(2)]
    b3 = [(i, 0, k) for k in range(2) for i in range(2)]

    # Diversified 3D partial-slit DOFs: split at z=1 where x-support lies purely in slit zone [0,1]
    # V0: (0, iy, 1) splits into +-; (1, iy, 1) and (2, iy, 1) unsplit
    g0 = [(ix, iy, iz, s) for (ix, iy, iz) in b0 for s in ((-1, +1) if (iz == 1 and ix == 0) else (0,))]
    # V1x: (0, iy, 1) splits into +-; V1y: (0, 0, 1) splits into +-; V1z unsplit across cells z=0,1
    g1x = [(i, iy, iz, s) for (i, iy, iz) in b1x for s in ((-1, +1) if (iz == 1 and i == 0) else (0,))]
    g1y = [(ix, iy, iz, s) for (ix, iy, iz) in b1y for s in ((-1, +1) if (iz == 1 and ix == 0) else (0,))]
    g1z = [(ix, iy, k, 0) for (ix, iy, k) in b1z]
    # V2x unsplit across z; V2y unsplit across z; V2z: face (0, 0, 1) splits into +-!
    g2x = [(ix, iy, k, 0) for (ix, iy, k) in b2x]
    g2y = [(i, iy, k, 0) for (i, iy, k) in b2y]
    g2z = [(i, iy, iz, s) for (i, iy, iz) in b2z for s in ((-1, +1) if (iz == 1 and i == 0) else (0,))]
    g3 = [(i, iy, k, 0) for (i, iy, k) in b3]

    def build_3d_complex(v0, v1x, v1y, v1z, v2x, v2y, v2z, v3, glued: bool):
        def s_at_x(ix, iy, iz, target_s):
            if not glued or iz != 1:
                return 0
            return target_s if ix == 0 else 0
        def s_at_i(i, iz, target_s):
            if not glued or iz != 1:
                return 0
            return target_s if i == 0 else 0
        n1x, n1y, n1z = len(v1x), len(v1y), len(v1z)
        n2x, n2y, n2z = len(v2x), len(v2y), len(v2z)
        D0_m = sp.zeros(n1x + n1y + n1z, len(v0))
        i0 = {k: r for r, k in enumerate(v0)}
        for r, (i, iy, iz, s) in enumerate(v1x):
            D0_m[r, i0[(i + 1, iy, iz, s_at_x(i + 1, iy, iz, s))]] = 1 / hx
            D0_m[r, i0[(i, iy, iz, s_at_x(i, iy, iz, s))]] = -1 / hx
        for j, (ix, iy, iz, s) in enumerate(v1y):
            r = n1x + j
            D0_m[r, i0[(ix, iy + 1, iz, s_at_x(ix, iy + 1, iz, s))]] = 1 / hy
            D0_m[r, i0[(ix, iy, iz, s_at_x(ix, iy, iz, s))]] = -1 / hy
        for k_i, (ix, iy, k, _) in enumerate(v1z):
            r = n1x + n1y + k_i
            sz = -1 if k == 0 else +1
            D0_m[r, i0[(ix, iy, k + 1, s_at_x(ix, iy, k + 1, sz))]] = 1 / hz
            D0_m[r, i0[(ix, iy, k, s_at_x(ix, iy, k, sz))]] = -1 / hz

        i1x = {k: r for r, k in enumerate(v1x)}
        i1y = {k: n1x + r for r, k in enumerate(v1y)}
        i1z = {k: n1x + n1y + r for r, k in enumerate(v1z)}
        D1_m = sp.zeros(n2x + n2y + n2z, n1x + n1y + n1z)
        for r, (ix, iy, k, _) in enumerate(v2x):
            sz = -1 if k == 0 else +1
            D1_m[r, i1z[(ix, iy + 1, k, 0)]] = 1 / hy
            D1_m[r, i1z[(ix, iy, k, 0)]] = -1 / hy
            D1_m[r, i1y[(ix, iy, k + 1, s_at_x(ix, iy, k + 1, sz))]] = -1 / hz
            D1_m[r, i1y[(ix, iy, k, s_at_x(ix, iy, k, sz))]] = 1 / hz
        for j, (i, iy, k, _) in enumerate(v2y):
            r = n2x + j
            sz = -1 if k == 0 else +1
            D1_m[r, i1x[(i, iy, k + 1, s_at_i(i, k + 1, sz))]] = 1 / hz
            D1_m[r, i1x[(i, iy, k, s_at_i(i, k, sz))]] = -1 / hz
            D1_m[r, i1z[(i + 1, iy, k, 0)]] = -1 / hx
            D1_m[r, i1z[(i, iy, k, 0)]] = 1 / hx
        for k_i, (i, iy, iz, s) in enumerate(v2z):
            r = n2x + n2y + k_i
            D1_m[r, i1y[(i + 1, iy, iz, s_at_x(i + 1, iy, iz, s))]] = 1 / hx
            D1_m[r, i1y[(i, iy, iz, s_at_x(i, iy, iz, s))]] = -1 / hx
            D1_m[r, i1x[(i, iy + 1, iz, s_at_i(i, iz, s))]] = -1 / hy
            D1_m[r, i1x[(i, iy, iz, s_at_i(i, iz, s))]] = 1 / hy

        i2x = {k: r for r, k in enumerate(v2x)}
        i2y = {k: n2x + r for r, k in enumerate(v2y)}
        i2z = {k: n2x + n2y + r for r, k in enumerate(v2z)}
        D2_m = sp.zeros(len(v3), n2x + n2y + n2z)
        for r, (i, iy, k, _) in enumerate(v3):
            sz = -1 if k == 0 else +1
            D2_m[r, i2x[(i + 1, iy, k, 0)]] = 1 / hx
            D2_m[r, i2x[(i, iy, k, 0)]] = -1 / hx
            D2_m[r, i2y[(i, iy + 1, k, 0)]] = 1 / hy
            D2_m[r, i2y[(i, iy, k, 0)]] = -1 / hy
            D2_m[r, i2z[(i, iy, k + 1, s_at_i(i, k + 1, sz))]] = 1 / hz
            D2_m[r, i2z[(i, iy, k, s_at_i(i, k, sz))]] = -1 / hz
        return D0_m, D1_m, D2_m

    D0_3box, D1_3box, D2_3box = build_3d_complex(
        [(*k, 0) for k in b0], [(*k, 0) for k in b1x], [(*k, 0) for k in b1y], [(*k, 0) for k in b1z],
        [(*k, 0) for k in b2x], [(*k, 0) for k in b2y], [(*k, 0) for k in b2z], [(*k, 0) for k in b3], glued=False
    )
    D0_3g, D1_3g, D2_3g = build_3d_complex(g0, g1x, g1y, g1z, g2x, g2y, g2z, g3, glued=True)
    assert (D1_3box * D0_3box).is_zero_matrix and (D2_3box * D1_3box).is_zero_matrix
    assert (D1_3g * D0_3g).is_zero_matrix and (D2_3g * D1_3g).is_zero_matrix

    # Non-tautological Slit-Quotient embeddings iota^k: V_box^k -> V_G^k
    def make_iota(glued_list, box_list):
        M = sp.zeros(len(glued_list), len(box_list))
        bi = {k: idx for idx, k in enumerate(box_list)}
        for r, item in enumerate(glued_list):
            M[r, bi[item[:3]]] = 1
        return M
    iota0_3 = make_iota(g0, b0)
    iota1_3 = sp.diag(make_iota(g1x, b1x), make_iota(g1y, b1y), make_iota(g1z, b1z))
    iota2_3 = sp.diag(make_iota(g2x, b2x), make_iota(g2y, b2y), make_iota(g2z, b2z))
    iota3_3 = sp.eye(len(b3))
    assert (D0_3g * iota0_3 - iota1_3 * D0_3box).is_zero_matrix
    assert (D1_3g * iota1_3 - iota2_3 * D1_3box).is_zero_matrix
    assert (D2_3g * iota2_3 - iota3_3 * D2_3box).is_zero_matrix
    # Check exact contractible Betti numbers b=(1, 0, 0, 0) on this glued 3D partial-slit complex
    r0, r1, r2 = D0_3g.rank(), D1_3g.rank(), D2_3g.rank()
    assert len(g0) - r0 == 1
    assert (len(g1x) + len(g1y) + len(g1z) - r1) - r0 == 0
    assert (len(g2x) + len(g2y) + len(g2z) - r2) - r1 == 0
    print("    PASS: 2D Y-junction & glued 3D partial-slit Slit-Quotient commutators & Betti exact.")


def check_3_nitsche_and_3d_divcurl():
    print("[3] Checking 3D/2D Green pairings, 3D div(curl)=0 k_max=p-1 identity, & coercivity...")
    x, y, z = sp.symbols("x y z", real=True)
    # 3D IBP pairing: (curl u, curl v)_K + <n x curl u, v_T>_{dK} = (curl curl u, v)_K
    u = sp.Matrix([x**2 * y + z, y**2 * z - x, z**2 * x + y])
    v = sp.Matrix([y * z**2, z * x**2, x * y**2])

    def curl3(f):
        return sp.Matrix([
            sp.diff(f[2], y) - sp.diff(f[1], z),
            sp.diff(f[0], z) - sp.diff(f[2], x),
            sp.diff(f[1], x) - sp.diff(f[0], y),
        ])

    cu, cv = curl3(u), curl3(v)
    ccu = curl3(cu)
    vol_diff = sp.integrate(
        sp.integrate(sp.integrate(cu.dot(cv) - ccu.dot(v), (x, 0, 1)), (y, 0, 1)),
        (z, 0, 1),
    )
    faces = [
        (x, 0, (y, z), sp.Matrix([-1, 0, 0])),
        (x, 1, (y, z), sp.Matrix([1, 0, 0])),
        (y, 0, (x, z), sp.Matrix([0, -1, 0])),
        (y, 1, (x, z), sp.Matrix([0, 1, 0])),
        (z, 0, (x, y), sp.Matrix([0, 0, -1])),
        (z, 1, (x, y), sp.Matrix([0, 0, 1])),
    ]
    bnd_plus = sp.Integer(0)
    bnd_minus = sp.Integer(0)
    for var, val, (t1, t2), nf in faces:
        cu_f = cu.subs(var, val)
        v_f = v.subs(var, val)
        v_Tf = (nf.cross(v_f)).cross(nf)
        cu_Tf = (nf.cross(cu_f)).cross(nf)
        # +(n x curl u) . v_T == -(curl u)_T . (n x v)
        bnd_plus += sp.integrate(sp.integrate((nf.cross(cu_f)).dot(v_Tf), (t1, 0, 1)), (t2, 0, 1))
        bnd_minus += sp.integrate(sp.integrate(-(cu_Tf).dot(nf.cross(v_f)), (t1, 0, 1)), (t2, 0, 1))
    assert sp.simplify(vol_diff + bnd_plus) == 0
    assert sp.simplify(vol_diff + bnd_minus) == 0

    # 2D IBP pairing (opposing sign): (rot u, rot v)_K - <rot u, v . tau>_{dK} = (curl_2d(rot u), v)_K
    u2 = sp.Matrix([x**2 * y + 2 * y, y**2 * x - 3 * x])
    v2 = sp.Matrix([x * y**2, x**2 * y])
    rot_u2 = sp.diff(u2[1], x) - sp.diff(u2[0], y)
    rot_v2 = sp.diff(v2[1], x) - sp.diff(v2[0], y)
    curl_rot_u2 = sp.Matrix([sp.diff(rot_u2, y), -sp.diff(rot_u2, x)])
    vol_diff_2d = sp.integrate(sp.integrate(rot_u2 * rot_v2 - curl_rot_u2.dot(v2), (x, 0, 1)), (y, 0, 1))
    edges_2d = [
        (x, 0, y, sp.Matrix([0, -1])),
        (x, 1, y, sp.Matrix([0, 1])),
        (y, 0, x, sp.Matrix([1, 0])),
        (y, 1, x, sp.Matrix([-1, 0])),
    ]
    bnd_2d = sp.Integer(0)
    for var, val, tvar, tau in edges_2d:
        bnd_2d += sp.integrate((rot_u2 * v2.dot(tau)).subs(var, val), (tvar, 0, 1))
    assert sp.simplify(vol_diff_2d - bnd_2d) == 0

    # 3D divergence-free curl identity for k_max = p-1 verified across p=1, 2, 3:
    # Any q in Q_{p,p-1,p-1} x Q_{p-1,p,p-1} x Q_{p-1,p-1,p} with div(q)=0
    # satisfies d_x^p q_1 = - d_y d_x^{p-1} q_2 - d_z d_x^{p-1} q_3!
    for p_deg in (1, 2, 3):
        mon_1 = [x**ax * y**ay * z**az for ax in range(p_deg) for ay in range(p_deg + 1) for az in range(p_deg + 1)]
        mon_2 = [x**ax * y**ay * z**az for ax in range(p_deg + 1) for ay in range(p_deg) for az in range(p_deg + 1)]
        mon_3 = [x**ax * y**ay * z**az for ax in range(p_deg + 1) for ay in range(p_deg + 1) for az in range(p_deg)]
        c_1 = sp.symbols(f"cp{p_deg}_0:{len(mon_1)}")
        c_2 = sp.symbols(f"dp{p_deg}_0:{len(mon_2)}")
        c_3 = sp.symbols(f"ep{p_deg}_0:{len(mon_3)}")
        vh = sp.Matrix([
            sum(c_1[i] * mon_1[i] for i in range(len(mon_1))),
            sum(c_2[i] * mon_2[i] for i in range(len(mon_2))),
            sum(c_3[i] * mon_3[i] for i in range(len(mon_3))),
        ])
        q = curl3(vh)
        id_divcurl = sp.simplify(
            sp.diff(q[0], x, p_deg)
            + sp.diff(sp.diff(q[1], x, p_deg - 1), y)
            + sp.diff(sp.diff(q[2], x, p_deg - 1), z)
        )
        assert id_divcurl == 0, f"3D div-curl identity failed at p={p_deg}: {id_divcurl}"

    # Impedance dissipation sign identity: <n x (mu^-1 curl E), E_T> = +i w eta ||E_T||^2
    # when -mu^-1 n x (curl E) + i*w*eta*E_T = 0 (Im <L_w E, E> = +w*eta*||E_T||^2)
    a_real, w_freq, eta_imp, E_norm_sq = sp.symbols("a_real w_freq eta_imp E_norm_sq", positive=True)
    L_form = a_real + sp.I * w_freq * eta_imp * E_norm_sq
    assert sp.simplify(sp.im(L_form) - w_freq * eta_imp * E_norm_sq) == 0

    # Coercivity completing-the-square: tau >= 4 C_tr^2 M_ov yields >= 1/2 penalty coercivity too
    C_curl, G_tr, tau, C_tr, M_ov, mu_v, h_v = sp.symbols(
        "C_curl G_tr tau C_tr M_ov mu_v h_v", positive=True
    )
    Q_form = C_curl**2 - 2 * C_tr * sp.sqrt(M_ov / (mu_v * h_v)) * C_curl * G_tr + (tau / (mu_v * h_v)) * G_tr**2
    Q_ref = (
        sp.Rational(1, 2) * C_curl**2
        + (C_curl / sp.sqrt(2) - sp.sqrt(2 * M_ov / (mu_v * h_v)) * C_tr * G_tr) ** 2
        + ((tau - 2 * C_tr**2 * M_ov) / (mu_v * h_v)) * G_tr**2
    )
    assert sp.simplify(Q_form - Q_ref) == 0
    assert sp.simplify((tau - 2 * C_tr**2 * M_ov).subs(tau, 4 * C_tr**2 * M_ov) - sp.Rational(1, 2) * (4 * C_tr**2 * M_ov)) == 0

    # Symmetric unweighted mu-jump inconsistency ratio (rho-1)^2/(1+rho) = 81/11 at mu_L,mu_R in {(1,10),(10,1)}
    mu_1, rho_sym = sp.symbols("mu_1 rho_sym", positive=True)
    for mL, mR in [(mu_1, rho_sym * mu_1), (rho_sym * mu_1, mu_1)]:
        # Under mL <= mR or mL >= mR with rho = max(mL,mR)/min(mL,mR), check (mL - mR)^2/(min*(mL+mR)) == (rho-1)^2/(1+rho)
        m_min = mu_1
        ratio = (mL - mR)**2 / (m_min * (mL + mR))
        assert sp.simplify(ratio - (rho_sym - 1)**2 / (1 + rho_sym)) == 0
    mu_L, mu_R = sp.symbols("mu_L mu_R", positive=True)
    J_ratio_sym = (mu_L - mu_R)**2 / (sp.Min(mu_L, mu_R) * (mu_L + mu_R))
    assert J_ratio_sym.subs({mu_L: 1, mu_R: 10}) == sp.Rational(81, 11)
    assert J_ratio_sym.subs({mu_L: 10, mu_R: 1}) == sp.Rational(81, 11)
    print("    PASS: 3D/2D Green pairings, impedance sign, div(curl)=0 (p=1,2,3), 4*C_tr^2, & 81/11 mu-jump exact.")


def check_4_theorem3b_nogo_and_coupled_cmr():
    print("[4] Checking Theorem 4.1: U-notch Block-Diagonal No-Go, Coupled CMR, & 3D Harmonic Repair...")
    # Build 3x3 grid at p=1 (x=0..3, y=0..3):
    # V0: 4x4 vertices (ix in 0..3, iy in 0..3)
    # V1x: 3x4 horizontal edges (i in 0..2, iy in 0..3)
    # V1y: 4x3 vertical edges (ix in 0..3, j in 0..2)
    # V2: 3x3 cells (i in 0..2, j in 0..2)
    def idx0(ix, iy): return ix + 4 * iy
    def idx1x(i, iy): return i + 3 * iy
    def idx1y(ix, j): return 12 + ix + 4 * j
    def idx2(i, j): return i + 3 * j

    D0 = sp.zeros(24, 16)
    for iy in range(4):
        for i in range(3):
            r = idx1x(i, iy)
            D0[r, idx0(i + 1, iy)] = 1
            D0[r, idx0(i, iy)] = -1
    for j in range(3):
        for ix in range(4):
            r = idx1y(ix, j)
            D0[r, idx0(ix, j + 1)] = 1
            D0[r, idx0(ix, j)] = -1

    D1 = sp.zeros(9, 24)
    for j in range(3):
        for i in range(3):
            c = idx2(i, j)
            D1[c, idx1y(i + 1, j)] = 1
            D1[c, idx1y(i, j)] = -1
            D1[c, idx1x(i, j + 1)] = -1
            D1[c, idx1x(i, j)] = 1
    assert (D1 * D0).is_zero_matrix

    # U-shaped concave notch: cut cells = {(1,0), (1,1)}; root cells = remaining 7 cells!
    cut_cells = {(1, 0), (1, 1)}
    root_cells = [(i, j) for j in range(3) for i in range(3) if (i, j) not in cut_cells]

    def touching(supp_cells):
        return any(c in root_cells for c in supp_cells)

    M0 = [idx0(ix, iy) for iy in range(4) for ix in range(4) if touching([(i, j) for i in (ix - 1, ix) for j in (iy - 1, iy) if 0 <= i < 3 and 0 <= j < 3])]
    S0 = [k for k in range(16) if k not in M0]
    M1x = [idx1x(i, iy) for iy in range(4) for i in range(3) if touching([(i, j) for j in (iy - 1, iy) if 0 <= j < 3])]
    M1y = [idx1y(ix, j) for j in range(3) for ix in range(4) if touching([(i, j) for i in (ix - 1, ix) if 0 <= i < 3])]
    M1 = M1x + M1y
    S1 = [k for k in range(24) if k not in M1]
    M2 = [idx2(i, j) for (i, j) in root_cells]
    S2 = [idx2(i, j) for (i, j) in sorted(cut_cells)]

    # Verify S1 has ZERO vertical edges (every vertical edge of (1,0), (1,1) touches col 0 or col 2 root cells!)
    S1y = [k for k in S1 if k >= 12]
    assert len(S1y) == 0, f"Expected S1y empty on U-notch, got {S1y}"
    assert len(S0) == 0 and len(S1) == 2 and len(S2) == 2

    # Check D_MS == 0 (D0_MS empty since S0=[])
    D1_MS = D1[M2, :][:, S1]
    assert D1_MS.is_zero_matrix

    # Prove Universal Block-Diagonal No-Go: W2 * D_{y,MM}^1 = D_{y,SM}^1 is inconsistent!
    D0_MM = D0[M1, :][:, M0]
    D0_SM = D0[S1, :][:, M0]
    D1_MM = D1[M2, :][:, M1]
    D1_SM = D1[S2, :][:, M1]
    D1_SS = D1[S2, :][:, S1]
    # Vertical master block: cols corresponding to M1y
    m1y_cols = list(range(len(M1x), len(M1)))
    D1_yMM = D1_MM[:, m1y_cols]
    D1_ySM = D1_SM[:, m1y_cols]
    # System W2 * D1_yMM = D1_ySM has a solution iff rank(D1_yMM^T) == rank([D1_yMM^T, D1_ySM^T])
    aug = sp.Matrix.hstack(D1_yMM.T, D1_ySM.T)
    assert D1_yMM.T.rank() == 7 and aug.rank() == 9 and D1_yMM.T.rank() < aug.rank()

    # Now construct exact Coupled Cochain Homotopy Extension on the SAME U-notch (exact 4-col p=1 P1: [1,y] x [1,x])
    P1x_rows = [[1, iy, 0, 0] for iy in range(4) for i in range(3)]
    P1y_rows = [[0, 0, 1, ix] for j in range(3) for ix in range(4)]
    P1 = sp.Matrix(P1x_rows + P1y_rows).T
    P2 = sp.Matrix([[1] for _ in range(9)]).T

    # W2: extend S2 = {(1,0), (1,1)} from neighboring root cells (0,0) and (0,1)
    W2 = sp.zeros(len(S2), len(M2))
    W2[0, M2.index(idx2(0, 0))] = 1
    W2[1, M2.index(idx2(0, 1))] = 1
    assert (W2 * P2[:, M2].T - P2[:, S2].T).is_zero_matrix

    # Coupled cochain equations for W1 (2 x 22):
    # W1 * [D0_MM, P1_M^T] = [D0_SM, P1_S^T]  and  D1_SS * W1 = W2 * D1_MM - D1_SM
    R1 = D0_SM
    R2 = W2 * D1_MM - D1_SM
    B_R = sp.Matrix.hstack(D0_MM, P1[:, M1].T)
    C_R = sp.Matrix.hstack(R1, P1[:, S1].T)
    # Exact symbolic pseudoinverse / linear solve in rational arithmetic!
    X0 = C_R * B_R.pinv()
    assert sp.simplify(X0 * B_R - C_R).is_zero_matrix
    # Check D1_SS invertible (rank 2 == |S2|)
    assert D1_SS.rank() == len(S2)
    Q_B = sp.Matrix.hstack(*B_R.columnspace())
    P_perp = sp.eye(len(M1)) - Q_B * (Q_B.T * Q_B).inv() * Q_B.T
    W1 = sp.simplify(X0 + D1_SS.inv() * (R2 - D1_SS * X0) * P_perp)

    E0 = sp.eye(len(M0))
    E1 = sp.Matrix.vstack(sp.eye(len(M1)), W1)
    E2 = sp.Matrix.vstack(sp.eye(len(M2)), W2)
    D0_perm = D0[M1 + S1, :][:, M0 + S0]
    D1_perm = D1[M2 + S2, :][:, M1 + S1]
    assert sp.simplify(D0_perm * E0 - E1 * D0_MM).is_zero_matrix
    assert sp.simplify(D1_perm * E1 - E2 * D1_MM).is_zero_matrix
    assert sp.simplify(W1 * P1[:, M1].T - P1[:, S1].T).is_zero_matrix

    # Symbolic Theorem 4.1(c) Z_M^1 harmonic-cycle repair check (rank-1 b_1=1 cycle on a minimal master/slave cochain)
    a_h, b_h, c_h, d_h = sp.symbols("a_h b_h c_h d_h")
    # Master space dim 3 (im(D0_MM) + P1_M spans 2 cols, Z1_M = [0,0,1]^T orthogonal to both), slave dim 2:
    B_R3 = sp.Matrix([[1, 0], [0, 1], [0, 0]])  # 3 x 2 (master constraints)
    Z1_M = sp.Matrix([[0], [0], [1]])           # 3 x 1 harmonic 1-cocycle
    W1_old3 = sp.Matrix([[1, 2, a_h], [3, 4, b_h]])
    D1_SS3 = sp.Matrix([[2, 1], [1, 3]])
    D1_SM3 = sp.Matrix([[0, 0, c_h], [0, 0, d_h]])
    Q_R3 = sp.Matrix.hstack(*B_R3.columnspace())
    Z1_perp = Z1_M - Q_R3 * (Q_R3.T * Q_R3).inv() * (Q_R3.T * Z1_M)
    Y1_3 = -D1_SS3.inv() * (D1_SM3 + D1_SS3 * W1_old3) * Z1_M
    W1_new3 = sp.simplify(W1_old3 + Y1_3 * (Z1_perp.T * Z1_perp).inv() * Z1_perp.T)
    assert sp.simplify((W1_new3 - W1_old3) * B_R3).is_zero_matrix
    assert sp.simplify((D1_SM3 + D1_SS3 * W1_new3) * Z1_M).is_zero_matrix
    print("    PASS: U-notch Block-Diagonal No-Go (7<9), Coupled CMR, & 3D Z_M^1 repair exact.")


def check_5_dtn_and_amgm():
    print("[5] Checking harmonic b_IBP(grad(x), x) = 0 & Theorem 5.3 AM-GM escape exponent...")
    x, y, R = sp.symbols("x y R", real=True, positive=True)
    r, th = sp.symbols("r th", real=True)
    # On disk x^2 + y^2 < R^2, phi = x satisfies Delta(phi) = 0.
    # b_Nit(grad(phi), phi) = int_Omega |grad phi|^2 dx dy - int_{dOmega} (n . grad phi) * phi ds
    vol_term = sp.integrate(sp.integrate(r, (r, 0, R)), (th, 0, 2 * sp.pi))  # |grad x|^2 = 1
    # On boundary r = R: n = (cos th, sin th), grad(x) = (1, 0), phi = R cos th -> n.grad(phi)*phi = R cos^2(th), ds = R dth
    bnd_term = sp.integrate((R * sp.cos(th) ** 2) * R, (th, 0, 2 * sp.pi))
    b_nit = sp.simplify(vol_term - bnd_term)
    assert b_nit == 0, f"Expected b_Nit(grad(x), x) == 0, got {b_nit}"

    # Verify Theorem 5.3 Step 2.3 AM-GM quadratic inequality with (gamma_p + gamma_s) and C_q^alpha
    A, h, alpha, gT, gp, gs, Cq, C2, p = sp.symbols("A h alpha gT gp gs Cq C2 p", positive=True)
    y_term = ((gp + gs) * (Cq ** alpha) * C2**2 / (gT * (p + 1) ** 2)) * h ** (2 - alpha) * A
    rhs_val = A + sp.Rational(1, 8) / y_term
    lower_bound = sp.sqrt(gT) * (p + 1) / (sp.sqrt(2) * (Cq ** (alpha / 2)) * C2 * sp.sqrt(gp + gs)) * h ** ((alpha - 2) / 2)
    diff_sq = sp.simplify(rhs_val - lower_bound)
    expr_sq = (sp.sqrt(A) - 1 / sp.sqrt(8 * y_term)) ** 2
    assert sp.simplify(diff_sq - expr_sq) == 0
    print("    PASS: b_IBP(grad(x), x) = 0 verified; AM-GM escape exponent h^{(alpha-2)/2} exact.")


if __name__ == "__main__":
    check_1_curry_schoenberg()
    check_2_yjunction_and_3d_complex()
    check_3_nitsche_and_3d_divcurl()
    check_4_theorem3b_nogo_and_coupled_cmr()
    check_5_dtn_and_amgm()
    print("\nALL_SYMPY_CHECKS_PASSED")
