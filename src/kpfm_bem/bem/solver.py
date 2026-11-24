# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza
"""Assembly and solution of the dense BEM system of tip + sample: the 1 V and charge states and
their z-derivatives (AM: C, C', V; FM: C'', V) with one LU factorization."""

from time import perf_counter
import numpy as np
from scipy.linalg import lu_factor, lu_solve
from kpfm_bem.bem import panels as bem
from kpfm_bem.bem import panels_accel as bem_accel

from kpfm_bem.bem.tip_surface import _curved_tip_operands, _tip_mesh_state


def _assemble_moving_tip_analytic_derivatives(sample, physics):
    """Moving-tip blocks at z=0 and their exact first/second z derivatives.

    Analytic derivatives of the degree-5 quadrature for rigid vertical motion
    of the curved tip; the sample-source block uses the reciprocal-distance
    kernel on the flat sample panels.
    """
    if not bem.analytic_z_derivatives_available():
        raise RuntimeError("analytic tip derivatives require Numba")
    st=_tip_mesh_state(sample,physics,0.0)
    o=_curved_tip_operands(sample,st)
    z_plane=float(sample["z_plane"])
    sc=np.ascontiguousarray(sample["surface_centroids"],dtype=np.float64)
    sa=np.ascontiguousarray(sample["surface_areas"],dtype=np.float64)
    sn=np.ascontiguousarray(sample["surface_normals"],dtype=np.float64)
    lam=float(sample["lambda"])
    if "surface_qp" not in sample:
        stri=np.ascontiguousarray(sample["surface_triangles"],dtype=np.float64)
        qps=np.ascontiguousarray(bem.triangle_quadrature_points(stri),dtype=np.float64)
        qpsi=np.ascontiguousarray(bem.reflect_in_plane(qps,z_plane),dtype=np.float64)
    weights4pi=np.ascontiguousarray(np.asarray(bem._WTRI,float)/(4.0*np.pi),dtype=np.float64)

    # pixel samples: one-point rule for far probe/sample panel pairs (6 sizes)
    far=float(physics.get("far_rule",6.0)) if "surface_qp" in sample else 0.0
    A_tt,A1_tt,A2_tt=bem_accel.single_layer_zderivs_weighted(
        o["x"],o["qpt"],o["qpti"],o["wt4"],0.0,2.0,singular_same_mesh=True,self_free=o["self_free"],far=far)
    r,c,d=o["near"]
    A_tt[r,c]+=d                      # refined near field, direct part (z independent)
    if "surface_qp" in sample:
        # curved sample panels (pixel quadtree): per-point weights on the exact surface
        qpc=np.ascontiguousarray(sample["surface_qp"],dtype=np.float64)
        A_ts,A1_ts,A2_ts=bem_accel.single_layer_zderivs_weighted(
            o["x"],qpc,np.ascontiguousarray(bem.reflect_in_plane(qpc,z_plane),dtype=np.float64),
            np.ascontiguousarray(sample["surface_wq"]/(4.0*np.pi),dtype=np.float64),
            1.0,1.0,singular_same_mesh=False,far=far)
        _refine_tip_sample_columns(sample,o["x"],z_plane,A_ts,A1_ts,A2_ts)
    else:
        A_ts,A1_ts,A2_ts=bem_accel.single_layer_zderivs_reciprocal_from_qp(
            o["x"],qps,qpsi,sa,weights4pi,1.0,1.0,singular_same_mesh=False)
    K_st,K1_st,K2_st=bem_accel.normal_derivative_zderivs_weighted(
        sc,sn,o["qpt"],o["qpti"],o["wt4"],-1.0,1.0,same_surface=False,include_image=True,far=far)

    st.update({"A_tt":A_tt,"A_ts":A_ts,"A_st":2.0*lam*K_st})
    d1={"tt":A1_tt,"ts":A1_ts,"st":2.0*lam*K1_st}
    d2={"tt":A2_tt,"ts":A2_ts,"st":2.0*lam*K2_st}
    return st,d1,d2


def _refine_tip_sample_columns(sample, tip_x, z_plane, A, A1, A2, eta=3.0, max_children=16):
    """Near-field quadrature for probe rows / sample-block sources.

    A sample block whose centre lies within eta block sides of a probe
    collocation point is integrated on m x m children with child side
    <= 0.4 x that distance (m <= max_children); its whole column (all probe
    rows, and the z-derivative columns) is replaced.  Needed when the blocks
    under the apex are not small compared with the tip-sample distance
    (small gaps)."""
    rule=sample.get("refined_rule")
    if rule is None:
        return
    from scipy.spatial import cKDTree
    # "rule_centroids" (optional): decide the refinement on a reference
    # geometry (e.g. the flat film) so that it does not switch with the heights
    bx=np.asarray(sample.get("rule_centroids",sample["surface_centroids"]),float)
    side=2.0*np.asarray(sample["blocks"],float)[:,2]
    dist,_=cKDTree(np.asarray(tip_x,float)).query(bx)
    sel=np.flatnonzero(dist<eta*side)
    if len(sel)==0:
        return
    m=np.clip(np.ceil(side[sel]/(0.4*np.maximum(dist[sel],1e-30))),2,max_children).astype(int)
    for mm in np.unique(m):
        idx=sel[m==mm]
        q,w=rule(idx,int(mm))
        q=np.ascontiguousarray(q,dtype=np.float64)
        a,a1,a2=bem_accel.single_layer_zderivs_weighted(
            np.ascontiguousarray(tip_x,dtype=np.float64),q,
            np.ascontiguousarray(bem.reflect_in_plane(q,z_plane),dtype=np.float64),
            np.ascontiguousarray(w/(4.0*np.pi),dtype=np.float64),1.0,1.0,singular_same_mesh=False)
        A[:,idx]=a; A1[:,idx]=a1; A2[:,idx]=a2


def _block_ax(blocks, x, nt):
    """Apply a derivative A block set to a full state vector."""
    xt=x[:nt]; xs=x[nt:]
    top=blocks["tt"]@xt + blocks["ts"]@xs
    bot=blocks["st"]@xt
    return np.concatenate((top,bot))


def _block_at_y(blocks, y, nt):
    """Apply the transpose of a derivative A block set."""
    yt=y[:nt]; ys=y[nt:]
    top=blocks["tt"].T@yt + blocks["st"].T@ys
    bot=blocks["ts"].T@yt
    return np.concatenate((top,bot))


def _normalize_kpfm_modes(modes):
    """Return a validated tuple containing AM and/or FM.

    Accepts "AM", "FM", "BOTH", or an iterable of the explicit mode names.
    """
    if modes is None:
        return ("AM", "FM")
    if isinstance(modes, str):
        key = modes.strip().upper()
        if key == "BOTH":
            return ("AM", "FM")
        if key in ("AM", "FM"):
            return (key,)
        raise ValueError("KPFM modes must be 'AM', 'FM', or 'BOTH'")
    out = []
    for mode in modes:
        key = str(mode).strip().upper()
        if key not in ("AM", "FM"):
            raise ValueError("KPFM modes may contain only 'AM' and 'FM'")
        if key not in out:
            out.append(key)
    if not out:
        raise ValueError("At least one KPFM mode is required")
    return tuple(out)


def solve_am_fm_joint_lu(sample, physics, derivative_step_nm=None, profile=None,
                          modes=("AM", "FM")):
    """Exact AM/FM solve with one LU factorization of the central matrix A0.

    Forward states x0, x1 (and x2 for FM) give C, C' (C''); transposed solves
    y0, y1 (y2) give the adjoint kernels.  ``modes=("AM",)`` skips the
    second-order states.
    """
    modes = _normalize_kpfm_modes(modes)
    want_am = "AM" in modes
    want_fm = "FM" in modes

    t_total = perf_counter() if profile is not None else None
    h_nm=(float(physics.get("fm_dz_nm",0.20))
          if derivative_step_nm is None else float(derivative_step_nm))
    h=h_nm*1e-9
    gap=float(physics["gap_nm"])*1e-9
    if gap <= 0:
        raise ValueError("Need positive tip-surface gap")
    if not bem.analytic_z_derivatives_available():
        raise RuntimeError("the analytic tip-height derivatives need the Numba kernels")
    t_assembly = perf_counter() if profile is not None else None
    # first and second tip-height derivatives of the moving-tip blocks are assembled together;
    # the KPFM mode only changes the subsequent solves
    zero,d1,d2=_assemble_moving_tip_analytic_derivatives(sample,physics)
    if profile is not None:
        profile["moving_tip_derivative_method"]="analytic"
        profile["moving_tip_analytic_assembly_s"]=perf_counter()-t_assembly

    if zero is None:
        raise RuntimeError("joint derivative assembly failed to retain z=0 state")

    nt=int(zero["n_tip"])
    ns=int(len(sample["surface_faces"]))
    ta=np.asarray(zero["tip_areas"],float)
    sa=np.asarray(sample["surface_areas"],float)

    t0 = perf_counter() if profile is not None else None
    # A0 is Fortran-ordered (the transpose of a C-ordered buffer) so that LAPACK
    # factorizes it in place; pixel samples write A_ss straight into it.
    A0T=np.empty((nt+ns,nt+ns),float)
    A0=A0T.T
    A0[:nt,:nt]=zero["A_tt"]
    A0[:nt,nt:]=zero["A_ts"]
    A0[nt:,:nt]=zero["A_st"]
    if sample.get("A_ss_fill_T") is not None:
        sample["A_ss_fill_T"](A0T[nt:,nt:])
    else:
        A0[nt:,nt:]=sample["A_ss"]
    rhs=np.zeros(nt+ns,float)
    rhs[:nt]=bem.EPS0
    # Equilibration of the probe rows (potential rows ~ 1e-10 m vs O(1)
    # interface rows): rows divided by R.  Exact: x and the interface part of
    # the adjoint are unchanged; it lowers the condition number, i.e. the
    # roundoff noise of the solution (~1e-6 relative without it, chaotic in the
    # input).  tip_row_scale=0 gives the unscaled system.
    rs=physics.get("tip_row_scale",1.0)
    if rs:
        rs=float(rs)/(float(physics["tip_radius_nm"])*1e-9)
        A0[:nt,:]*=rs; rhs[:nt]*=rs
        d1={k:(v*rs if k in ("tt","ts") else v) for k,v in d1.items()}
        if d2 is not None:
            d2={k:(v*rs if k in ("tt","ts") else v) for k,v in d2.items()}
    if profile is not None:
        profile["dense_system_compose_s"] = perf_counter() - t0
        t0 = perf_counter()

    fac=lu_factor(A0,overwrite_a=True,check_finite=False)
    if profile is not None:
        profile["lu_factor_s"] = perf_counter() - t0
        t0 = perf_counter()

    x0=lu_solve(fac,rhs,check_finite=False)
    x1=lu_solve(fac,-_block_ax(d1,x0,nt),check_finite=False)
    x2=None
    if want_fm:
        x2=lu_solve(
            fac,-(_block_ax(d2,x0,nt)+2.0*_block_ax(d1,x1,nt)),
            check_finite=False,
        )
    if profile is not None:
        profile["forward_lu_solves_s"] = perf_counter() - t0
        t0 = perf_counter()

    C=np.dot(x0[:nt],ta)
    Cp=np.dot(x1[:nt],ta)
    common={
        "C":C,"Cprime":Cp,
        "surface_centroids":sample["surface_centroids"],
        "surface_areas":sa,"tip_xy":np.zeros(2),
        "local_surface_z":float(zero["local_surface_z"]),
        "joint_derivative_step_nm":h_nm,
        "z_derivative_method":"analytic",
    }

    # Adjoint KPFM kernels: with A0^T y0 = l (tip panel areas) and the same
    # derivative hierarchy, the charge induced on the grounded tip by a
    # panel-constant free charge sigma on the interface is ff * sigma . y_s,
    # ff = 2/(1+eps_r).  K^(k) = -ff * y^(k)_sample / C^(k) is the exact
    # response of the DISCRETE system; it is the accurate form against the
    # exact sphere/film solution (kpfm-bem validate exact).
    ff=2.0/(1.0+float(sample["eps_r"]))
    lvec=np.zeros_like(x0)
    lvec[:nt]=ta
    y0=lu_solve(fac,lvec,trans=1,check_finite=False)
    y1=lu_solve(fac,-_block_at_y(d1,y0,nt),trans=1,check_finite=False)
    y2=None
    if want_fm:
        y2=lu_solve(fac,-(_block_at_y(d2,y0,nt)+2.0*_block_at_y(d1,y1,nt)),
                    trans=1,check_finite=False)
    if profile is not None:
        profile["adjoint_lu_solves_s"] = perf_counter() - t0
        t0 = perf_counter()

    result={}
    if want_am:
        Kam=(-ff*y1[nt:])/Cp
        AM=dict(common)
        AM.update({"K_row":Kam,"w_am":Kam/sa})
        result["AM"]=AM
    if want_fm:
        Cpp=np.dot(x2[:nt],ta)
        Kfm=(-ff*y2[nt:])/Cpp
        FM=dict(common)
        FM.update({"Csecond":Cpp,"K_row":Kfm,"w_fm":Kfm/sa})
        result["FM"]=FM

    if profile is not None:
        profile["adjoint_kernel_finalize_s"] = perf_counter() - t0
        profile["total_s"] = perf_counter() - t_total
        profile["n_tip_faces"] = int(nt)
        profile["n_sample_faces"] = int(ns)
        profile["matrix_n"] = int(nt+ns)
        profile["requested_modes"] = list(modes)
    return result


def prepare_bem_fast(numba_threads=None):
    """Compiled degree-5 assembly; the adaptive near-panel quadrature of bem/panels.py is
    switched off (the curved near-field rules of the tip and the quadtree replace it)."""
    status = bem.set_numba_bem(True, threads=numba_threads)
    bem.set_near_quadrature(False)
    return {
        "numba": status,
        "near_quadrature": False,
    }
