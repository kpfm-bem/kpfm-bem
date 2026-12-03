# SPDX-License-Identifier: GPL-3.0-or-later
# Copyright (C) 2026 Universidad de Murcia
# Authors: Elisa Palacios-Lidón and Andrés M. Somoza

"""Kernel-grid utilities: the regular kernel grid, rasterization of a radial weight density
onto it, and the polynomial fit in the local height h of the flat-film kernels (the flat
cache: K_A(h) ~ K0 + h K1 + h^2 K2 + ...)."""

import numpy as np


# ----------------------------------------------------------------------
# Geometry helpers
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Conservative rasterization of unstructured BEM panel coefficients
# ----------------------------------------------------------------------


# ----------------------------------------------------------------------
# Flat local-thickness basis
# ----------------------------------------------------------------------

def fit_flat_kernel_basis(offsets_nm,kernels,degree=2):
    """
    Polynomial basis K(h) = sum_n h^n K_n.

    offsets_nm : M
    kernels    : M x NyK x NxK
    """
    h=np.asarray(offsets_nm,float)
    Y=np.asarray(kernels,float)

    degree=min(int(degree),len(h)-1)
    A=np.column_stack([h**n for n in range(degree+1)])
    coef=np.linalg.lstsq(A,Y.reshape(len(h),-1),rcond=None)[0]
    coef=coef.reshape((degree+1,)+Y.shape[1:])

    pred=np.tensordot(A,coef,axes=(1,0))
    err=np.linalg.norm(pred-Y)/(np.linalg.norm(Y)+1e-300)

    return coef,{
        "degree":degree,
        "training_relative_error":float(err),
        "offsets_nm":h.tolist(),
    }


