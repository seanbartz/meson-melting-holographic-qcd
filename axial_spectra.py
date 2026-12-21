#!/usr/bin/env python3
# axial_spectra.py
# Compute axial vector meson spectral functions in holographic QCD

import os
import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.integrate import solve_ivp
from chiral_solve_complete import calculate_sigma_values, SOLVER_SCHEME
import meson_core as mc

# Global parameters (defaults that can be overridden)
# mu = 0  # MeV, Chemical Potential
# T = 15  # MeV, Temperature
# mq = 9  # Quark mass
# mq_tolerance = 0.01
kappa = 1  # Constant

# Integration parameters
ui = 1e-2
uf = 1-(1e-4)
ucount = 1000

# # Frequency range
# wi = 700
# wf = 2400
# wcount = 170
# wresolution = 0.01

# Global variable for chi interpolation
chi_interp = None
# Track whether the most recent run loaded cached data
last_used_cache = False
# FWHM (MeV) of each peak of the most recent run, aligned with its peakws (NaN where unresolved)
last_peak_fwhm = np.array([])

#Blackness function. Returns f(u) and f'(u) as a list
def f(u, Q):
    f = 1-((1+(Q**2))*(u**4))+((Q**2)*(u**6))
    f_p = -4*(1+Q**2)*u**3 + 6*Q**2*u**5
    return [f, f_p]
    
#Dilaton field.
def phi(u, zh, mug):
    phi = (mug**2)*(zh**2)*(u**2)
    phi_p = 2*u*(mug**2)*(zh**2)
    return [phi, phi_p]
    
#440 MeV. The confinement scale
def mu_g():
    return  440
    
#Related to black hole charge. Must return a value from 0 < Q^2 < 2
#Manually checked for mu = 0
def Q_func(zh, mu_value=None):
    global q #Prevents function from interpreting q as a local variable
    kappa = 1
    
    # Use provided mu value if given, otherwise use global mu
    mu_val = mu_value if mu_value is not None else mu
    
    # Initialize q variable to ensure it exists before use
    if 'q' not in globals():
        global q
        q = 0
    
    if mu_val == 0:
        q = 0
    else:
        if q == 0:
            q = (mu_val**3 + kappa * np.pi * T * mu_val * (kappa * np.pi * T + np.sqrt((kappa * np.pi * T)**2 + 2 * mu_val**2))) / (2 * kappa**3)
    return mu_val * zh / kappa

#Black Hole Horizon. calculated from T, mu, and k
#Manually checked for mu = 0
def z_h(T_value=None, mu_value=None):
    # Use provided values if given, otherwise use globals
    T_val = T_value if T_value is not None else T
    mu_val = mu_value if mu_value is not None else mu
    kappa = 1
    
    if mu_val == 0:
        return 1 / (np.pi * T_val)
    
    return ((-T_val * np.pi * (kappa**2)) + ((kappa**2) * np.sqrt((T_val**2 * np.pi**2) + (2 * mu_val**2 / kappa**2)))) / mu_val**2   

# Reference values of the chiral potential (the earlier paper): gamma = -22.6, lambda4 = 4.2
GAMMA_DEFAULT = -22.6
LAMBDA4_DEFAULT = 4.2

#Values of lambda 1, 3, 4.  lambda3 = gamma/(6 sqrt 2)
def lam_function(lambda1_value=7.438, gamma_value=GAMMA_DEFAULT, lambda4_value=LAMBDA4_DEFAULT):
    return (lambda1_value, gamma_value/(6*(2**(1/2))), lambda4_value)

def calculate_variables(lambda1_value=7.438, T_value=None, mu_value=None,
                        gamma_value=GAMMA_DEFAULT, lambda4_value=LAMBDA4_DEFAULT):
    mug = mu_g()
    zh = z_h(T_value, mu_value)
    Q = Q_func(zh, mu_value)
    lambda1, lambda3, lambda4 = lam_function(lambda1_value, gamma_value, lambda4_value)
    g5 = 2*np.pi
    zeta = np.sqrt(3)/(2*np.pi)
    return (mug, zh, Q, lambda1, lambda3, lambda4, g5, zeta)

#Coefficients
def d2():
    return 0

def d4(w, zh, mug, d_0, d_2):
    return (1/64)*(
        (32*d_2*(zh**2)*(mug**2))
        - (8*d_2*(zh**2)*(w**2))
        + (4*d_0*(zh**4)*(mug**2)*(w**2))
        - (3*d_0*(zh**4)*(w**4))
    )

def b2():
    return 1

def b4(w, g5, zh, mq, zeta, mug, b_2):
    b_4 = (b_2/8)*(
        (g5**2*mq**2*zh**2*zeta**2)
        +(4*zh**2*mug**2)
        -(zh**2*w**2)
    )
    return b_4

def b5(g5, mq, zh, zeta, b_2, d_2):
    b_5 = (2/15)*(
        b_2 * d_2 * (g5**2) * mq * zh * zeta
    )
    return b_5

def b6(w, g5, zh, zeta, mq, mug, Q, sigma, b_2, b_4, d_2):
    b_6 = (1/24)*(
        8*b_2
        + b_2*(d_2**2)*(g5**2)
        + 8*b_2*(Q**2)
        + b_4*(g5**2)*(mq**2)*(zh**2)*(zeta**2)
        + 8 * b_4*zh**2*mug**2
        + 2*b_2*(g5**2)*mq*(zh**4)*sigma
        - b_4*(zh**2)*(w**2)
    )
    return b_6

def b7(w, g5, zh, zeta, mq, mug, Q, sigma, b_2, b_4, b_5, d_2, d_4):
    b_7 = (1/(35*zeta))*(
        2*b_4*d_2*(g5**2)*mq*zh*(zeta**2)
        + 2*b_2*d_4*(g5**2)*mq*(zh**5)*(zeta**2)
        + b_5*(g5**2)*(mq**2)*(zh**2)*(zeta**3)
        + 10*b_5*(zh**2)*zeta*(mug**2)
        + 2*b_2*d_2*(g5**2)*(zh**3)*sigma
        - b_5*(zh**2)*zeta*(w**2)
    )
    return b_7

def h(w, g5, zh, zeta, mq, b_2, h_0):
    return (h_0*zh**2/(2*b_2))*((-w**2)+(g5**2*mq**2*zeta**2))

def h0():
    return 1

def h1():
    return 0

def h2():
    return 0

def h3(w, g5, zh, mug, zeta, mq, lambda3, h_0, h_1):
    return (
        (-2*h_0*g5**2*mq**3*zh**3*zeta**3*lambda3)
        +(h_1/3)*(
            (-w**2*zh**2)
            +(g5**2*mq**2*zh**2*zeta**2)
            +(2*zh**2*mug**2)
        )
    )

def h4(w, g5, mq, zh, mug, zeta, sigma, lambda3, b_2, b_4, h_h, h_0, h_1, h_2):
    return (
        (-3/4)*h_1*g5**2*mq**3*zh**3*zeta**3*lambda3
        + (h_2/8) * (
            -w**2*zh**2
            +g5**2*mq**2*zh**2*zeta**2
            +4*zh**2*mug**2
        )
        + (h_h/8) * (
            -6*b_4
            +2*b_2*zh**2*mug**2
        )
        + (h_0/8) * (
            9*g5**2*mq**4*zh**4*zeta**4*lambda3**2
            +2*g5**2*mq*zh**4*sigma
        )
    )

def h5(w, g5, zh, zeta, mq, mug, sigma, Q, lambda1, lambda3, lambda4, h_h, h_0, h_1, h_2, h_3, b_5):
    return (
        -(8*b_5*h_h/15)
        -(2/5)*h_2*g5**2*mq**3*zh**3*zeta**3*lambda3
        + (h_3/15)*(
            -w**2*zh**2
            +g5**2*mq**2*zh**2*zeta**2
            +6*zh**2*mug**2
        )
        +(h_1/15)*(
            4
            +4*Q**2
            +9*g5**2*mq**4*zh**4*zeta**4*lambda3**2
            +2*g5**2*mq*zh**4*sigma
        )
        +(h_0/15)*(
            18*g5**2*mq**5*zh**5*zeta**5*lambda3**3
            -24*g5**2*mq**5*zh**5*zeta**5*lambda3*lambda4
            -8*g5**2*mq**3*zh**5*zeta**3*lambda3*mug**2
            +2*g5**2*mq**3*zh**5*zeta**3*lambda1*lambda3*mug**2
            -2*g5**2*mq**2*zh**5*zeta*lambda3*sigma
        )
    )

def h6(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, b_2, b_4, b_5, b_6, h_h, h_0, h_1, h_2, h_3, h_4):
    return (
        (-1/4)*h_3*g5**2*mq**3*zh**3*zeta**3*lambda3
        +(h_4/(24*zeta**2))*(
            -w**2*zh**2*zeta**2
            +g5**2*mq**2*zh**2*zeta**4
            +8*zh**2*zeta**2*mug**2
        )
        +(h_h/(24*zeta**2))*(
            4*b_2*zeta**2
            -10*b_5*zeta**2
            -10*b_6*zeta**2
            +4*b_2*Q**2*zeta**2
            +2*b_4*zh**2*zeta**2*mug**2
        )
        +(h_2/(24*zeta**2))*(
            8*zeta**2
            +8*Q**2*zeta**2
            +9*g5**2*mq**4*zh**4*zeta**6*lambda3**2
            +2*g5**2*mq*zh**4*zeta**2*sigma
        )
        +(h_1/(24*zeta**2))*(
            18*g5**2*mq**5*zh**5*zeta**7*lambda3**3
            -24*g5**2*mq**5*zh**5*zeta**7*lambda3*lambda4
            -8*g5**2*mq**3*zh**5*zeta**5*lambda3*mug**2
            +2*g5**2*mq**3*zh**5*zeta**5*lambda1*lambda3*mug**2
            -2*g5**2*mq**2*zh**5*zeta**3*lambda3*sigma
        )
        +(h_0/(24*zeta**2))*(
            -2*w**2*zh**2*zeta**2
            -2*Q**2*w**2*zh**2*zeta**2
            +g5**2*mq**2*zh**2*zeta**4
            +g5**2*mq**2*Q**2*zh**2*zeta**4
            -54*g5**2*mq**6*zh**6*zeta**8*lambda3**4
            +72*g5**2*mq**6*zh**6*zeta**8*lambda3**2*lambda4
            +24*g5**2*mq**4*zh**6*zeta**6*lambda3**2*mug**2
            -6*g5**2*mq**4*zh**6*zeta**6*lambda1*lambda3**2*mug**2
            -12*g5**2*mq**3*zh**6*zeta**4*lambda3**2*sigma
            +g5**2*zh**6*sigma**2
        )
    )

def h7(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, b_7, h_h, h_0, h_1, h_2, h_3, h_4, h_5, h_6):
    return (
        -12*b_7*h_h/35
        -6*h_4*g5**2*mq**3*zh**3*zeta**3*lambda3
        + (h_5/(35*zeta**2)) * (
            -w**2*zh**2*zeta**2
            +g5**2*mq**2*zh**2*zeta**4
            +10*zh**2*zeta**2*mug**2
        )
        + (h_3/(35*zeta**2)) * (
            12*zeta**2
            +12*Q**2*zeta**2
            +9*g5**2*mq**4*zh**4*zeta**6*lambda3**2
            +2*g5**2*mq*zh**4*zeta**2*sigma
        )
        + (h_2/(35*zeta**2)) * (
            18*g5**2*mq**5*zh**5*zeta**7*lambda3**3
            -24*g5**2*mq**5*zh**5*zeta**7*lambda3*lambda4
            -8*g5**2*mq**3*zh**5*zeta**5*lambda3*mug**2
            +2*g5**2*mq**3*zh**5*zeta**5*lambda1*lambda3*mug**2
            -2*g5**2*mq**2*zh**5*zeta**3*lambda3*sigma
        )
        + (h_1/(35*zeta**2)) * (
            -6*Q**2*zeta**2
            -2*w**2*zh**2*zeta**2
            -2*Q**2*w**2*zh**2*zeta**2
            +g5**2*mq**2*zh**2*zeta**4
            +g5**2*mq**2*Q**2*zh**2*zeta**4
            -54*g5**2*mq**6*zh**6*zeta**8*lambda3**4
            +72*g5**2*mq**6*zh**6*zeta**8*lambda3**2*lambda4
            +24*g5**2*mq**4*zh**6*zeta**6*lambda3**2*mug**2
            -6*g5**2*mq**4*zh**6*zeta**6*lambda1*lambda3**2*mug**2
            -12*g5**2*mq**3*zh**6*zeta**4*lambda3**2*sigma
            +g5**2*zh**6*sigma**2
        )
        + (h_0/(35*zeta**2)) * (
            -6*g5**2*mq**3*zh**3*zeta**5*lambda3
            -6*g5**2*mq**3*Q**2*zh**3*zeta**5*lambda3
            +18*g5**2*mq**4*zh**7*zeta**5*lambda3**3*sigma
            -25*g5**2*mq**4*zh**7*lambda3*lambda4*sigma
            -8*g5**2*mq**2*zh**7*zeta**3*lambda3*mug**2*sigma
            +2*g5**2*mq**2*zh**7*zeta**3*lambda1*lambda3*mug**2*sigma
            +4*g5**2*mq*zh**7*zeta*lambda3*sigma**2
        )
    )

def coefficients(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4):
    d_0 = 1
    d_2 = d2()
    d_4 = d4(w, zh, mug, d_0, d_2)
    
    b_2 = b2()
    b_4 = b4(w, g5, zh, mq, zeta, mug, b_2)
    b_5 = b5(g5, mq, zh, zeta, b_2, d_2)
    b_6 = b6(w, g5, zh, zeta, mq, mug, Q, sigma, b_2, b_4, d_2)
    b_7 = b7(w, g5, zh, zeta, mq, mug, Q, sigma, b_2, b_4, b_5, d_2, d_4)
    
    h_0 = h0()
    h_1 = h1()
    h_2 = h2()
    h_h = h(w, g5, zh, zeta, mq, b_2, h_0)
    h_3 = h3(w, g5, zh, mug, zeta, mq, lambda3, h_0, h_1)
    h_4 = h4(w, g5, mq, zh, mug, zeta, sigma, lambda3, b_2, b_4, h_h, h_0, h_1, h_2)
    h_5 = h5(w, g5, zh, zeta, mq, mug, sigma, Q, lambda1, lambda3, lambda4, h_h, h_0, h_1, h_2, h_3, b_5)
    h_6 = h6(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, b_2, b_4, b_5, b_6, h_h, h_0, h_1, h_2, h_3, h_4)
    h_7 = h7(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, b_7, h_h, h_0, h_1, h_2, h_3, h_4, h_5, h_6)
    
    return (b_2, b_4, b_5, b_6, b_7, h_0, h_1, h_2, h_3, h_4, h_5, h_6, h_7, h_h)

def a1(u, bs):
    b_2, b_4, b_5, b_6, b_7 = bs
    
    a_1 = ((b_2*(u**2))
           +(b_4*(u**4))
           +(b_5*(u**5))
           +(b_6*(u**6))
           +(b_7*(u**7))
           )
           
    
    a_1p = ((2*b_2*(u))
            +(4*b_4*(u**3))
            +(5*b_5*(u**4))
            +(6*b_6*(u**5))
            +(7*b_7*(u**6))
            )

    return [a_1, a_1p]

def a2(u, a, hs):
    h_0, h_1, h_2, h_3, h_4, h_5, h_6, h_7, h_h = hs
    a_2 = (h_0
        +(h_1*(u))
        +(h_2*(u**2))
        +(h_3*(u**3))
        +(h_4*(u**4))
        #+(h_6*(u**6))
        #+(h_7*(u**7))
        +(h_h*a[0]*np.log(u)))
    
    a_2p = (h_1
        +(2*h_2*(u))
        +(3*h_3*(u**2))
        +(4*h_4*(u**3))
        #+(6*h_6*(u**5))
        #+(7*h_7*(u**6))
        +(h_h*((a[1]*np.log(u))+(a[0]*(1/u))))
           )
    return [a_2, a_2p]

def a_s(u, w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4):
    b_2, b_4, b_5, b_6, b_7, h_0, h_1, h_2, h_3, h_4, h_5, h_6, h_7, h_h = coefficients(w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4)
    
    bs = (b_2, b_4, b_5, b_6, b_7)
    hs = (h_0, h_1, h_2, h_3, h_4, h_5, h_6, h_7, h_h)
    
    a_1 = a1(u, bs)
    a_2 = a2(u, a_1, hs)
    return (a_1, a_2)

#Axial Equation of Motion; Must be solved using solve_ivp
def Axial_eom(a, u, w, g5, Q, zh, mug, mq_value=None, chi_func=None):
    fu = f(u, Q)
    phiu = phi(u, zh, mug)
    
    # Use provided mq_value if given, otherwise use global mq
    mq_val = mq_value if mq_value is not None else mq
    
    # chi_func is passed explicitly so that joblib workers see it: a worker process has
    # its own copy of this module, in which the global chi_interp is None.  The old
    # fallback chi = 0 silently turned the axial spectrum into the vector one there.
    chi = chi_func if chi_func is not None else chi_interp
    if chi is None:
        raise RuntimeError("Axial_eom: no chiral field (chi_interp is None); refusing to use chi = 0")
    chiu = chi(u)
    
    a1, a2 = a
    
    a1p = a2
    a2p = ((a2*(
            (1/u)-(fu[1]/fu[0])+(phiu[1])
        ))
        -(
            a1*(
                (w**2)*(zh**2)/(fu[0]**2)
                -g5**2*chiu**2/(u**2*fu[0])
            )
        ))
    
    return [a1p, a2p]

#Asymptotic Solution at the Horizon
def psi_m(u, w, zh, Q):
    c = -complex(0, 1)*w*zh/(2*(2-(Q**2)))
    
    psim = (1-u)**(c)
    psim_p = -c*((1-u)**(c-1)) #psim_p = c*((1-u)**(-c))
    
    return [psim, psim_p]

# Version tag of the spectral solver, stored in the params file of every cached spectrum.
# Caches without it (or with another tag) predate the exact-Wronskian formula and the fix
# of chi = 0 in the parallel workers, and are never loaded.
SPECTRAL_SOLVER_VERSION = 'numba_refined_peaks_v2'

# Tolerances of the spectral integration (was LSODA at rtol 1e-8 with two separate solves)
SPECTRAL_RTOL = 1e-10
SPECTRAL_ATOL = 1e-30


def wronskian_growth(ui, uf, zh, mug, Q):
    """
    W(uf)/W(ui) for psi'' = (1/u - f'/f + phi') psi' + (...) psi.

    Abel's identity, W' = (1/u - f'/f + phi') W, integrates in closed form:
    W(uf) = W(ui) (uf/ui) (f(ui)/f(uf)) exp[phi(uf) - phi(ui)].
    """
    return (uf/ui)*(f(ui, Q)[0]/f(uf, Q)[0])*np.exp(phi(uf, zh, mug)[0] - phi(ui, zh, mug)[0])


def BA_from_horizon_data(psi1, psi1p, psi2, psi2p, W_uf, w, zh, Q, uf):
    """
    B/A from the two UV solutions at u = uf, with psi_m = (1-u)^c, c = -i w zh/(2(2-Q^2)),
    so that psi_m'/psi_m = i k, k = w zh/(2(2-Q^2)(1-uf)):

        B/A = (psi2' - i k psi2)/(psi1' - i k psi1)
        Re(B/A) = (psi1' psi2' + k^2 psi1 psi2)/(psi1'^2 + k^2 psi1^2)
        Im(B/A) = k W(uf)/(psi1'^2 + k^2 psi1^2),   W = psi1 psi2' - psi2 psi1'.

    W(uf) is passed in from Abel's identity rather than formed from psi1, psi2: at low T
    both grow like exp(phi(1)) ~ e^68 at T = 17 MeV, and the numerical difference
    psi1 psi2' - psi2 psi1' is then cancellation noise (PROJECT_ASSESSMENT.md §3.4b).
    The denominator is a sum of squares, so nothing else cancels.
    """
    k = w*zh/(2*(2 - Q**2)*(1 - uf))
    denom = psi1p**2 + (k*psi1)**2
    return complex((psi1p*psi2p + k**2*psi1*psi2)/denom, k*W_uf/denom)


class ChiGrid:
    """chi and dchi/du on a uniform u grid, for the compiled integrator (cubic Hermite)."""
    def __init__(self, u, chi, chip):
        self.u0 = float(u[0])
        self.du = float(u[1] - u[0])
        self.chi = np.ascontiguousarray(chi, dtype=float)
        self.chip = np.ascontiguousarray(chip, dtype=float)

    def __call__(self, u):
        return mc.hermite(float(u), self.u0, self.du, self.chi, self.chip)


def BA_array(ws, ui, uf, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, chi_grid):
    """
    B/A for an array of frequencies with the compiled integrator (meson_core), threaded
    over frequencies.  Same initial data (UV series a_s) and same formula as ``BA``.
    """
    ws = np.atleast_1d(np.asarray(ws, dtype=float))
    y0s = np.empty((len(ws), 4))
    for i, w in enumerate(ws):
        a_1, a_2 = a_s(ui, w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4)
        y0s[i] = (a_1[0], a_1[1], a_2[0], a_2[1])
    b = (mug*zh)**2
    ys, status = mc.legacy_two_solutions_array(y0s, float(ui), float(uf), (ws*zh)**2, b, float(Q)**2, float(g5)**2,
                                               chi_grid.u0, chi_grid.du, chi_grid.chi, chi_grid.chip,
                                               SPECTRAL_RTOL, SPECTRAL_ATOL)
    growth = wronskian_growth(ui, uf, zh, mug, Q)
    out = np.empty(len(ws), dtype=complex)
    for i, w in enumerate(ws):
        if status[i] != 0 or not np.all(np.isfinite(ys[i])):
            # Raise rather than return NaN: a NaN point would reach peak finding and the saved CSV
            raise RuntimeError(f"axial integration failed at w = {w} MeV (status {status[i]})")
        W_ui = y0s[i, 0]*y0s[i, 3] - y0s[i, 2]*y0s[i, 1]
        out[i] = BA_from_horizon_data(ys[i, 0], ys[i, 1], ys[i, 2], ys[i, 3], W_ui*growth, w, zh, Q, uf)
        if not np.isfinite(out[i].real) or not np.isfinite(out[i].imag):
            raise RuntimeError(f"axial spectral function not finite at w = {w} MeV: {out[i]}")
    return out


#Ratio of B and A
def BA(ui, uf, w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, chi_func=None):
    """
    B/A at one frequency.  With a ``ChiGrid`` (what initialize_chiral_field stores) the
    compiled integrator is used; with any other callable chi(u), scipy's solve_ivp (the
    reference path, ~100 times slower).
    """
    chi = chi_func if chi_func is not None else chi_interp
    if isinstance(chi, ChiGrid):
        return complex(BA_array([w], ui, uf, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4, chi)[0])

    a_1, a_2 = a_s(ui, w, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4)

    def eom2(u, y):
        d1 = Axial_eom(y[0:2], u, w, g5, Q, zh, mug, mq, chi_func)
        d2 = Axial_eom(y[2:4], u, w, g5, Q, zh, mug, mq, chi_func)
        return [d1[0], d1[1], d2[0], d2[1]]

    sol = solve_ivp(eom2, [ui, uf], [a_1[0], a_1[1], a_2[0], a_2[1]],
                    method='DOP853', rtol=SPECTRAL_RTOL, atol=SPECTRAL_ATOL)
    psi1, psi1p, psi2, psi2p = sol.y[:, -1]
    if sol.status != 0 or not np.all(np.isfinite(sol.y[:, -1])):
        # Raise rather than return NaN: a NaN point would reach peak finding and the saved CSV
        raise RuntimeError(f"axial integration failed at w = {w} MeV: {sol.message}")

    # Wronskian at ui from the UV series, carried to uf exactly
    W_ui = a_1[0]*a_2[1] - a_2[0]*a_1[1]
    W_uf = W_ui*wronskian_growth(ui, uf, zh, mug, Q)
    result = BA_from_horizon_data(psi1, psi1p, psi2, psi2p, W_uf, w, zh, Q, uf)
    if not np.isfinite(result.real) or not np.isfinite(result.imag):
        raise RuntimeError(f"axial spectral function not finite at w = {w} MeV: {result}")
    return result

def initialize_chiral_field(mq_value, mq_tolerance_value, T_value, mu_value, lambda1_value, ui_value, uf_value,
                            gamma_value=GAMMA_DEFAULT, lambda4_value=LAMBDA4_DEFAULT, branch='stable'):
    """
    Solve the chiral field and store it (module global chi_interp, a ChiGrid).

    branch: which solution to use when there are several (first-order region):
    'stable' = lowest free energy (equal-area construction on sigma(m_q)), 'broken' =
    largest sigma, 'restored' = smallest sigma.  The old code always took the smallest
    positive sigma, i.e. the restored branch even where it is metastable.
    Returns the selected sigma.
    """
    global chi_interp, last_branch_info
    import meson_spectra as ms

    v3 = gamma_value/(6*np.sqrt(2))
    result = calculate_sigma_values(mq_value, mq_tolerance_value, T_value, mu_value, lambda1_value, ui_value, uf_value,
                                    v3=v3, v4=lambda4_value)
    sigma_values = result["sigma_values"]
    if len(sigma_values) == 0:
        # Never fall back to a made-up chi: that used to produce saved garbage spectra
        raise RuntimeError(f"No chiral solution for mq={mq_value}, T={T_value}, mu={mu_value}, "
                           f"lambda1={lambda1_value}; refusing to compute a spectrum")
    u_values = result["u_values"]

    print(f"Sigma solutions found: {sigma_values}")
    print(f"Cube roots of sigma: {[f'{np.cbrt(s):.1f}' for s in sigma_values]}")

    if len(sigma_values) == 1:
        index = 0
    elif branch == 'broken':
        index = int(np.argmax(sigma_values))
    elif branch == 'restored':
        index = int(np.argmin(sigma_values))
    elif branch == 'stable':
        model = ms.Model(lam1=lambda1_value, gamma=gamma_value, lam4=lambda4_value, mq=mq_value, mu_g=mu_g())
        index = ms.stable_branch_index(result["d0_values"], T_value, mu_value, model)
    else:
        raise ValueError(f"unknown branch {branch!r}")
    selected_sigma = sigma_values[index]
    if len(sigma_values) > 1:
        print(f"{len(sigma_values)} solutions; using the {branch} branch: sigma = {selected_sigma}")
    last_branch_info = {'branch': branch, 'n_solutions': len(sigma_values), 'd0': float(result["d0_values"][index])}
    chi_interp = ChiGrid(u_values, result["chiral_fields"][index], result["chiral_derivatives"][index])
    return selected_sigma  # Return the selected sigma value

last_branch_info = {}

def clean_peaks(peakws, peakBAs, min_separation=10.0):
    """
    Clean peaks that are too close to each other, keeping only the one with largest spectral value.
    
    Args:
        peakws: Array of peak frequencies
        peakBAs: Array of spectral function values at peaks
        min_separation: Minimum separation between peaks in MeV (default: 10.0)
        
    Returns:
        Cleaned arrays of peak frequencies and spectral function values
    """
    if len(peakws) <= 1:
        return peakws, peakBAs
    
    # Sort peaks by frequency
    indices = np.argsort(peakws)
    sorted_peakws = peakws[indices]
    sorted_peakBAs = peakBAs[indices]
    
    # Identify peaks that are too close
    keep_mask = np.ones(len(sorted_peakws), dtype=bool)
    
    i = 0
    while i < len(sorted_peakws):
        # Find all peaks that are within min_separation of the current peak
        close_peak_indices = []
        j = i
        while j < len(sorted_peakws) and sorted_peakws[j] - sorted_peakws[i] <= min_separation:
            close_peak_indices.append(j)
            j += 1
        
        # If there are multiple peaks within min_separation
        if len(close_peak_indices) > 1:
            # Find the peak with the largest spectral value
            spectral_values = [np.abs(np.imag(sorted_peakBAs[k])) for k in close_peak_indices]
            max_value_idx = np.argmax(spectral_values)
            max_value_peak_idx = close_peak_indices[max_value_idx]
            
            # Mark all others for removal
            for k in close_peak_indices:
                if k != max_value_peak_idx:
                    keep_mask[k] = False
            
            i = j  # Skip to the next peak after the group
        else:
            i += 1  # Move to next peak
    
    # Apply mask to keep only selected peaks
    cleaned_peakws = sorted_peakws[keep_mask]
    cleaned_peakBAs = sorted_peakBAs[keep_mask]
    
    if len(cleaned_peakws) < len(peakws):
        print(f"Peak cleaning: removed {len(peakws) - len(cleaned_peakws)} peaks that were within {min_separation} MeV of stronger peaks")
    
    return cleaned_peakws, cleaned_peakBAs

def calculate_data(wi, wf, wcount, wresolution, ui, uf, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4,
                   expected_peaks=None, rel_prominence=0.02):
    """
    Spectral function on a grid of wcount points in [wi, wf], and its peaks.

    Peak finding (PROJECT_ASSESSMENT.md section 3.4):
    * peaks are those of |Im(B/A)|/omega^2 with prominence >= rel_prominence times the
      height: one relative criterion for both channels and every temperature;
    * each peak is located by a bounded maximization between its grid neighbours, to
      wresolution, and the points evaluated there are added to the returned arrays;
      the grid is never refined globally;
    * peaks closer than 10 MeV are no longer merged (near-degenerate peaks are physics).
    ``expected_peaks`` is accepted for the old interface and ignored.
    Returns (ws, BAs, peakws, peakBAs), sorted by frequency. The FWHM of each peak
    (NaN where the half maximum is not reached) is left in the module global last_peak_fwhm.
    """
    from meson_spectra import refine_peaks
    global chi_interp, last_peak_fwhm
    if chi_interp is None:
        raise RuntimeError("chi_interp not initialized: call initialize_chiral_field first")
    chi = chi_interp
    args = (ui, uf, g5, zh, mq, mug, zeta, sigma, Q, lambda1, lambda3, lambda4)

    ws = np.linspace(wi, wf, wcount)
    print(f'Frequency grid: {wcount} points, spacing {(wf - wi)/max(wcount - 1, 1):.4g} MeV')
    if isinstance(chi, ChiGrid):
        BAs = BA_array(ws, *args, chi)
    else:
        BAs = np.array([BA(ui, uf, w, *args[2:], chi_func=chi) for w in ws])

    extra_w, extra_BA = [], []

    def normalized(w):
        ba = BA(ui, uf, w, *args[2:], chi_func=chi)
        extra_w.append(w)
        extra_BA.append(ba)
        return abs(ba.imag)/w**2

    peaks = refine_peaks(ws, np.abs(np.imag(BAs))/ws**2, normalized, rel_prominence, tol=wresolution)
    peakws = np.array([p['omega'] for p in peaks])
    last_peak_fwhm = np.array([p['fwhm'] for p in peaks], dtype=float)
    peakBAs = np.array([BA(ui, uf, w, *args[2:], chi_func=chi) for w in peakws], dtype=complex)
    print(f"Peaks found: {len(peakws)} at {[round(w, 2) for w in peakws]} MeV")
    for p in peaks:
        print(f"  omega = {p['omega']:.3f} MeV, (omega/mu_g)^2 = {(p['omega']/mug)**2:.3f}, FWHM = {p['fwhm']:.3f} MeV")

    ws = np.concatenate([ws, extra_w, peakws])
    BAs = np.concatenate([BAs, extra_BA, peakBAs])
    ws, unique = np.unique(ws, return_index=True)
    return (ws, BAs[unique], peakws, peakBAs)

def plot_results(ws, BAs, peakws, peakBAs, mug, T, mu, mq, show_plot=True, lambda1=None):
    """
    Plot and save the spectral function results in a lambda1 subfolder (truncated to 1 decimal place)
    
    Args:
        ws: Frequency values
        BAs: Spectral function values
        peakws: Peak frequencies
        peakBAs: Spectral function values at peaks
        mug: Confinement scale
        T: Temperature in MeV
        mu: Chemical potential in MeV
        mq: Quark mass
        show_plot: Whether to display the plot (default: True)
        lambda1: Lambda1 value for subfolder (default: None)
    """
    plt.figure(figsize=(12, 8))
    # Determine normalization
    normalize = globals().get('normalize_spectrum', False)

    # Compute spectral values
    spec_vals = np.abs(np.imag(BAs))
    x_vals = (ws/mug)**2
    if normalize:
        y_vals = spec_vals/(x_vals)
        ylabel = r"|Im$(B/A)$|/$(\omega/\mu_g)^2$"
    else:
        y_vals = spec_vals
        ylabel = r"|Im$(B/A)$|"
    # Plot spectral function
    plt.plot(x_vals, y_vals)
    plt.xlabel(r"$(\omega/\mu_g)^2$", fontsize=14)
    plt.ylabel(ylabel, fontsize=14)
    plt.title(f"Axial Spectral Function (T={T} MeV, μ={mu} MeV, m_q={mq})", fontsize=16)
    
    # Mark the peaks
    # Scatter peaks with same normalization
    peak_x = (peakws/mug)**2
    if normalize:
        peak_y = np.abs(np.imag(peakBAs))/(peak_x)
    else:
        peak_y = np.abs(np.imag(peakBAs))
    plt.scatter(peak_x, peak_y, color='red', s=50)
    
    # Set y-axis limits to either 0-2000 or max value (whichever is smaller)
    max_val = np.max(y_vals)
    y_limit = min(3000, max_val * 1.1)  # Add 10% padding
    plt.ylim(0, y_limit)
    
    # Print peak information
    print("Axial Peaks (ω):")
    print([round(w, 1) for w in peakws])
    print("Axial Peaks (ω/μg)²:")
    print([round((w/mug)**2, 2) for w in peakws])
    
    # Add grid and improve appearance
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    
    # Always save the plot, regardless of show_plot value
    # Create subdirectory named by lambda1, mq, and mu
    subdir = f"l1_{lambda1:.1f}_mq_{mq:.1f}_mu_{mu:.1f}" if lambda1 is not None else "default"
    plot_dir = os.path.join(f'mu_g_{mu_g():g}', 'axial_plots', subdir)
    os.makedirs(plot_dir, exist_ok=True)
    
    # Save the plot to a standardized filename without timestamp
    plot_filename = os.path.join(plot_dir, f'axial_spectrum_T{T:.1f}_mu{mu:.1f}_mq{mq:.1f}.png')
    plt.savefig(plot_filename, dpi=300, bbox_inches='tight')
    print(f"Plot saved to {plot_filename}")
    
    # Also save as PDF for publication quality
    pdf_filename = os.path.join(plot_dir, f'axial_spectrum_T{T:.1f}_mu{mu:.1f}_mq{mq:.1f}.pdf')
    plt.savefig(pdf_filename, format='pdf', bbox_inches='tight')
    
    # Show plot only if requested
    if show_plot:
        plt.show()
    else:
        plt.close()  # Close the figure to free memory

def _format_param(value):
    """Parameter in a file name: up to 6 significant digits, so 7.438 and 7.4 do not collide."""
    text = f"{float(value):.6g}"
    return text if ('.' in text or 'e' in text) else text + ".0"

def _spectral_data_paths(T, mu, mq, lambda1, gamma=GAMMA_DEFAULT, lambda4=LAMBDA4_DEFAULT):
    """Return standardized filenames for spectral, peaks, and params data."""
    data_dir = os.path.join(f'mu_g_{mu_g():g}', 'axial_data')
    tag = (f"T_{_format_param(T)}_mu_{_format_param(mu)}_mq_{_format_param(mq)}_lambda1_{_format_param(lambda1)}"
           f"_gamma_{_format_param(gamma)}_lambda4_{_format_param(lambda4)}")
    spectral_filename = os.path.join(data_dir, f"axial_spectral_data_{tag}.csv")
    peaks_filename = os.path.join(data_dir, f"axial_peaks_data_{tag}.csv")
    params_filename = os.path.join(data_dir, f"axial_params_{tag}.csv")
    return data_dir, spectral_filename, peaks_filename, params_filename

def load_cached_data(T, mu, mq, lambda1, gamma=GAMMA_DEFAULT, lambda4=LAMBDA4_DEFAULT, settings=None):
    """
    Load cached spectral data if all required files exist, were written by the current
    spectral solver (SPECTRAL_SOLVER_VERSION and chiral SOLVER_SCHEME in the params file)
    and, if ``settings`` is given (dict with any of ui, uf, wi, wf, wcount, branch), were
    computed with the same settings.  Returns (ws, BAs, peakws, peakBAs, mug, sigma) or None.
    The cached peak widths are left in last_peak_fwhm; a cache written without them is
    treated as missing, so the widths are recomputed rather than returned as NaN.
    """
    data_dir, spectral_filename, peaks_filename, params_filename = _spectral_data_paths(T, mu, mq, lambda1, gamma, lambda4)
    if not all(os.path.exists(fn) for fn in (spectral_filename, peaks_filename, params_filename)):
        return None
    params_data = pd.read_csv(params_filename)
    if (params_data.get('spectral_solver', pd.Series([None])).iloc[0] != SPECTRAL_SOLVER_VERSION or
            params_data.get('chiral_scheme', pd.Series([None])).iloc[0] != SOLVER_SCHEME):
        print(f"Ignoring cache {spectral_filename}: written by an older solver (recomputing)")
        return None
    for key, value in (settings or {}).items():
        if key not in params_data:
            print(f"Ignoring cache {spectral_filename}: it does not record {key} (recomputing)")
            return None
        stored = params_data[key].iloc[0]
        same = (stored == value) if isinstance(value, str) else np.isclose(float(stored), float(value), rtol=1e-12, atol=0.0)
        if not same:
            print(f"Ignoring cache {spectral_filename}: {key} = {stored}, requested {value} (recomputing)")
            return None

    spectral_data = pd.read_csv(spectral_filename)
    peaks_data = pd.read_csv(peaks_filename)
    if 'peak_fwhm' not in peaks_data:
        print(f"Ignoring cache {peaks_filename}: it has no peak widths (recomputing)")
        return None

    ws = spectral_data['omega'].to_numpy()
    BAs = spectral_data['spectral_function_real'].to_numpy() + 1j * spectral_data['spectral_function_imag'].to_numpy()
    peakws = peaks_data['peak_omega'].to_numpy()
    peakBAs = peaks_data['peak_spectral_function_real'].to_numpy() + 1j * peaks_data['peak_spectral_function_imag'].to_numpy()
    global last_peak_fwhm
    last_peak_fwhm = peaks_data['peak_fwhm'].to_numpy(dtype=float)

    mug = float(params_data['mu_g'].iloc[0])
    sigma = float(params_data['sigma'].iloc[0]) if 'sigma' in params_data else np.nan
    return ws, BAs, peakws, peakBAs, mug, sigma

def save_data(ws, BAs, peakws, peakBAs, mug, T, mu, mq, lambda1, sigma=np.nan,
              gamma=GAMMA_DEFAULT, lambda4=LAMBDA4_DEFAULT, settings=None, peak_fwhm=None):
    """Save the spectrum, its peaks and every parameter of the run (params file) as CSV.

    ``peak_fwhm`` (MeV, aligned with ``peakws``) is written as the peak_fwhm column; NaN if omitted.
    """
    peak_fwhm = np.full(len(peakws), np.nan) if peak_fwhm is None else np.asarray(peak_fwhm, dtype=float)
    if len(peak_fwhm) != len(peakws):
        raise ValueError(f"peak_fwhm has {len(peak_fwhm)} entries for {len(peakws)} peaks")
    data_dir, spectral_filename, peaks_filename, params_filename = _spectral_data_paths(T, mu, mq, lambda1, gamma, lambda4)
    os.makedirs(data_dir, exist_ok=True)

    spectral_data = pd.DataFrame({
        'omega': ws,
        'spectral_function_real': np.real(BAs),
        'spectral_function_imag': np.imag(BAs),
        'spectral_function_abs': np.abs(np.imag(BAs))
    })
    spectral_data.to_csv(spectral_filename, index=False)
    print(f"Spectral data saved to {spectral_filename}")

    peaks_data = pd.DataFrame({
        'peak_omega': peakws,
        'peak_omega_squared_dimensionless': (peakws/mug)**2,
        'peak_spectral_function_real': np.real(peakBAs),
        'peak_spectral_function_imag': np.imag(peakBAs),
        'peak_spectral_function_abs': np.abs(np.imag(peakBAs)),
        'peak_fwhm': peak_fwhm
    })
    peaks_data.to_csv(peaks_filename, index=False)
    print(f"Peaks data saved to {peaks_filename}")

    zh = z_h(T, mu)
    Q = Q_func(zh, mu)
    params = {
        'temperature': [T],
        'chemical_potential': [mu],
        'quark_mass': [mq],
        'lambda1': [lambda1],
        'gamma': [gamma],
        'lambda4': [lambda4],
        'mu_g': [mug],
        'z_h': [zh],
        'Q': [Q],
        'sigma': [sigma],
        'spectral_solver': [SPECTRAL_SOLVER_VERSION],
        'chiral_scheme': [SOLVER_SCHEME],
    }
    for key, value in (settings or {}).items():
        params[key] = [value]
    pd.DataFrame(params).to_csv(params_filename, index=False)
    print(f"Parameters saved to {params_filename}")

    return spectral_filename, peaks_filename, params_filename

def main(T_value=17, mu_value=0, mq_value=9, lambda1_value=7.438,
         mq_tolerance_value=0.01, wi_value=700, wf_value=2400,
         wcount_value=1700, wresolution_value=0.01, ui_value=1e-2, uf_value=1-1e-4,
         expected_peaks=None, show_plot=True, load_if_exists=False,
         gamma_value=GAMMA_DEFAULT, lambda4_value=LAMBDA4_DEFAULT, branch='stable',
         return_fwhm=False):
    """
    Compute the axial-vector spectral function.

    Args:
        T_value, mu_value: temperature and chemical potential in MeV
        mq_value, lambda1_value, gamma_value, lambda4_value: model parameters
        wi_value, wf_value, wcount_value: frequency grid (MeV)
        wresolution_value: accuracy of the peak positions (MeV)
        ui_value, uf_value: integration range in u
        branch: chiral solution to use where there are several ('stable', 'broken', 'restored')
        expected_peaks: ignored (kept for the old interface)
        load_if_exists: load a cached spectrum computed with the same parameters and settings
        return_fwhm: also return the FWHM of each peak (MeV, aligned with peakws; NaN where
            the half maximum is not reached) as a seventh element

    Returns:
        Tuple of (ws, BAs, peakws, peakBAs, mug, sigma), plus peak_fwhm if return_fwhm.
    """
    global T, mu, mq, mq_tolerance, wi, wf, wcount, wresolution, chi_interp, last_used_cache, last_peak_fwhm

    T = T_value
    mu = mu_value
    mq = mq_value
    mq_tolerance = mq_tolerance_value
    wi = wi_value
    wf = wf_value
    wcount = wcount_value
    wresolution = wresolution_value
    settings = {'ui': ui_value, 'uf': uf_value, 'wi': wi, 'wf': wf, 'wcount': wcount, 'branch': branch,
                'wresolution': wresolution_value, 'mq_tolerance': mq_tolerance_value}

    last_used_cache = False
    last_peak_fwhm = np.array([])
    if load_if_exists:
        cached = load_cached_data(T, mu, mq, lambda1_value, gamma_value, lambda4_value, settings)
        if cached is not None:
            ws, BAs, peakws, peakBAs, mug, cached_sigma = cached
            print("Loaded cached axial spectral data.")
            last_used_cache = True
            if show_plot:
                plot_results(ws, BAs, peakws, peakBAs, mug, T, mu, mq, show_plot, lambda1=lambda1_value)
            result = (ws, BAs, peakws, peakBAs, mug, cached_sigma)
            return result + (last_peak_fwhm.copy(),) if return_fwhm else result

    print(f"Computing axial vector spectral function with parameters:")
    print(f"T = {T} MeV, μ = {mu} MeV, m_q = {mq}, λ₁ = {lambda1_value}, γ = {gamma_value}, λ₄ = {lambda4_value}")

    mug, zh, Q, lambda1, lambda3, lambda4, g5, zeta = calculate_variables(lambda1_value, T_value, mu_value,
                                                                           gamma_value, lambda4_value)

    sigma = initialize_chiral_field(mq, mq_tolerance, T, mu_value, lambda1, ui_value, uf_value,
                                    gamma_value, lambda4_value, branch)
    if chi_interp is None:
        raise RuntimeError("chi_interp is still None after initialization")

    ws, BAs, peakws, peakBAs = calculate_data(wi, wf, wcount, wresolution, ui_value, uf_value, g5, zh, mq, mug, zeta,
                                              sigma, Q, lambda1, lambda3, lambda4, expected_peaks)

    save_data(ws, BAs, peakws, peakBAs, mug, T, mu, mq, lambda1, sigma, gamma_value, lambda4_value, settings,
              peak_fwhm=last_peak_fwhm)
    plot_results(ws, BAs, peakws, peakBAs, mug, T, mu, mq, show_plot, lambda1=lambda1_value)
    result = (ws, BAs, peakws, peakBAs, mug, sigma)
    return result + (last_peak_fwhm.copy(),) if return_fwhm else result

if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description='Calculate axial vector meson spectral functions')
    parser.add_argument('-T', type=float, default=17.0, help='Temperature in MeV (default: 17.0)')
    parser.add_argument('-mu', type=float, default=0.0, help='Chemical potential in MeV (default: 0.0)')
    parser.add_argument('-mq', type=float, default=9.0, help='Quark mass (default: 9.0)')
    parser.add_argument('-lambda1', type=float, default=7.438, help='Lambda1 parameter (default: 7.438)')
    parser.add_argument('-gamma', type=float, default=GAMMA_DEFAULT, help=f'gamma (default: {GAMMA_DEFAULT})')
    parser.add_argument('-lambda4', type=float, default=LAMBDA4_DEFAULT, help=f'lambda4 (default: {LAMBDA4_DEFAULT})')
    parser.add_argument('-wi', type=float, default=700.0, help='Initial frequency in MeV (default: 700.0)')
    parser.add_argument('-wf', type=float, default=2400.0, help='Final frequency in MeV (default: 2400.0)')
    parser.add_argument('-wc', type=int, default=1700, help='Number of frequency points (default: 1700)')
    parser.add_argument('-wr', type=float, default=0.01, help='Accuracy of the peak positions in MeV (default: 0.01)')
    parser.add_argument('-ui', type=float, default=1e-2, help='Initial u coordinate (default: 1e-2)')
    parser.add_argument('-uf', type=float, default=1-1e-4, help='Final u coordinate (default: 1-1e-4)')
    parser.add_argument('-ep', type=int, help='Ignored (kept for old command lines)')
    parser.add_argument('--branch', choices=['stable', 'broken', 'restored'], default='stable',
                        help='Chiral solution to use in the first-order region (default: stable)')
    parser.add_argument('--no-plot', action='store_true', help='Do not display the plot')
    parser.add_argument('--sigma-out', type=str, help='Path to write sigma value as CSV')
    parser.add_argument('--normalize', action='store_true', help='Normalize spectrum by dividing by (ω/μ_g)^2')
    parser.add_argument('--load-if-exists', action='store_true', help='Load cached spectral data if available')

    args = parser.parse_args()
    normalize_spectrum = args.normalize

    result = main(
        T_value=args.T,
        mu_value=args.mu,
        mq_value=args.mq,
        lambda1_value=args.lambda1,
        wi_value=args.wi,
        wf_value=args.wf,
        wcount_value=args.wc,
        wresolution_value=args.wr,
        ui_value=args.ui,
        uf_value=args.uf,
        expected_peaks=args.ep,
        show_plot=not args.no_plot,
        load_if_exists=args.load_if_exists,
        gamma_value=args.gamma,
        lambda4_value=args.lambda4,
        branch=args.branch,
    )
    *_, sigma = result
    if args.sigma_out:
        df_sigma = pd.DataFrame({'sigma': [sigma]})
        df_sigma.to_csv(args.sigma_out, index=False)
        print(f"Sigma value saved to {args.sigma_out}")
