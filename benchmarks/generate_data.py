#!/usr/bin/env python3
"""Deterministic seeded data generators for sfpanel-rs parity and scale benchmarks."""

from __future__ import annotations

import numpy as np


def generate_wang2002_fixture(n: int = 800, seed: int = 20261231) -> dict:
    """Truncated-normal Wang (2002) cross-sectional fixture with non-monotonic determinants."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    z1 = rng.uniform(-2.0, 2.0, n)
    X = np.column_stack([np.ones(n), x1, x2])
    Z = np.column_stack([np.ones(n), z1])

    beta_true = np.array([1.5, 0.65, 0.35])
    delta_true = np.array([-0.3, -1.1])
    gamma_true = np.array([-1.6, 1.4])
    sigma_v_true = 0.18

    mu_i = Z @ delta_true
    su_i = np.exp(0.5 * (Z @ gamma_true))
    u = np.empty(n, dtype=np.float64)
    for i in range(n):
        while True:
            cand = mu_i[i] + su_i[i] * rng.normal()
            if cand >= 0.0:
                u[i] = cand
                break
    v = sigma_v_true * rng.normal(0.0, 1.0, n)
    y = X @ beta_true + v - u

    return {
        "frontier": "production",
        "dist": "truncated_normal",
        "y": y.tolist(),
        "x": X.tolist(),
        "z_mu": Z.tolist(),
        "z_u": Z.tolist(),
        "z_mu_names": ["_cons", "z1"],
        "z_u_names": ["_cons", "z1"],
        "true_params": {
            "beta": beta_true.tolist(),
            "delta": delta_true.tolist(),
            "gamma": gamma_true.tolist(),
            "sigma_v": sigma_v_true,
        },
    }


def generate_half_normal_fixture(n: int = 600, seed: int = 202601) -> dict:
    """Half-normal cross-sectional frontier fixture."""
    rng = np.random.default_rng(seed)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([np.ones(n), x1, x2])
    v = 0.22 * rng.normal(0.0, 1.0, n)
    u = 0.48 * np.abs(rng.normal(0.0, 1.0, n))
    y = 2.0 + 0.7 * x1 + 0.3 * x2 + v - u
    return {
        "frontier": "production",
        "dist": "half_normal",
        "y": y.tolist(),
        "x": X.tolist(),
    }


def generate_bc92_fixture(n_firms: int = 120, t_per: int = 5, seed: int = 202602) -> dict:
    """Battese-Coelli (1992) time-varying decay panel fixture."""
    rng = np.random.default_rng(seed)
    n = n_firms * t_per
    ids = np.repeat(np.arange(n_firms), t_per)
    time_arr = np.tile(np.arange(t_per, dtype=np.float64), n_firms)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([np.ones(n), x1, x2])

    u_i = np.empty(n_firms, dtype=np.float64)
    for i in range(n_firms):
        while True:
            cand = 0.2 + 0.45 * rng.normal()
            if cand >= 0.0:
                u_i[i] = cand
                break
    eta_true = 0.08
    u_it = np.exp(-eta_true * (time_arr - (t_per - 1))) * u_i[ids]
    v = 0.20 * rng.normal(0.0, 1.0, n)
    y = 1.8 + 0.75 * x1 - 0.35 * x2 + v - u_it
    return {
        "frontier": "production",
        "model": "battese_coelli_92",
        "y": y.tolist(),
        "x": X.tolist(),
        "ids": ids.tolist(),
        "time": time_arr.tolist(),
    }


def generate_tre_scale_fixture(
    n_firms: int = 250, t_per: int = 6, n_draws: int = 100, seed: int = 202603
) -> dict:
    """Greene (2005) True Random Effects Halton SMLE panel fixture."""
    rng = np.random.default_rng(seed)
    n = n_firms * t_per
    ids = np.repeat(np.arange(n_firms), t_per)
    time_arr = np.tile(np.arange(t_per, dtype=np.float64), n_firms)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    x3 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([np.ones(n), x1, x2, x3])

    alpha_i = 0.40 * rng.normal(0.0, 1.0, n_firms)
    v = 0.22 * rng.normal(0.0, 1.0, n)
    u = 0.45 * np.abs(rng.normal(0.0, 1.0, n))
    y = 1.2 + 0.7 * x1 + 0.35 * x2 - 0.25 * x3 + alpha_i[ids] + v - u
    return {
        "frontier": "production",
        "model": "tre_halton",
        "n_draws": n_draws,
        "halton_skip": 20,
        "y": y.tolist(),
        "x": X.tolist(),
        "ids": ids.tolist(),
        "time": time_arr.tolist(),
    }


def generate_csw_tfe_fixture(n_firms: int = 150, t_per: int = 3, seed: int = 202604) -> dict:
    """Chen-Schmidt-Wang (2014) small-T fixed effects panel fixture."""
    rng = np.random.default_rng(seed)
    n = n_firms * t_per
    ids = np.repeat(np.arange(n_firms), t_per)
    time_arr = np.tile(np.arange(t_per, dtype=np.float64), n_firms)
    alpha_i = 1.4 * rng.normal(0.0, 1.0, n_firms)
    x1 = 0.5 * alpha_i[ids] + rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([x1, x2])
    v = 0.30 * rng.normal(0.0, 1.0, n)
    u = 0.50 * np.abs(rng.normal(0.0, 1.0, n))
    y = alpha_i[ids] + 1.2 * x1 - 0.7 * x2 + v - u
    return {
        "frontier": "production",
        "model": "tfe_csw2014",
        "y": y.tolist(),
        "x": X.tolist(),
        "ids": ids.tolist(),
        "time": time_arr.tolist(),
        "true_sigma_v": 0.30,
        "true_sigma_u": 0.50,
    }


def generate_kk17_fixture(n: int = 400, seed: int = 202605) -> dict:
    """Karakaplan & Kutlu (2017) endogenous SFA fixture."""
    rng = np.random.default_rng(seed)
    iv1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    eps = 0.7 * rng.normal(0.0, 1.0, n)
    x1 = 0.5 + 0.9 * iv1 + 0.4 * x2 + eps
    w = 0.25 * rng.normal(0.0, 1.0, n)
    v = 0.65 * eps + w
    u = 0.40 * np.abs(rng.normal(0.0, 1.0, n))

    X = np.column_stack([np.ones(n), x1, x2])
    X_end = x1[:, None]
    Z_iv = np.column_stack([np.ones(n), x2, iv1])
    ids = (np.arange(n) // 5).tolist()
    time_arr = (np.arange(n) % 5).astype(np.float64).tolist()
    y = 1.0 + 1.5 * x1 - 0.5 * x2 + v - u
    return {
        "frontier": "production",
        "model": "karakaplan_kutlu_2017",
        "y": y.tolist(),
        "x": X.tolist(),
        "x_endog": X_end.tolist(),
        "z_iv": Z_iv.tolist(),
        "ids": ids,
        "time": time_arr,
        "true_beta1": 1.5,
    }


def generate_klh_fixture(n_firms: int = 80, t_per: int = 5, seed: int = 202606) -> dict:
    """Kumbhakar-Lien-Hardaker (2014) 4-component panel fixture."""
    rng = np.random.default_rng(seed)
    n = n_firms * t_per
    ids = np.repeat(np.arange(n_firms), t_per)
    time_arr = np.tile(np.arange(t_per, dtype=np.float64), n_firms)
    x1 = rng.normal(0.0, 1.0, n)
    x2 = rng.normal(0.0, 1.0, n)
    X = np.column_stack([np.ones(n), x1, x2])
    mu_i = 0.25 * rng.normal(0.0, 1.0, n_firms)
    eta_i = 0.45 * np.abs(rng.normal(0.0, 1.0, n_firms))
    v = 0.20 * rng.normal(0.0, 1.0, n)
    u = 0.40 * np.abs(rng.normal(0.0, 1.0, n))
    y = 2.0 + 0.8 * x1 + 0.5 * x2 + mu_i[ids] - eta_i[ids] + v - u
    return {
        "frontier": "production",
        "model": "klh_2014",
        "n_draws": 100,
        "y": y.tolist(),
        "x": X.tolist(),
        "ids": ids.tolist(),
        "time": time_arr.tolist(),
    }
