"""REML fit of a multiple-membership (dyadic) linear mixed model.

    y_ij = x_ij' beta + u_i + u_j + e_ij,   u ~ N(0, s2u),  e ~ N(0, s2e)

for observations on unordered pairs (i, j) of installations. Each pair loads
on the random effects of both of its members, which is how the dependence
between pairs that share an installation is represented. Because every
unordered pair is observed once, a separate pair-level random effect is not
identifiable from the residual and is absorbed into e_ij.

Uses the Woodbury identity with H = I + lam Z Z' (lam = s2u/s2e), so only q x q
matrices (q = number of installations) are factorised.
"""
from __future__ import annotations

import numpy as np
from scipy import optimize, sparse
from scipy.linalg import cho_factor, cho_solve


def membership(ia, ib, q):
    n = len(ia)
    rows = np.r_[np.arange(n), np.arange(n)]
    cols = np.r_[ia, ib]
    return sparse.csr_matrix((np.ones(2 * n), (rows, cols)), shape=(n, q))


def _parts(lam, ZtZ, ZtX, ZtY, XtX, XtY, YtY):
    q = ZtZ.shape[0]
    M = ZtZ + np.eye(q) / lam
    cf = cho_factor(M)
    logdetM = 2.0 * np.sum(np.log(np.diag(cf[0])))
    logdetH = q * np.log(lam) + logdetM
    MiZX = cho_solve(cf, ZtX)
    MiZY = cho_solve(cf, ZtY)
    XHX = XtX - ZtX.T @ MiZX
    XHY = XtY - ZtX.T @ MiZY
    YHY = YtY - ZtY @ MiZY
    return cf, logdetH, XHX, XHY, YHY


def fit(y, X, ia, ib, q, names=None):
    y = np.asarray(y, float); X = np.asarray(X, float)
    n, p = X.shape
    Z = membership(ia, ib, q)
    ZtZ = (Z.T @ Z).toarray()
    ZtX = np.asarray(Z.T @ X); ZtY = np.asarray(Z.T @ y).ravel()
    XtX = X.T @ X; XtY = X.T @ y; YtY = y @ y

    def negll(loglam):
        lam = np.exp(loglam)
        _, logdetH, XHX, XHY, YHY = _parts(lam, ZtZ, ZtX, ZtY, XtX, XtY, YtY)
        beta = np.linalg.solve(XHX, XHY)
        rss = YHY - XHY @ beta
        s2 = rss / (n - p)
        sign, logdetXHX = np.linalg.slogdet(XHX)
        return 0.5 * ((n - p) * np.log(s2) + logdetH + logdetXHX)

    res = optimize.minimize_scalar(negll, bounds=(-12, 4), method="bounded",
                                   options={"xatol": 1e-6})
    lam = float(np.exp(res.x))
    cf, logdetH, XHX, XHY, YHY = _parts(lam, ZtZ, ZtX, ZtY, XtX, XtY, YtY)
    beta = np.linalg.solve(XHX, XHY)
    s2e = float((YHY - XHY @ beta) / (n - p))
    cov = s2e * np.linalg.inv(XHX)
    r = y - X @ beta
    Ztr = np.asarray(Z.T @ r).ravel()
    u = lam * (Ztr - ZtZ @ cho_solve(cf, Ztr))
    resid = r - np.asarray(Z @ u).ravel()
    names = names or [f"x{k}" for k in range(p)]
    return {"beta": dict(zip(names, beta.tolist())),
            "se": dict(zip(names, np.sqrt(np.diag(cov)).tolist())),
            "beta_vec": beta, "cov": cov, "s2e": s2e, "s2u": lam * s2e,
            "lam": lam, "n": n, "q": q, "u": u, "resid": resid,
            "fitted": y - resid, "reml_negll": float(res.fun)}
