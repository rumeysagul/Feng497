"""
fatigue_model.py - S-N curves and first-crack fatigue life for the UD composite plate-with-hole datasets.

S-N MODEL - normalized fatigue life model of Shokrieh & Lessard (one set of constants per failure mode covers
every stress ratio through a constant-life relation):
  M.M. Shokrieh, L.B. Lessard, "Progressive fatigue damage modeling of composite materials, Part II: Material
  characterization and model verification", J. Compos. Mater. 34 (2000) 1081-1116 - material AS4/3501-6.
  Constants (Table 2), static strengths (Table 4) and the corrected transverse form (Eq. 6) as given in
  "Predicting Fatigue Damage of Composites Using Strength Degradation and Cumulative Damage Model",
  J. Compos. Sci. 2 (2018) 9, doi:10.3390/jcs2010009. The code reproduces that paper's Table 1 exactly.

    fibre direction (tension and compression):
        u = ln(a/f) / ln[(1 - q)(c + q)],   a = sigma_a/XT, q = sigma_m/XT, c = XC/XT
    transverse (tension and compression, normalized by YC):
        u = ln(a/f) / ln[(q + 1)(c - q)],   a = sigma_a/YC, q = sigma_m/YC, c = YT/YC
    in-plane shear (sign of tau irrelevant):
        u = log10{ ln(a/f) / ln[(1 - q)(1 + q)] },  a = |tau|_a/S, q = |tau|_m/S
    life:  log10(N) = (u - A)/B,  f = 1.06;   fibre A = 1.3689, B = 0.1097;  transverse A = 0.999, B = 0.096;
                                               shear A = 0.0999, B = 0.186

TRANSFER TO T300/5208 (ASSUMPTION): the model and its constants belong to AS4/3501-6 and depend on that
material's strength ratios (XC/XT = 0.6, YT/YC = 0.26). They are used here in AS4/3501-6 terms: every stress is
first expressed as a fraction of the T300/5208 static strength of the same direction and sign, and that fraction
is applied to AS4/3501-6. In words: "fatigue strength / static strength versus N and R is taken from
AS4/3501-6". Both are first-generation 177 C-cure carbon/epoxies; it is not a T300/5208 measurement.

R-RATIO: fibre and transverse modes use the model's own constant-life relation (any tension, compression or
reversed cycle). The shear constants were fitted at R = 0.1 and the published shear form gives the wrong trend
for other R (and infinite life at zero mean), so a shear cycle with any other R is mapped onto the R = 0.1
curve with a Goodman equivalence:  tau_ar = tau_a / (1 - |tau_m|/S)  (ASSUMPTION, standard for metals and
commonly used for matrix-dominated composite fatigue; the sign of the shear stress is irrelevant).

FAILURE CRITERION (first crack): Z. Hashin, A. Rotem, "A fatigue failure criterion for fiber reinforced
materials", J. Compos. Mater. 7 (1973) 448-464 - fatigue strengths at N cycles replace static strengths:
    fibre mode :  |s11_peak| = X(N)          matrix mode:  (s22_peak/Y(N))^2 + (t12_peak/S(N))^2 = 1

LIMITS: first-crack (initiation) life of an undamaged lamina at the given point; no degradation after the
first crack; composite fatigue scatter is large (a factor of ~10 in life is normal). Use it as one consistent,
documented model (comparisons, ML targets), not as certified design allowables.
"""
import numpy as np

F = 1.06
CONST = {"fibre": (1.3689, 0.1097), "transverse": (0.999, 0.096), "shear": (0.0999, 0.186)}
T300_5208 = dict(XT=1500.0, XC=1500.0, YT=40.0, YC=246.0, S=68.0)     # MPa, Kaw Table 2.1 (UD plate dataset)
T300_914C = dict(XT=1500.0, XC=900.0, YT=27.0, YC=200.0, S=80.0)      # MPa, Soden, Hinton & Kaddour 1998 (WWFE), woven dataset
AS4_3501_6 = dict(XT=2000.0, XC=1200.0, YT=53.0, YC=204.0, S=137.0)    # MPa, model material
LOGN_MAX = 12.0                                                          # 1e12 cycles = "no crack"
REF = {"fibre": ("XT", "XC"), "transverse": ("YT", "YC"), "shear": ("S", "S")}


def _to_model(mode, s, st):
    """Express stress s (MPa, material st) as the AS4/3501-6 stress with the same strength fraction."""
    kt, kc = REF[mode]
    s = np.asarray(s, float)
    return np.where(s >= 0, s / st[kt] * AS4_3501_6[kt], s / st[kc] * AS4_3501_6[kc])


def log_life(mode, smax, smin, st=T300_5208):
    """log10(cycles to first failure) for one stress component cycling between smin and smax (MPa).
    -inf: the cycle exceeds the static strength; LOGN_MAX: no failure within 1e12 cycles; NaN: outside range."""
    smax, smin = np.broadcast_arrays(_to_model(mode, smax, st), _to_model(mode, smin, st))
    m = AS4_3501_6
    sa, sm = (smax - smin) / 2, (smax + smin) / 2
    A, B = CONST[mode]
    with np.errstate(all="ignore"):
        if mode == "fibre":
            a, q, c = sa / m["XT"], sm / m["XT"], m["XC"] / m["XT"]
            u = np.log(a / F) / np.log((1 - q) * (c + q))
            static_ok = (smax < m["XT"]) & (smin > -m["XC"])
            valid = np.ones_like(u, bool)
        elif mode == "transverse":
            a, q, c = sa / m["YC"], sm / m["YC"], m["YT"] / m["YC"]
            u = np.log(a / F) / np.log((q + 1) * (c - q))
            static_ok = (smax < m["YT"]) & (smin > -m["YC"])
            valid = np.ones_like(u, bool)
        else:
            # model calibrated at R = 0.1 only: any other shear cycle is mapped onto the R = 0.1 curve with a
            # Goodman equivalence (same equivalent fully-reversed amplitude); the sign of tau is irrelevant
            ta = (smax - smin) / 2
            tm = np.abs(smax + smin) / 2
            tmax = np.maximum(np.abs(smax), np.abs(smin))
            tar = ta / (1 - tm / m["S"])
            t01 = tar / (0.45 + 0.55 * tar / m["S"])                 # peak of the equivalent R = 0.1 cycle
            a, q = 0.45 * t01 / m["S"], 0.55 * t01 / m["S"]
            u = np.log10(np.log(a / F) / np.log((1 - q) * (1 + q)))
            static_ok = (tmax < m["S"]) & (t01 < m["S"])
            valid = np.ones_like(u, bool)
        logn = (u - A) / B
    logn = np.where(np.isfinite(logn), logn, LOGN_MAX)          # zero amplitude -> no failure
    logn = np.clip(logn, -np.inf, LOGN_MAX)
    logn = np.where(static_ok, logn, -np.inf)
    return np.where(valid | ~static_ok, logn, np.nan)


def fatigue_strength(mode, sign, r, logn, st=T300_5208):
    """Peak stress magnitude (MPa, material st) giving life 10**logn for the cycle  peak -> r*peak.
    sign = +1 tension peak, -1 compression peak (ignored for shear); r = stress ratio of the cycle, -1 <= r < 1."""
    kt, kc = REF[mode]
    smax_static = st[kt] if sign > 0 else st[kc]
    p = np.linspace(1e-4, 1, 4001) * smax_static
    peak = sign * p
    ln = log_life(mode, np.maximum(peak, r * peak), np.minimum(peak, r * peak), st)
    if np.isnan(ln).any():
        return np.full(np.shape(np.atleast_1d(logn)), np.nan)
    ln = np.minimum.accumulate(np.where(np.isfinite(ln), ln, -50.0))
    return np.interp(-np.atleast_1d(np.asarray(logn, float)), -ln, p)


def first_crack_load(s11, s22, t12, R=0.1, logn=6.0, st=T300_5208):
    """Load factor L at which the first crack appears after 10**logn cycles of proportional loading
    L*field -> R*L*field. s11, s22, t12: fibre-axis stresses per unit load (arrays, e.g. the hole edge).
    logn = None gives the STATIC first-ply failure load (Hashin with static strengths).
    Returns (L_min, index of the critical point, mode)."""
    s11, s22, t12 = (np.asarray(v, float) for v in (s11, s22, t12))
    if logn is None:
        X = np.where(s11 >= 0, st["XT"], st["XC"]); Y = np.where(s22 >= 0, st["YT"], st["YC"]); S = st["S"]
    else:
        X = np.where(s11 >= 0, fatigue_strength("fibre", 1, R, logn, st), fatigue_strength("fibre", -1, R, logn, st))
        Y = np.where(s22 >= 0, fatigue_strength("transverse", 1, R, logn, st), fatigue_strength("transverse", -1, R, logn, st))
        S = fatigue_strength("shear", 1, R, logn, st)
    with np.errstate(divide="ignore"):
        L_f = X / np.abs(s11)
        L_m = 1.0 / np.sqrt((s22 / Y) ** 2 + (t12 / S) ** 2)
    L = np.minimum(L_f, L_m)
    i = int(np.nanargmin(L))
    fib = L_f[i] <= L_m[i]
    mode = ("fibre_" if fib else "matrix_") + ("tension" if (s11[i] if fib else s22[i]) >= 0 else "compression")
    return float(L[i]), i, mode


def life_from_history(s11_t, s22_t, t12_t, st=T300_5208):
    """log10 life to first crack at ONE point for a repeated load cycle given as time series of the fibre-axis
    stresses (MPa). Each component's cycle is taken from its own max/min (the phase between components is
    ignored - an approximation for out-of-phase loading). Hashin-Rotem interaction for the matrix mode.
    Returns NaN if the shear cycle is outside the model's range (near-zero mean shear)."""
    s11_t, s22_t, t12_t = (np.asarray(v, float) for v in (s11_t, s22_t, t12_t))
    lf = float(log_life("fibre", s11_t.max(), s11_t.min(), st))

    def peak_ratio(x):
        p = x.max() if abs(x.max()) >= abs(x.min()) else x.min()
        other = x.min() if p == x.max() else x.max()
        return p, (other / p if p != 0 else 0.0)

    p22, r22 = peak_ratio(s22_t)
    p12, r12 = peak_ratio(t12_t)
    grid = np.linspace(-1, LOGN_MAX, 2601)
    Y = fatigue_strength("transverse", 1 if p22 >= 0 else -1, r22, grid, st)
    S = fatigue_strength("shear", 1, r12, grid, st) if p12 != 0 else np.full_like(grid, np.inf)
    if np.isnan(S).any():
        return np.nan
    idx = (p22 / Y) ** 2 + (p12 / S) ** 2                                # increases with N
    lm = -np.inf if idx[0] >= 1 else (grid[np.argmax(idx >= 1)] if (idx >= 1).any() else LOGN_MAX)
    return min(lf, float(lm))


if __name__ == "__main__":
    # self-check: J. Compos. Sci. 2018, 2, 9, Table 1 ("modified" model), AS4/3501-6, transverse tension, R = 0.1
    for frac, n_ref in [(0.9, 155.394), (0.7, 86931.2), (0.5, 2.8482e8)]:
        smax = frac * AS4_3501_6["YT"]
        ln = log_life("transverse", smax, 0.1 * smax, AS4_3501_6)
        print(f"transverse tension {frac:.0%} YT, R=0.1: N = {10**ln:.5g}   (paper: {n_ref:.5g})")
