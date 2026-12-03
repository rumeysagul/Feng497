"""Yarn first-crack fatigue for the woven (TexGen) dataset - same method as the UD plate dataset
(Shokrieh & Lessard normalized fatigue life + Hashin-Rotem first-crack criterion, fatigue_model.py), applied to
every yarn element.

Material: T300/BSL914C unidirectional lamina strengths (Soden et al. 1998, WWFE): XT 1500, XC 900, YT 27, YC 200,
S 80 MPa. ASSUMPTION: the yarn (tow) is treated as a UD lamina with these strengths, although its fibre fraction
(0.65-0.85) differs from the WWFE lamina (0.60).

3-D -> Hashin-Rotem reduction (OUR CHOICE, Hashin-Rotem is a plane-stress criterion): in the yarn frame
(1 = fibre), sigma_T = principal stress of the transverse (2-3) plane with the larger magnitude (sign kept),
tau_L = sqrt(t12^2 + t13^2) (resultant longitudinal shear). Fibre mode uses s11.
Matrix-pocket (neat resin) cracking is NOT evaluated: no neat-epoxy S-N data in the method.

Loading: proportional constant-amplitude cycling of a macro in-plane STRESS state, R = 0.1, along four paths:
x tension (sx), y tension (sy), equibiaxial (sx = sy), in-plane shear (txy). Result per path and per N:
the macro peak stress (MPa) at which the first yarn element cracks after N cycles (N = static, 1e3, 1e6)."""
import numpy as np
from fatigue_model import fatigue_strength, T300_914C as ST

PATHS = {"x": (1.0, 0.0, 0.0), "y": (0.0, 1.0, 0.0), "biax": (1.0, 1.0, 0.0), "shear": (0.0, 0.0, 1.0)}
NLEV = {"static": None, "1e3": 3.0, "1e6": 6.0}
R = 0.1

def yarn_frame(sig, fam, tilt_deg):
    """sig (n,6) global [sx,sy,sz,sxy,syz,sxz] -> (s11, sT, tL) in the yarn frame.
    fam 2: yarn along x tilted about y; fam 3: along y. tilt = fibre angle above the x-y plane (deg)."""
    sx, sy, sz, txy, tyz, txz = sig.T
    n = len(sx); S = np.zeros((n, 3, 3))
    S[:, 0, 0], S[:, 1, 1], S[:, 2, 2] = sx, sy, sz
    S[:, 0, 1] = S[:, 1, 0] = txy; S[:, 1, 2] = S[:, 2, 1] = tyz; S[:, 0, 2] = S[:, 2, 0] = txz
    a = np.radians(tilt_deg); c, s = np.cos(a), np.sin(a)
    Rm = np.zeros((n, 3, 3))
    x = fam == 2
    Rm[x] = np.stack([np.stack([c[x], 0*c[x], s[x]], 1), np.stack([0*c[x], 1+0*c[x], 0*c[x]], 1), np.stack([-s[x], 0*c[x], c[x]], 1)], 1)
    y = ~x
    Rm[y] = np.stack([np.stack([0*c[y], c[y], s[y]], 1), np.stack([-1+0*c[y], 0*c[y], 0*c[y]], 1), np.stack([0*c[y], -s[y], c[y]], 1)], 1)
    L = np.einsum('nij,njk,nlk->nil', Rm, S, Rm)
    s11 = L[:, 0, 0]; tL = np.sqrt(L[:, 0, 1]**2 + L[:, 0, 2]**2)
    s22, s33, t23 = L[:, 1, 1], L[:, 2, 2], L[:, 1, 2]
    m = (s22 + s33)/2; r = np.sqrt(((s22 - s33)/2)**2 + t23**2)
    p1, p2 = m + r, m - r
    sT = np.where(np.abs(p1) >= np.abs(p2), p1, p2)
    return s11, sT, tL

def strengths(logn):
    if logn is None:
        return ST["XT"], ST["XC"], ST["YT"], ST["YC"], ST["S"]
    f = lambda mode, sg: float(fatigue_strength(mode, sg, R, logn, ST)[0])
    return f("fibre", 1), f("fibre", -1), f("transverse", 1), f("transverse", -1), f("shear", 1)

STR = {k: strengths(v) for k, v in NLEV.items()}

def element_load_factor(s11, sT, tL, nlev):
    """Macro load multiplier at which each element reaches first crack (Hashin-Rotem with fatigue strengths)."""
    XT, XC, YT, YC, S = STR[nlev]
    X = np.where(s11 >= 0, XT, XC); Y = np.where(sT >= 0, YT, YC)
    with np.errstate(divide="ignore"):
        Lf = X/np.abs(s11); Lm = 1.0/np.sqrt((sT/Y)**2 + (tL/S)**2)
    return np.minimum(Lf, Lm), Lf <= Lm

def cell_fatigue(stress_unit, C_GPa, mat, fam, tilt, vol=None, quantiles=(1e-3, 1e-2)):
    """stress_unit: (3, n, 6) element stresses for unit macro strains exx, eyy, gxy = 1e-3.
    C_GPa: homogenized in-plane stiffness (rows sx, sy, txy; cols exx, eyy, gxy).
    Returns dict {path: {nlev: (macro peak stress MPa, element index, mode)}}."""
    Sm = np.linalg.inv(C_GPa*1e3)                     # MPa^-1
    yarn = mat == 2; out = {}
    for pn, d in PATHS.items():
        eps = Sm @ np.array(d)                         # macro strain per 1 MPa of path stress
        sig = np.tensordot(eps/1e-3, stress_unit, axes=(0, 0))[yarn]   # element stress per 1 MPa
        s11, sT, tL = yarn_frame(sig, fam[yarn], tilt[yarn])
        out[pn] = {}
        for nl in NLEV:
            L, fib = element_load_factor(s11, sT, tL, nl)
            i = int(np.argmin(L)); ie = np.nonzero(yarn)[0][i]
            mode = ("fibre_" if fib[i] else "matrix_") + ("tension" if (s11[i] if fib[i] else sT[i]) >= 0 else "compression")
            qv = []
            if vol is not None:                          # macro load at which a yarn VOLUME fraction q has cracked
                vy = vol[yarn]; o = np.argsort(L); cum = np.cumsum(vy[o])/vy.sum()
                qv = [float(L[o][np.searchsorted(cum, q)]) for q in quantiles]
            out[pn][nl] = (float(L[i]), int(ie), mode, qv)
    return out
