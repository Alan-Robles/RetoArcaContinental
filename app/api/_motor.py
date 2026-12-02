"""
Entregable web - motor de cálculo (back end de las funciones de Vercel).

Reutiliza los modelos del repositorio con solo numpy + highspy (sin pandas ni scipy, para que la
función quepa en Vercel):
  * modelo exacto de elección múltiple con la ventana de WPI (etapa2/vsmo.py, clase MIP)
  * Dinkelbach para el Value Share (vsmo.MIP.dinkelbach)
  * modelo elástico (E) para diagnosticar infactibilidad
  * compromiso Revenue-Volume por Tchebycheff ponderado (vsmo.compromiso, versión entera)
  * máximo percentil 5 por barrido lagrangiano de punto fijo (etapa2/riesgo_p5_cvar/03c)
  * AG base (penalización binaria) y AG propuesto (penalización adaptativa + reparación)
    (etapa2/01_modelo_distribuciones_ag_revenue.py, sección 5)
  * Monte Carlo de la demanda λ_g ~ N(1, σ) (vsmo.montecarlo_demanda)

Los datos agregados por grupo-escenario están cifrados en _datos.enc; la clave llega por la
variable de entorno DATA_KEY (ver app/scripts/preparar_datos.py).
"""
from __future__ import annotations

import io
import os
import time
from pathlib import Path

import highspy
import numpy as np

AQUI = Path(__file__).resolve().parent
Z5 = 1.6448536269514722            # Φ⁻¹(0.95)
KC = 2.0627128075074257            # φ(z5)/0.05  (CVaR 5 % normal)


# ---------------------------------------------------------------------------
# Datos
# ---------------------------------------------------------------------------
class Datos:
    def __init__(self):
        clave = os.environ.get("DATA_KEY")
        if not clave:
            ruta = AQUI.parent / ".clave_datos"
            if ruta.exists():
                clave = ruta.read_text().strip()
        if not clave:
            raise RuntimeError("Falta la variable de entorno DATA_KEY")
        from cryptography.fernet import Fernet
        crudo = Fernet(clave.encode()).decrypt((AQUI / "_datos.enc").read_bytes())
        z = np.load(io.BytesIO(crudo))
        g = z["g"].astype(int)
        self.G = int(g.max()) + 1
        self.terr, self.cat = [str(t) for t in z["terr"]], [str(c) for c in z["cat"]]
        self.ns = np.bincount(g, minlength=self.G)
        self.off = np.r_[0, np.cumsum(self.ns)]
        self.n = int(self.off[-1])
        self.flat = {k: z[k].astype(float) for k in ["R", "V", "VS", "RM", "w", "a", "b", "CC"]}
        self.esc = z["esc"].astype(int)
        self.Rb, self.Vb, self.VSb = z["Rb"], z["Vb"], z["VSb"]
        self.RMb = self.Rb / self.VSb
        m = int(self.ns.max())
        self.M = {}
        for k, v in self.flat.items():
            A = np.full((self.G, m), np.nan)
            for j in range(self.G):
                A[j, :self.ns[j]] = v[self.off[j]:self.off[j + 1]]
            self.M[k] = A
        self.ESC = [self.esc[self.off[j]:self.off[j + 1]] for j in range(self.G)]
        self.base = dict(R=float(self.Rb.sum()), V=float(self.Vb.sum()),
                         VS=float(self.Rb.sum() / self.RMb.sum()))
        self.filas = np.arange(self.G)

    # índice interno (posición) <-> id original de escenario
    def a_ids(self, x):
        return [int(self.ESC[j][x[j]]) for j in range(self.G)]

    def de_ids(self, ids):
        x = []
        for j, e in enumerate(ids):
            pos = np.where(self.ESC[j] == int(e))[0]
            if len(pos) == 0:
                raise ValueError(f"El escenario {e} no existe en el grupo {j + 1}")
            x.append(int(pos[0]))
        return np.array(x)


_D = None


def datos() -> Datos:
    global _D
    if _D is None:
        _D = Datos()
    return _D


def evaluar(D, X):
    X = np.atleast_2d(X)
    out = {k: D.M[k][D.filas, X].sum(axis=1) for k in ["R", "V", "RM", "w", "CC", "b"]}
    out["VS"] = out["R"] / out["RM"]
    out["WPI"] = out.pop("w")
    out["var"] = (D.M["b"][D.filas, X] ** 2).sum(axis=1)   # σ² = s² Σ b²  (s = 1)
    return out


def distancia(w, wobj, delta):
    return np.maximum(0, wobj - w) + np.maximum(0, w - wobj - delta)


# ---------------------------------------------------------------------------
# Modelo exacto (HiGHS)
# ---------------------------------------------------------------------------
def resolver(D, c, wobj, delta, filas=(), maximizar=True, elastico=False, tcheb=None, tlim=40.0):
    """Programa entero binario de elección múltiple.
    c: costos (n,). filas: [(coef(n,), lo, hi)].
    elastico: minimiza u⁻ + u⁺ con  w y + u⁻ ≥ W,  w y − u⁺ ≤ W + δ.
    tcheb: [(coef(n,), ideal, escala)] -> min t  s.a.  t ≥ (ideal − coef·y)/escala  para cada término.
    Devuelve (x, valor, estado) con x en índices internos, o (None, None, estado)."""
    n = D.n
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("mip_rel_gap", 1e-9)
    h.setOptionValue("mip_abs_gap", 1e-9)
    h.setOptionValue("time_limit", float(tlim))
    inf = highspy.kHighsInf
    extra = 2 if elastico else (1 if tcheb else 0)
    nv = n + extra
    h.addVars(nv, np.zeros(nv), np.r_[np.ones(n), [inf] * extra])
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                            np.array([highspy.HighsVarType.kInteger] * n))
    if elastico:
        cost = np.r_[np.zeros(n), [1.0, 1.0]]
    elif tcheb:
        cost = np.r_[np.zeros(n), [1.0]]
    else:
        cost = (-1.0 if maximizar else 1.0) * np.asarray(c, float)
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), cost)
    for j in range(D.G):
        idx = np.arange(D.off[j], D.off[j + 1], dtype=np.int32)
        h.addRow(1, 1, len(idx), idx, np.ones(len(idx)))
    todos = np.arange(n, dtype=np.int32)
    w = D.flat["w"]
    if elastico:
        h.addRow(wobj, inf, n + 1, np.r_[todos, n].astype(np.int32), np.r_[w, 1.0])
        h.addRow(-inf, wobj + delta, n + 1, np.r_[todos, n + 1].astype(np.int32), np.r_[w, -1.0])
    else:
        h.addRow(wobj, wobj + delta, n, todos, w)
    for coef, lo, hi in filas:
        h.addRow(-inf if lo is None else lo, inf if hi is None else hi, n, todos, np.asarray(coef, float))
    if tcheb:   # t·escala + coef·y ≥ ideal
        for coef, ideal, escala in tcheb:
            h.addRow(ideal, inf, n + 1, np.r_[todos, n].astype(np.int32), np.r_[np.asarray(coef, float), escala])
    h.run()
    st = h.modelStatusToString(h.getModelStatus())
    if st not in ("Optimal", "Time limit reached") or h.getInfo().primal_solution_status == 0:
        return None, None, st
    sol = np.array(h.getSolution().col_value)
    x = np.array([int(np.argmax(sol[D.off[j]:D.off[j + 1]])) for j in range(D.G)])
    if elastico:
        return x, (float(sol[n]), float(sol[n + 1])), st
    val = h.getInfo().objective_function_value
    return x, (-val if maximizar and not tcheb else val), st


def filas_restricciones(D, perdida_vol=None, vs_min_base=False):
    filas = []
    if perdida_vol is not None:                      # V(y) ≥ (1 − p) Vbase
        filas.append((D.flat["V"], (1 - perdida_vol / 100) * D.base["V"], None))
    if vs_min_base:                                  # VS(y) ≥ VSbase  ⇔  Σ (R − VSb·RM) y ≥ 0
        filas.append((D.flat["R"] - D.base["VS"] * D.flat["RM"], 0.0, None))
    return filas


def dinkelbach(D, wobj, delta, filas, lamC=0.0, maxit=30):
    R, RM, CC = D.flat["R"], D.flat["RM"], D.flat["CC"]
    num = R - lamC * CC
    x, _, st = resolver(D, num, wobj, delta, filas)
    if x is None:
        return None, st, 0
    e = evaluar(D, x)
    q = float((e["R"] - lamC * e["CC"])[0] / e["RM"][0])
    it = 0
    for it in range(1, maxit + 1):
        x, F, st = resolver(D, num - q * RM, wobj, delta, filas)
        e = evaluar(D, x)
        qn = float((e["R"] - lamC * e["CC"])[0] / e["RM"][0])
        if F <= 1e-10 * max(1.0, abs(q) * e["RM"][0]) or abs(qn - q) < 1e-13:
            break
        q = qn
    return x, st, it


def max_p5(D, wobj, delta, filas, sigma=0.30, maxit=12):
    """max μ − z σ  por punto fijo:  θ = z / (2σ(y)),  y ← argmax μ(y) − θ σ²(y)."""
    R, b2 = D.flat["R"] / 1e6, (sigma * D.flat["b"] / 1e6) ** 2
    x, _, st = resolver(D, R, wobj, delta, filas)
    if x is None:
        return None, st, 0

    def p5(x):
        e = evaluar(D, x)
        return e["R"][0] / 1e6 - Z5 * sigma * np.sqrt(e["var"][0]) / 1e6

    mejor, f_mejor, it = x, p5(x), 0
    for it in range(1, maxit + 1):
        s = sigma * np.sqrt(evaluar(D, mejor)["var"][0]) / 1e6
        th = Z5 / (2 * max(s, 1e-9))
        xn, _, _ = resolver(D, R - th * b2, wobj, delta, filas)
        if xn is None or (xn == mejor).all():
            break
        if p5(xn) > f_mejor + 1e-12:
            mejor, f_mejor = xn, p5(xn)
        else:
            break
    return mejor, st, it


def compromiso_rv(D, wobj, delta, filas, peso_r=0.5, lamC=0.0):
    """Tchebycheff ponderado Revenue-Volume entre las soluciones extremas (ideal y nadir)."""
    cR = D.flat["R"] - lamC * D.flat["CC"]
    xR, _, st = resolver(D, cR, wobj, delta, filas)
    if xR is None:
        return None, st, 0
    xV, _, _ = resolver(D, D.flat["V"], wobj, delta, filas)
    eR, eV = evaluar(D, xR), evaluar(D, xV)
    Ri, Rn = float((eR["R"] - lamC * eR["CC"])[0]), float((eV["R"] - lamC * eV["CC"])[0])
    Vi, Vn = float(eV["V"][0]), float(eR["V"][0])
    if Ri - Rn < 1e-6 or Vi - Vn < 1e-6:
        return xR, st, 2
    pr, pv = max(peso_r, 1e-3), max(1 - peso_r, 1e-3)
    # t ≥ pr (Ri − R)/(Ri − Rn)  ⇔  t (Ri − Rn)/pr + R ≥ Ri
    x, _, st = resolver(D, None, wobj, delta, filas,
                        tcheb=[(cR, Ri, (Ri - Rn) / pr), (D.flat["V"], Vi, (Vi - Vn) / pv)])
    if x is None:
        return xR, st, 2
    return x, st, 3


# ---------------------------------------------------------------------------
# Algoritmos genéticos (script 01, sección 5) con historial de convergencia
# ---------------------------------------------------------------------------
def _ga_prep(D):
    if not hasattr(D, "_ga"):
        REV = np.where(np.isnan(D.M["R"]), -1e18, D.M["R"])
        WPI = np.nan_to_num(D.M["w"], nan=0.0)
        ORDEN = [np.argsort(WPI[j, :D.ns[j]]) for j in range(D.G)]
        RANGO = [np.empty(D.ns[j], int) for j in range(D.G)]
        for j in range(D.G):
            RANGO[j][ORDEN[j]] = np.arange(D.ns[j])
        D._ga = (REV, WPI, ORDEN, RANGO)
    return D._ga


def _reparar(D, x, wobj, delta, max_pasos=40):
    REV, WPI, _, _ = _ga_prep(D)
    x, F = x.copy(), D.filas
    for _ in range(max_pasos):
        w = WPI[F, x].sum()
        d = distancia(w, wobj, delta)
        if d <= 0:
            return x
        objetivo = wobj + delta / 2
        mejor, mejor_val = None, -np.inf
        for j in range(D.G):
            n = D.ns[j]
            dw = WPI[j, :n] - WPI[j, x[j]]
            mejora = d - distancia(w + dw, wobj, delta)
            dr = REV[j, :n] - REV[j, x[j]]
            val = np.where(mejora > 1e-9, dr / D.base["R"] * 100 + 50 * mejora - 1e-3 * np.abs(w + dw - objetivo), -np.inf)
            s = int(np.argmax(val))
            if val[s] > mejor_val:
                mejor, mejor_val = (j, s), val[s]
        if mejor is None:
            return x
        x[mejor[0]] = mejor[1]
    return x


def _busqueda_local(D, x, wobj, delta):
    REV, WPI, _, _ = _ga_prep(D)
    x, F, mejora = x.copy(), D.filas, True
    while mejora:
        mejora = False
        w = WPI[F, x].sum()
        for j in range(D.G):
            n = D.ns[j]
            ok = distancia(w + WPI[j, :n] - WPI[j, x[j]], wobj, delta) <= 0
            dr = np.where(ok, REV[j, :n] - REV[j, x[j]], -np.inf)
            s = int(np.argmax(dr))
            if dr[s] > 1e-6:
                x[j] = s
                w = WPI[F, x].sum()
                mejora = True
    return x


def ag(D, wobj, delta=1.0, variante="propuesto", pob=100, gen=300, semilla=0, p_rep=0.3):
    """Maximiza Revenue. Devuelve (x | None, tiempo, historial por generación del mejor
    Revenue factible en la población, en M MXN, o None si no hay factibles)."""
    REV, WPI, ORDEN, RANGO = _ga_prep(D)
    F, NG = D.filas, D.G
    rng = np.random.default_rng(semilla)
    P = np.column_stack([rng.integers(0, D.ns[j], pob) for j in range(NG)])
    mu, hist_fact, curva = 1.0, [], []
    t0 = time.time()

    def aptitud(P):
        r = REV[F, P].sum(axis=1)
        d = distancia(WPI[F, P].sum(axis=1), wobj, delta)
        if variante == "base":
            return np.where(d > 0, r - 1e12, r), d, r
        return r - mu * d * D.base["R"] / 100 * 10, d, r

    def registra(d, r):
        f = d <= 0
        curva.append(round(float(r[f].max()) / 1e6, 4) if f.any() else None)

    fit, d, r = aptitud(P)
    registra(d, r)
    for _ in range(gen):
        nuevos = np.empty_like(P)
        nuevos[:2] = P[np.argsort(-fit, kind="stable")[:2]]
        for i in range(2, pob):
            a = rng.choice(pob, 3); b = rng.choice(pob, 3)
            p1, p2 = P[a[np.argmax(fit[a])]], P[b[np.argmax(fit[b])]]
            hijo = np.where(rng.random(NG) < 0.5, p1, p2)
            for j in np.where(rng.random(NG) < 1 / NG)[0]:
                if variante == "propuesto" and rng.random() < 0.7:
                    r_ = np.clip(RANGO[j][hijo[j]] + rng.integers(-3, 4), 0, D.ns[j] - 1)
                    hijo[j] = ORDEN[j][r_]
                else:
                    hijo[j] = rng.integers(0, D.ns[j])
            if variante == "propuesto" and rng.random() < p_rep:
                hijo = _reparar(D, hijo, wobj, delta)
            nuevos[i] = hijo
        P = nuevos
        fit, d, r = aptitud(P)
        registra(d, r)
        if variante == "propuesto":
            hist_fact.append(d[np.argmax(fit)] <= 0)
            if len(hist_fact) >= 10:
                ult = hist_fact[-10:]
                mu = mu * 1.5 if not any(ult) else mu / 1.2 if all(ult) else mu
                mu = float(np.clip(mu, 0.1, 1e3))
    fact = np.where(d <= 0)[0]
    if len(fact) == 0:
        return None, time.time() - t0, curva
    x = P[fact[np.argmax(REV[F, P[fact]].sum(axis=1))]]
    if variante == "propuesto":
        x = _busqueda_local(D, x, wobj, delta)
        curva[-1] = round(float(REV[F, x].sum()) / 1e6, 4)
    return x, time.time() - t0, curva


# ---------------------------------------------------------------------------
# Monte Carlo de la demanda
# ---------------------------------------------------------------------------
def montecarlo(D, x, N=10000, sigma=0.30, semilla=1):
    rng = np.random.default_rng(semilla)          # números aleatorios comunes entre soluciones
    lam = rng.normal(1.0, sigma, (N, D.G))
    F = D.filas
    a, b = D.M["a"][F, x], D.M["b"][F, x]
    V, RM = D.M["V"][F, x], D.M["RM"][F, x]
    Rk = (a[None] + lam * b[None]).sum(1)
    Vk = (D.Vb[None] + lam * (V - D.Vb)[None]).sum(1)
    RMk = (D.RMb[None] + lam * (RM - D.RMb)[None]).sum(1)
    return Rk, Vk, Rk / RMk


def resumen_mc(v, base):
    q5 = float(np.quantile(v, 0.05))
    return dict(media=float(v.mean()), sd=float(v.std()), p5=q5, p95=float(np.quantile(v, 0.95)),
                cvar=float(v[v <= q5].mean()), p_bajo_base=float((v < base).mean()))


# ---------------------------------------------------------------------------
# Salidas
# ---------------------------------------------------------------------------
def indicadores(D, x, wobj=None, delta=1.0):
    e = evaluar(D, x)
    R, V, VS, W = float(e["R"][0]), float(e["V"][0]), float(e["VS"][0]), float(e["WPI"][0])
    out = dict(R=R / 1e6, V=V, VS=VS, WPI=W, CC=float(e["CC"][0]) / 1e6,
               dR_pct=100 * (R / D.base["R"] - 1), dV_pct=100 * (V / D.base["V"] - 1),
               dVS_pb=1e4 * (VS - D.base["VS"]),
               sd_R=0.30 * float(np.sqrt(e["var"][0])) / 1e6)
    out["P5_R"] = out["R"] - Z5 * out["sd_R"]
    out["CVaR_R"] = out["R"] - KC * out["sd_R"]
    if wobj is not None:
        out["cumple"] = bool(distancia(W, wobj, delta) <= 1e-9)
    return out


def detalle(D, x):
    F = D.filas
    filas = []
    for j in range(D.G):
        k = x[j]
        filas.append(dict(
            grupo=j + 1, territorio=D.terr[j], categoria=D.cat[j], escenario=int(D.ESC[j][k]),
            n_esc=int(D.ns[j]), wpi=float(D.M["w"][j, k]),
            dR=float(D.M["R"][j, k] - D.Rb[j]) / 1e6, dR_pct=100 * float(D.M["R"][j, k] / D.Rb[j] - 1),
            dV=float(D.M["V"][j, k] - D.Vb[j]), dV_pct=100 * float(D.M["V"][j, k] / D.Vb[j] - 1),
            VS=float(D.M["VS"][j, k]), VSb=float(D.VSb[j]),
            peso=float(D.Rb[j] / D.base["R"])))
    return filas


def histograma(v, lo, hi, nb=40):
    c, e = np.histogram(v, bins=nb, range=(lo, hi))
    return dict(conteos=c.tolist(), bordes=np.round(e, 6).tolist())
