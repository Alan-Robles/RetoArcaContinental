"""
Etapa 2 - Optimizacion de Value Share y optimizacion multiobjetivo
Reto Arca Continental (MA2004B)

Modulo con:
  * carga de datos y parametros por grupo-escenario (misma notacion que la Etapa 2)
  * modelo exacto (programa entero binario con HiGHS) para Revenue, Volume y Value Share
    (Dinkelbach para el cociente del Value Share) y modelo elastico (E)
  * algoritmo genetico con penalizacion continua adaptativa + reparacion para Value Share
  * NSGA-II con dominancia restringida + reparacion para el problema multiobjetivo
  * frente exacto por epsilon-restriccion, hipervolumen y seleccion de compromiso
  * simulacion: muestreo de portafolios aleatorios y Monte Carlo de la demanda

Módulo de apoyo de 02_value_share_multiobjetivo.py (Etapa 2, secciones 2.6, 4.5, 5.5 y 5.6).
Autor: Ignacio Kume Kiyota.
"""
from __future__ import annotations

import time
from dataclasses import dataclass, field

import numpy as np
import pandas as pd
import highspy

CATS = [f"CAT_{c}" for c in "ABCDEFGHIJ"]


# ---------------------------------------------------------------------------
# 1. Datos y parametros
# ---------------------------------------------------------------------------
@dataclass
class Datos:
    grupos: list                 # [(territorio, categoria)] en orden fijo
    esc_ids: list                # ids originales de escenario por grupo (ordenados por w)
    R: list                      # Revenue por escenario (MXN)
    V: list                      # Volume por escenario (UC)
    VS: list                     # Value Share por escenario
    RM: list                     # Revenue de mercado = R / VS
    w: list                      # contribucion al WPI (pp)
    a: list                      # Revenue a volumen base
    b: list                      # respuesta de Revenue (R - a)
    CC: list                     # costo de canibalizacion ponderado (MXN)
    Rbase_g: np.ndarray
    Vbase_g: np.ndarray
    VSbase_g: np.ndarray
    omega: pd.DataFrame = None   # ponderacion de competencia
    kappa: pd.DataFrame = None
    base: dict = field(default_factory=dict)

    @property
    def G(self):
        return len(self.grupos)

    @property
    def ns(self):
        return np.array([len(r) for r in self.R])

    # matrices rellenadas (G x max_ns) para evaluacion vectorizada
    def matrices(self):
        if hasattr(self, "_mat"):
            return self._mat
        m = self.ns.max()
        def pad(lst):
            M = np.full((self.G, m), np.nan)
            for g, arr in enumerate(lst):
                M[g, :len(arr)] = arr
            return M
        self._mat = {k: pad(getattr(self, k)) for k in ["R", "V", "VS", "RM", "w", "a", "b", "CC"]}
        return self._mat


def cargar(ruta_resultados: str, ruta_resumen: str | None = None) -> Datos:
    df = pd.read_csv(ruta_resultados)
    df.columns = [c.strip().lower().replace(" ", "_") for c in df.columns]
    df["rev_base"] = df.precio_base * df.volumen_base
    df["rev_opt"] = df.precio_simulado * df.volumen_opt
    df["rev_a"] = df.precio_simulado * df.volumen_base
    tot_rev_base = (df.drop_duplicates(["territorio", "categoria", "id_producto"]).rev_base.sum())
    df["wpi_i"] = 100 * df.rev_base / tot_rev_base * (df.precio_simulado / df.precio_base - 1)

    agg = (df.groupby(["territorio", "categoria", "escenario"])
             .agg(R=("rev_opt", "sum"), V=("volumen_opt", "sum"), A=("rev_a", "sum"),
                  w=("wpi_i", "sum"), VS=("value_share_opt", "first"),
                  Rb=("rev_base", "sum"), Vb=("volumen_base", "sum"), VSb=("value_share_base", "first"))
             .reset_index())
    agg["RM"] = agg.R / agg.VS

    # ---- competencia entre categorias (ecuaciones 3-5 de la Etapa 2) ----
    pbar = (df.drop_duplicates(["territorio", "categoria", "id_producto"])
              .groupby("categoria").apply(lambda d: d.rev_base.sum() / d.volumen_base.sum()))
    kappa = omega = None
    agg["CC"] = 0.0
    if ruta_resumen is not None:
        sm = pd.read_csv(ruta_resumen)
        sm.columns = [c.strip().lower().replace(" ", "_") for c in sm.columns]
        vtm_cols = [c for c in sm.columns if c.startswith("vtm_")]
        sm = sm.rename(columns={c: "vtm_" + c.split("vtm_")[1].upper() for c in vtm_cols})
        vtm_cols = ["vtm_" + c for c in CATS if "vtm_" + c in sm.columns]
        agg = agg.merge(sm[["territorio", "categoria", "escenario"] + vtm_cols],
                        on=["territorio", "categoria", "escenario"], how="left").fillna({c: 0 for c in vtm_cols})
        agg["dV"] = (agg.V - agg.Vb).abs()
        num = agg.groupby("categoria")[vtm_cols].apply(lambda d: d.abs().sum())
        den = agg.groupby("categoria").dV.sum()
        kappa = num.div(den, axis=0)
        kappa.columns = [c.replace("vtm_", "") for c in kappa.columns]
        for c in kappa.index:
            if c in kappa.columns:
                kappa.loc[c, c] = 0.0
        omega = kappa.div(kappa.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)
        pb = np.array([pbar.get(c, 0.0) for c in kappa.columns])
        cc = np.zeros(len(agg))
        for j, (cat, row) in enumerate(zip(agg.categoria, agg[vtm_cols].values)):
            cc[j] = np.sum(omega.loc[cat].values * pb * np.abs(row))
        agg["CC"] = cc

    grupos = sorted(agg[["territorio", "categoria"]].drop_duplicates().itertuples(index=False, name=None))
    d = dict(R=[], V=[], VS=[], RM=[], w=[], a=[], b=[], CC=[], esc=[])
    Rb, Vb, VSb = [], [], []
    for t, c in grupos:
        s = agg[(agg.territorio == t) & (agg.categoria == c)].sort_values("w", kind="stable")
        d["R"].append(s.R.values); d["V"].append(s.V.values); d["VS"].append(s.VS.values)
        d["RM"].append(s.RM.values); d["w"].append(s.w.values); d["a"].append(s.A.values)
        d["b"].append(s.R.values - s.A.values); d["CC"].append(s.CC.values)
        d["esc"].append(s.escenario.values)
        Rb.append(s.Rb.iloc[0]); Vb.append(s.Vb.iloc[0]); VSb.append(s.VSb.iloc[0])
    D = Datos(grupos, d["esc"], d["R"], d["V"], d["VS"], d["RM"], d["w"], d["a"], d["b"], d["CC"],
              np.array(Rb), np.array(Vb), np.array(VSb), omega, kappa)
    D.base = dict(R=float(np.sum(Rb)), V=float(np.sum(Vb)),
                  VS=float(np.sum(Rb) / np.sum(np.array(Rb) / np.array(VSb))), WPI=0.0)
    return D


# ---------------------------------------------------------------------------
# 2. Evaluacion de portafolios (vector x de indices por grupo, 0..n_g-1)
# ---------------------------------------------------------------------------
def evaluar(D: Datos, X):
    """X: (n, G) o (G,). Devuelve dict de arreglos (n,)."""
    X = np.atleast_2d(X)
    M = D.matrices()
    gi = np.arange(D.G)
    out = {k: M[k][gi, X].sum(axis=1) for k in ["R", "V", "RM", "w", "CC"]}
    out["VS"] = out["R"] / out["RM"]
    out["WPI"] = out.pop("w")
    return out


def distancia(wpi, wobj, delta=1.0):
    return np.maximum(0, wobj - wpi) + np.maximum(0, wpi - wobj - delta)


def vector_escenarios(D: Datos, x):
    """Traduce indices internos a ids de escenario originales (entregable del reto)."""
    return [int(D.esc_ids[g][x[g]]) for g in range(D.G)]


# ---------------------------------------------------------------------------
# 3. Modelo exacto (HiGHS)
# ---------------------------------------------------------------------------
class MIP:
    """Programa entero binario de eleccion multiple con la ventana de WPI y filas opcionales."""

    def __init__(self, D: Datos, gap=1e-9, tlim=120):
        self.D = D
        self.off = np.concatenate([[0], np.cumsum(D.ns)])
        self.n = int(self.off[-1])
        self.gap, self.tlim = gap, tlim
        self.cat = lambda key: np.concatenate(getattr(D, key))

    def resolver(self, c, wobj=None, delta=1.0, filas=(), maximizar=True, elastico=False, x0=None):
        """c: coeficientes (n,). filas: [(coef(n,), lo, hi)]. Devuelve (x, valor, estado, tiempo)."""
        D, n = self.D, self.n
        h = highspy.Highs()
        h.setOptionValue("output_flag", False)
        h.setOptionValue("mip_rel_gap", self.gap)
        h.setOptionValue("mip_abs_gap", 1e-9)
        h.setOptionValue("time_limit", float(self.tlim))
        inf = highspy.kHighsInf
        nv = n + (2 if elastico else 0)
        h.addVars(nv, np.zeros(nv), np.r_[np.ones(n), [inf, inf]][:nv])
        h.changeColsIntegrality(n, np.arange(n, dtype=np.int32),
                                np.array([highspy.HighsVarType.kInteger] * n))
        sgn = -1.0 if maximizar else 1.0
        cost = np.r_[sgn * np.asarray(c, float), [0, 0]][:nv] if not elastico else np.r_[np.zeros(n), [1, 1]]
        h.changeColsCost(nv, np.arange(nv, dtype=np.int32), cost)
        for g in range(D.G):
            idx = np.arange(self.off[g], self.off[g + 1], dtype=np.int32)
            h.addRow(1, 1, len(idx), idx, np.ones(len(idx)))
        allidx = np.arange(n, dtype=np.int32)
        w = self.cat("w")
        if wobj is not None:
            if elastico:   # w y + u- >= wobj ; w y - u+ <= wobj + delta
                h.addRow(wobj, inf, n + 1, np.r_[allidx, n].astype(np.int32), np.r_[w, 1.0])
                h.addRow(-inf, wobj + delta, n + 1, np.r_[allidx, n + 1].astype(np.int32), np.r_[w, -1.0])
            else:
                h.addRow(wobj, wobj + delta, n, allidx, w)
        for coef, lo, hi in filas:
            h.addRow(-inf if lo is None else lo, inf if hi is None else hi, n, allidx, np.asarray(coef, float))
        t0 = time.time()
        h.run()
        dt = time.time() - t0
        st = h.modelStatusToString(h.getModelStatus())
        if st == "Time limit reached":
            import warnings
            warnings.warn(f"HiGHS alcanzó el límite de tiempo ({self.tlim} s): la solución puede no ser óptima")
        if st not in ("Optimal", "Time limit reached") or h.getInfo().primal_solution_status == 0:
            return None, None, st, dt
        sol = np.array(h.getSolution().col_value)
        x = np.array([int(np.argmax(sol[self.off[g]:self.off[g + 1]])) for g in range(D.G)])
        val = h.getInfo().objective_function_value
        if elastico:
            return x, sol[n] + sol[n + 1], st, dt
        return x, sgn * val, st, dt

    # ---- objetivos lineales ----
    def max_lineal(self, key, wobj, delta=1.0, filas=()):
        return self.resolver(self.cat(key), wobj, delta, filas)

    def fila_vs_min(self, vsmin):
        """R(y)/RM(y) >= vsmin  <=>  sum (R - vsmin RM) y >= 0."""
        return (self.cat("R") - vsmin * self.cat("RM"), 0.0, None)

    def fila_min(self, key, minimo):
        return (self.cat(key), minimo, None)

    def elastico(self, wobj, delta=1.0, filas=()):
        return self.resolver(np.zeros(self.n), wobj, delta, filas, elastico=True)

    # ---- Value Share: algoritmo de Dinkelbach ----
    def dinkelbach(self, wobj, delta=1.0, filas=(), lamC=0.0, tol=1e-10, maxit=30, x0=None):
        """max (R(y) - lamC CC(y)) / RM(y) s.a. ventana WPI y filas.
        Devuelve x, VS*, historial de iteraciones."""
        R, RM, CC = self.cat("R"), self.cat("RM"), self.cat("CC")
        num = R - lamC * CC
        if x0 is None:
            x0, _, st, _ = self.max_lineal("R", wobj, delta, filas)
            if x0 is None:
                return None, None, []
        e = evaluar(self.D, x0)
        q = float((e["R"] - lamC * e["CC"])[0] / e["RM"][0])
        hist, ttot = [], 0.0
        for it in range(maxit):
            x, F, st, dt = self.resolver(num - q * RM, wobj, delta, filas)
            ttot += dt
            e = evaluar(self.D, x)
            qn = float((e["R"] - lamC * e["CC"])[0] / e["RM"][0])
            hist.append(dict(iter=it + 1, q=q, F=F, q_nuevo=qn, tiempo=dt))
            # F(q) = max sum (num - q RM) y ;  F(q*) = 0 en el optimo
            if F <= tol * max(1.0, abs(q) * e["RM"][0]) or abs(qn - q) < 1e-13:
                q = qn
                break
            q = qn
        return x, q, hist


# ---------------------------------------------------------------------------
# 4. Operadores comunes de las metaheuristicas
# ---------------------------------------------------------------------------
def objetivo_escalar(D, nombre, lamC=0.0, pesos=None, ref=None):
    """Devuelve f(eval_dict) -> arreglo a maximizar."""
    if nombre == "R":
        return lambda e: e["R"] - lamC * e["CC"]
    if nombre == "V":
        return lambda e: e["V"]
    if nombre == "VS":
        return lambda e: (e["R"] - lamC * e["CC"]) / e["RM"]
    raise ValueError(nombre)


def _vecindario(D, x, lamC_dummy=None):
    """Totales de todos los vecinos de un cambio: matrices (G, max_ns) por indicador."""
    M = D.matrices()
    gi = np.arange(D.G)
    tot = {k: M[k][gi, x].sum() for k in ["R", "V", "RM", "w", "CC"]}
    vec = {k: tot[k] + (M[k] - M[k][gi, x][:, None]) for k in ["R", "V", "RM", "w", "CC"]}
    vec["VS"] = vec["R"] / vec["RM"]
    vec["WPI"] = vec.pop("w")
    return vec, tot


def reparar(D, x, wobj, delta, fobj, rng=None, maxpasos=60):
    """Reparacion voraz: mientras d(x)>0 cambia el escenario de un grupo, eligiendo entre los
    cambios que reducen d el de mejor razon (perdida de objetivo)/(reduccion de d).
    Si algun cambio alcanza la ventana, elige el de menor perdida entre ellos."""
    x = x.copy()
    for _ in range(maxpasos):
        e = evaluar(D, x)
        d0 = distancia(e["WPI"][0], wobj, delta)
        if d0 <= 1e-12:
            break
        f0 = fobj(e)[0]
        vec, _ = _vecindario(D, x)
        dc = distancia(vec["WPI"], wobj, delta)
        fc = fobj(vec)
        valido = ~np.isnan(dc)
        red = np.where(valido, d0 - np.nan_to_num(dc, nan=d0), 0)
        if (red <= 1e-12).all():
            break
        fact = valido & (np.nan_to_num(dc, nan=1) <= 1e-12)
        if fact.any():
            g, j = np.unravel_index(np.argmax(np.where(fact, fc, -np.inf)), fc.shape)
        else:
            perdida = np.maximum(f0 - np.nan_to_num(fc, nan=f0), 0)
            score = np.where(red > 1e-12, red / (perdida + 1e-12 * abs(f0) + 1e-15), -np.inf)
            g, j = np.unravel_index(np.argmax(score), score.shape)
        x[g] = j
    return x


def busqueda_local(D, x, wobj, delta, fobj, maxit=200):
    """Mejor mejora de un cambio, conservando factibilidad."""
    x = x.copy()
    for _ in range(maxit):
        f0 = fobj(evaluar(D, x))[0]
        vec, _ = _vecindario(D, x)
        dc = distancia(vec["WPI"], wobj, delta)
        fc = np.where(np.nan_to_num(dc, nan=1) <= 1e-12, np.nan_to_num(fobj(vec), nan=-np.inf), -np.inf)
        g, j = np.unravel_index(np.argmax(fc), fc.shape)
        if fc[g, j] > f0 + 1e-13 * abs(f0):
            x[g] = j
        else:
            break
    return x


def mutar(D, X, rng, pm=None, vecino=0.7, radio=3):
    n, G = X.shape
    pm = 1.0 / G if pm is None else pm
    mask = rng.random((n, G)) < pm
    ns = D.ns[None, :].repeat(n, 0)
    vec = rng.random((n, G)) < vecino
    paso = rng.integers(-radio, radio + 1, size=(n, G))
    nuevo_v = np.clip(X + paso, 0, ns - 1)
    nuevo_a = (rng.random((n, G)) * ns).astype(int)
    Y = np.where(mask, np.where(vec, nuevo_v, nuevo_a), X)
    return Y


def cruza_uniforme(P1, P2, rng):
    m = rng.random(P1.shape) < 0.5
    return np.where(m, P1, P2)


def poblacion_aleatoria(D, n, rng):
    return (rng.random((n, D.G)) * D.ns[None, :]).astype(int)


# ---------------------------------------------------------------------------
# 5. Algoritmo genetico mono-objetivo (Value Share) con penalizacion adaptativa
# ---------------------------------------------------------------------------
def ag_mono(D, wobj, objetivo="VS", delta=1.0, lamC=0.0, pop=100, gens=300, p_rep=0.3,
            binaria=False, semilla=0, escala=None):
    """binaria=True reproduce la penalizacion de la solucion base (pena de muerte)."""
    rng = np.random.default_rng(semilla)
    fobj = objetivo_escalar(D, objetivo, lamC)
    if escala is None:   # unidades de objetivo por punto porcentual de violacion
        escala = {"R": D.base["R"] / 100, "V": D.base["V"] / 100, "VS": D.base["VS"] / 100}[objetivo]
    mu, hist = 1.0, []
    X = poblacion_aleatoria(D, pop, rng)
    t0 = time.time()
    mejor_fact, f_mejor = None, -np.inf

    def aptitud(X):
        e = evaluar(D, X)
        f = fobj(e)
        d = distancia(e["WPI"], wobj, delta)
        if binaria:
            F = np.where(d > 0, -1e18, f)
        else:
            F = f - mu * 10 * escala * d
        return F, f, d

    for gen in range(gens):
        F, f, d = aptitud(X)
        fact = d <= 1e-12
        if fact.any():
            j = np.argmax(np.where(fact, f, -np.inf))
            if f[j] > f_mejor:
                f_mejor, mejor_fact = f[j], X[j].copy()
        jb = int(np.argmax(F))
        hist.append(bool(fact[jb]))
        if not binaria and len(hist) >= 10:
            ult = hist[-10:]
            if not any(ult):
                mu *= 1.5
            elif all(ult):
                mu /= 1.2
        # elitismo + torneo 3
        orden = np.argsort(-F, kind="stable")   # estable: los empates (pena de muerte) son reproducibles
        hijos = [X[orden[0]].copy(), X[orden[1]].copy()]
        nh = pop - 2
        t1 = rng.integers(0, pop, (nh, 3)); t2 = rng.integers(0, pop, (nh, 3))
        p1 = X[t1[np.arange(nh), np.argmax(F[t1], axis=1)]]
        p2 = X[t2[np.arange(nh), np.argmax(F[t2], axis=1)]]
        H = cruza_uniforme(p1, p2, rng)
        H = mutar(D, H, rng, vecino=0.0 if binaria else 0.7)
        if not binaria:
            for i in np.where(rng.random(nh) < p_rep)[0]:
                H[i] = reparar(D, H[i], wobj, delta, fobj)
        X = np.vstack([np.array(hijos), H])
    F, f, d = aptitud(X)
    fact = d <= 1e-12
    if fact.any():
        j = np.argmax(np.where(fact, f, -np.inf))
        if f[j] > f_mejor:
            f_mejor, mejor_fact = f[j], X[j].copy()
    if mejor_fact is not None and not binaria:
        mejor_fact = busqueda_local(D, mejor_fact, wobj, delta, fobj)
    return mejor_fact, time.time() - t0


# ---------------------------------------------------------------------------
# 6. NSGA-II con dominancia restringida (Deb, 2000) + reparacion
# ---------------------------------------------------------------------------
def _objs(e, lamC=0.0):
    # todas a maximizar
    return np.column_stack([e["R"] - lamC * e["CC"], e["V"], e["VS"]])


def ordenamiento_no_dominado(Fo, viol):
    """Fo: (n,k) a maximizar; viol: (n,) violacion. Dominancia restringida."""
    n = len(Fo)
    ge = (Fo[:, None, :] >= Fo[None, :, :]).all(-1)
    gt = (Fo[:, None, :] > Fo[None, :, :]).any(-1)
    dom_obj = ge & gt
    fi = viol <= 1e-12
    dom = np.where(fi[:, None] & fi[None, :], dom_obj,
                   np.where(fi[:, None] & ~fi[None, :], True,
                            np.where(~fi[:, None] & ~fi[None, :], viol[:, None] < viol[None, :], False)))
    np.fill_diagonal(dom, False)
    ndom = dom.sum(0)
    rango = np.full(n, -1)
    frente, r = np.where(ndom == 0)[0], 0
    while len(frente):
        rango[frente] = r
        ndom = ndom - dom[frente].sum(0)
        ndom[rango >= 0] = 10 ** 9
        frente = np.where(ndom == 0)[0]
        r += 1
    return rango


def distancia_hacinamiento(Fo, rango):
    n, k = Fo.shape
    cd = np.zeros(n)
    for r in np.unique(rango):
        idx = np.where(rango == r)[0]
        if len(idx) <= 2:
            cd[idx] = np.inf
            continue
        for m in range(k):
            o = idx[np.argsort(Fo[idx, m], kind="stable")]
            rngm = Fo[o[-1], m] - Fo[o[0], m]
            cd[o[0]] = cd[o[-1]] = np.inf
            if rngm > 0:
                cd[o[1:-1]] += (Fo[o[2:], m] - Fo[o[:-2], m]) / rngm
    return cd


def nsga2(D, wobj, delta=1.0, pop=200, gens=300, p_rep=0.3, lamC=0.0, semilla=0, siembra=None):
    rng = np.random.default_rng(semilla)
    fR = objetivo_escalar(D, "R", lamC)
    fV = objetivo_escalar(D, "V")
    fS = objetivo_escalar(D, "VS", lamC)
    X = poblacion_aleatoria(D, pop, rng)
    if siembra is not None:
        X[:len(siembra)] = siembra
    t0 = time.time()

    def evalua(X):
        e = evaluar(D, X)
        return _objs(e, lamC), distancia(e["WPI"], wobj, delta)

    Fo, vi = evalua(X)
    rango = ordenamiento_no_dominado(Fo, vi)
    cd = distancia_hacinamiento(Fo, rango)
    archivo = []
    for gen in range(gens):
        # torneo binario por (rango, hacinamiento)
        def torneo(k):
            a, b = rng.integers(0, pop, k), rng.integers(0, pop, k)
            mejor_a = (rango[a] < rango[b]) | ((rango[a] == rango[b]) & (cd[a] > cd[b]))
            return np.where(mejor_a, a, b)
        P1, P2 = X[torneo(pop)], X[torneo(pop)]
        H = cruza_uniforme(P1, P2, rng)
        H = mutar(D, H, rng)
        # reparacion con un objetivo elegido al azar (diversidad en el frente)
        for i in np.where(rng.random(pop) < p_rep)[0]:
            H[i] = reparar(D, H[i], wobj, delta, [fR, fV, fS][rng.integers(3)])
        Fh, vh = evalua(H)
        U = np.vstack([X, H]); FU = np.vstack([Fo, Fh]); vU = np.r_[vi, vh]
        # elimina duplicados
        _, uidx = np.unique(U, axis=0, return_index=True)
        U, FU, vU = U[uidx], FU[uidx], vU[uidx]
        rU = ordenamiento_no_dominado(FU, vU)
        cU = distancia_hacinamiento(FU, rU)
        orden = np.lexsort((-cU, rU))[:pop]
        if len(orden) < pop:   # rellena si hubo muchos duplicados
            extra = poblacion_aleatoria(D, pop - len(orden), rng)
            U = np.vstack([U[orden], extra]); FU, vU = evalua(U)
            orden = np.arange(pop)
            rU = ordenamiento_no_dominado(FU, vU); cU = distancia_hacinamiento(FU, rU)
        X, Fo, vi, rango, cd = U[orden], FU[orden], vU[orden], rU[orden], cU[orden]
        archivo.append(X[(rango == 0) & (vi <= 1e-12)])
    # archivo externo de no dominados factibles
    A = np.unique(np.vstack(archivo + [X[vi <= 1e-12]]), axis=0) if len(archivo) else X
    FA, vA = evalua(A)
    A, FA = A[vA <= 1e-12], FA[vA <= 1e-12]
    nd = no_dominados(FA)
    return A[nd], FA[nd], time.time() - t0


def no_dominados(F):
    """Indices no dominados (maximizar)."""
    if len(F) == 0:
        return np.array([], int)
    ge = (F[:, None, :] >= F[None, :, :]).all(-1)
    gt = (F[:, None, :] > F[None, :, :]).any(-1)
    dom = (ge & gt).any(0)
    return np.where(~dom)[0]


# ---------------------------------------------------------------------------
# 7. Frente exacto por epsilon-restriccion
# ---------------------------------------------------------------------------
def frente_epsilon(mip: MIP, wobj, delta=1.0, nV=8, nS=8, lamC=0.0):
    """max R s.a. V >= epsV, VS >= epsVS sobre una rejilla entre las soluciones extremas."""
    D = mip.D
    xR, _, _, _ = mip.max_lineal("R", wobj, delta)
    xV, _, _, _ = mip.max_lineal("V", wobj, delta)
    xS, vsmax, _ = mip.dinkelbach(wobj, delta)
    eR, eV, eS = (evaluar(D, x) for x in (xR, xV, xS))
    Vlo, Vhi = min(eR["V"][0], eS["V"][0]), eV["V"][0]
    Slo, Shi = min(eR["VS"][0], eV["VS"][0]), eS["VS"][0]
    sol, tiempo = [xR, xV, xS], 0.0
    cR = mip.cat("R") - lamC * mip.cat("CC")
    for ev in np.linspace(Vlo, Vhi, nV):
        for es in np.linspace(Slo, Shi, nS):
            x, val, st, dt = mip.resolver(cR, wobj, delta,
                                          [mip.fila_min("V", ev * (1 - 1e-12)), mip.fila_vs_min(es - 1e-12)])
            tiempo += dt
            if x is not None:
                sol.append(x)
    S = np.unique(np.array(sol), axis=0)
    F = _objs(evaluar(D, S), lamC)
    nd = no_dominados(F)
    return S[nd], F[nd], tiempo


# ---------------------------------------------------------------------------
# 8. Indicadores de calidad del frente y seleccion de compromiso
# ---------------------------------------------------------------------------
def normalizar(F, ideal, nadir):
    return (F - nadir) / np.where(ideal - nadir == 0, 1, ideal - nadir)


def hipervolumen_3d(Fn, ref=None):
    """Hipervolumen exacto (maximizar) de puntos normalizados en [0,1]^3 respecto de ref (0,0,0)
    por rebanadas en el tercer objetivo."""
    ref = np.zeros(3) if ref is None else ref
    P = Fn[(Fn > ref).all(1)]
    if len(P) == 0:
        return 0.0
    P = P[np.argsort(-P[:, 2], kind="stable")]
    hv, z = 0.0, P[:, 2]
    for i in range(len(P)):
        z_sig = z[i + 1] if i + 1 < len(P) else ref[2]
        if z[i] - z_sig <= 0:
            continue
        Q = P[:i + 1, :2]
        Q = Q[np.argsort(-Q[:, 0], kind="stable")]
        area, ymax = 0.0, ref[1]
        for qx, qy in Q:
            if qy > ymax:
                area += (qx - ref[0]) * (qy - ymax)
                ymax = qy
        hv += area * (z[i] - z_sig)
    return hv


def igd(Fref_n, F_n):
    """Distancia generacional invertida (menor es mejor) en espacio normalizado."""
    d = np.sqrt(((Fref_n[:, None, :] - F_n[None, :, :]) ** 2).sum(-1)).min(1)
    return float(d.mean())


def compromiso(F, pesos=(1 / 3, 1 / 3, 1 / 3), ideal=None, nadir=None):
    """Indice de la solucion de compromiso: minima distancia de Tchebycheff ponderada al ideal."""
    ideal = F.max(0) if ideal is None else ideal
    nadir = F.min(0) if nadir is None else nadir
    Fn = normalizar(F, ideal, nadir)
    t = (np.asarray(pesos)[None, :] * (1 - Fn)).max(1) + 1e-4 * (np.asarray(pesos)[None, :] * (1 - Fn)).sum(1)
    return int(np.argmin(t))


# ---------------------------------------------------------------------------
# 9. Simulacion
# ---------------------------------------------------------------------------
def muestreo_aleatorio(D, n=2_000_000, lote=200_000, semilla=1):
    """Portafolios uniformes: devuelve DataFrame con WPI, R, V, VS, CC."""
    rng = np.random.default_rng(semilla)
    partes = []
    for i in range(0, n, lote):
        X = poblacion_aleatoria(D, min(lote, n - i), rng)
        e = evaluar(D, X)
        partes.append(pd.DataFrame({k: e[k] for k in ["WPI", "R", "V", "VS", "CC"]}))
    return pd.concat(partes, ignore_index=True)


def montecarlo_demanda(D, x, N=10_000, sigma=0.30, semilla=1, lam=None):
    """lambda_g ~ N(1, sigma) por grupo: Q = Qbase + lambda (Qopt - Qbase).
    Revenue de mercado: RM = RMbase + lambda (RM_s - RMbase)."""
    rng = np.random.default_rng(semilla)
    lam = rng.normal(1.0, sigma, (N, D.G)) if lam is None else lam
    gi = np.arange(D.G)
    M = D.matrices()
    a, b = M["a"][gi, x], M["b"][gi, x]
    V = M["V"][gi, x]; RM = M["RM"][gi, x]
    RMb = D.Rbase_g / D.VSbase_g
    Rk = (a[None] + lam * b[None]).sum(1)
    Vk = (D.Vbase_g[None] + lam * (V - D.Vbase_g)[None]).sum(1)
    RMk = (RMb[None] + lam * (RM - RMb)[None]).sum(1)
    return pd.DataFrame({"R": Rk, "V": Vk, "VS": Rk / RMk})


def resumen_mc(sim, base):
    return dict(E_VS=sim.VS.mean(), sd_VS=sim.VS.std(), p5_VS=sim.VS.quantile(0.05),
                P_VS_bajo_base=(sim.VS < base["VS"]).mean(),
                E_R=sim.R.mean(), sd_R=sim.R.std(), p5_R=sim.R.quantile(0.05),
                E_V=sim.V.mean(), sd_V=sim.V.std(), p5_V=sim.V.quantile(0.05),
                P_R_bajo_base=(sim.R < base["R"]).mean(), P_V_bajo_base=(sim.V < base["V"]).mean())
