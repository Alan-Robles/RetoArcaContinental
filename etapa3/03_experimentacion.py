"""
Etapa 3 – Experimentación, validación y análisis de resultados
Reto: Optimización de recomendaciones de precio a nivel portafolio (Arca Continental)

Experimentos:
  E0. Ambiente de cómputo y características de las instancias (I1, I2, I3 reales y S5…S50 sintéticas).
  E1. Modelo exacto (programa entero binario, HiGHS) por instancia y WPI objetivo: valor objetivo,
      WPI, factibilidad, tiempo, cota, gap, variables, restricciones y escenarios elegidos.
  E2. Algoritmo genético base (penalización binaria) y propuesto (penalización adaptativa, reparación
      y búsqueda local): 30 corridas independientes (semillas 0–29) por instancia y WPI.
  E3. Monte Carlo (1,000 réplicas, λ_g ~ N(1, 0.30)) sobre las soluciones seleccionadas.
  E4. Análisis de factibilidad del WPI (bajo, medio, alto, cerca del límite, infactible).
  E5. Escalabilidad: tamaño del problema contra tiempo de cómputo de ambos métodos.
  E6. Solución final detallada (I3, WPI objetivo 3 %).
  E7. Figuras.

Requiere: pandas, numpy, scipy, highspy, matplotlib.
Archivos de entrada: data/"Resultados de Optimizacion.csv" y data/"Resumen de Escenarios.csv".
Salidas: resultados/etapa3/ (CSV, figuras y salida_consola.txt).
Uso (desde la carpeta Reto/):  python etapa3/03_experimentacion.py   [--rapido para una prueba corta]
"""
import argparse
import os
import platform
import sys
import time
from pathlib import Path

import highspy
import matplotlib
import numpy as np
import pandas as pd
from scipy import stats

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

RAIZ = Path(__file__).resolve().parents[1]
DATOS = RAIZ / "data"
SAL = RAIZ / "resultados" / "etapa3"
SAL.mkdir(parents=True, exist_ok=True)

ap = argparse.ArgumentParser()
ap.add_argument("--rapido", action="store_true")
ARGS = ap.parse_args()

DELTA = 1.0                         # amplitud de la ventana de WPI (pp)
OBJETIVOS = [0, 1, 2, 3, 4, 5]      # WPI objetivo (%)
N_CORRIDAS = 3 if ARGS.rapido else 30
SEMILLAS = list(range(N_CORRIDAS))
POB, GEN = 100, 300
N_MC, SIGMA, SEMILLA_MC = 1_000, 0.30, 2026
W_FINAL = 3                         # instancia representativa: I3 con WPI objetivo 3 %


class Tee:
    def __init__(self, *f):
        self.f = f

    def write(self, s):
        for f in self.f:
            f.write(s)

    def flush(self):
        for f in self.f:
            f.flush()


sys.stdout = Tee(sys.__stdout__, open(SAL / "salida_consola.txt", "w", encoding="utf-8"))

# =============================================================================
# E0. Ambiente de cómputo
# =============================================================================
print("=" * 90)
print("E0. AMBIENTE DE CÓMPUTO")
print("=" * 90)
print(f"Sistema operativo : {platform.platform()}")
print(f"Procesador        : {platform.processor() or platform.machine()} | núcleos lógicos = {os.cpu_count()}")
print(f"Python {platform.python_version()} | numpy {np.__version__} | pandas {pd.__version__} | "
      f"HiGHS {highspy.Highs().version()} | matplotlib {matplotlib.__version__}")

# =============================================================================
# 1. Datos a nivel producto y construcción de instancias
# =============================================================================
df = pd.read_csv(DATOS / "Resultados de Optimizacion.csv")
vtm = pd.read_csv(DATOS / "Resumen de Escenarios.csv")
df["rev_base"] = df.precio_base * df.volumen_base
df["rev_opt"] = df.precio_simulado * df.volumen_opt
df["dprecio"] = df.precio_simulado / df.precio_base - 1
df["a"] = df.precio_simulado * df.volumen_base
df["cambia"] = (df.precio_simulado - df.precio_base).abs() > 1e-9
CATS = sorted(c.replace("vtm_", "") for c in vtm.columns if c.startswith("vtm_"))


class Instancia:
    """Matrices grupo × escenario (escenarios en el orden de su id original, como en la Etapa 2)."""

    def __init__(self, nombre, tablas, desc, territorios=None, categorias=None, productos=None,
                 prod_opt=None, sintetica=False):
        self.nombre, self.desc, self.sintetica = nombre, desc, sintetica
        self.grupos = list(tablas.keys())
        self.tablas = tablas
        self.NG = len(self.grupos)
        self.N_ESC = np.array([len(tablas[g]) for g in self.grupos])
        self.n = int(self.N_ESC.sum())
        S = self.N_ESC.max()

        def mat(col, relleno=0.0):
            m = np.full((self.NG, S), float(relleno))
            for j, g in enumerate(self.grupos):
                m[j, : self.N_ESC[j]] = tablas[g][col].values
            return m

        self.REV, self.WPI, self.VOL = mat("rev", -1e18), mat("wpi"), mat("vol")
        self.A, self.B, self.DV = mat("a"), mat("b"), mat("dvol")
        self.RB = np.array([tablas[g].rev_base.iloc[0] for g in self.grupos])
        self.VB = np.array([tablas[g].vol_base.iloc[0] for g in self.grupos])
        self.REV_BASE, self.VOL_BASE = self.RB.sum(), self.VB.sum()
        self.FILAS = np.arange(self.NG)
        self.ORDEN = [np.argsort(self.WPI[j, : self.N_ESC[j]], kind="stable") for j in range(self.NG)]
        self.RANGO = []
        for j in range(self.NG):
            r = np.empty(self.N_ESC[j], int)
            r[self.ORDEN[j]] = np.arange(self.N_ESC[j])
            self.RANGO.append(r)
        self.territorios = territorios if territorios is not None else sorted({g[0] for g in self.grupos})
        self.categorias = categorias if categorias is not None else sorted({g[1] for g in self.grupos})
        self.productos, self.prod_opt = productos, prod_opt
        self.wmin = sum(self.WPI[j, : self.N_ESC[j]].min() for j in range(self.NG))
        self.wmax = sum(self.WPI[j, : self.N_ESC[j]].max() for j in range(self.NG))

    def evaluar(self, x):
        x = np.asarray(x)
        return (self.REV[self.FILAS, x].sum(), self.VOL[self.FILAS, x].sum(), self.WPI[self.FILAS, x].sum())


def construir(nombre, desc, territorios=None):
    sub = df if territorios is None else df[df.territorio.isin(territorios)]
    tot = sub.drop_duplicates(["territorio", "categoria", "id_producto"]).rev_base.sum()
    sub = sub.assign(wpi=100 * sub.dprecio * sub.rev_base / tot)
    esc = (sub.groupby(["territorio", "categoria", "escenario"])
              .agg(rev=("rev_opt", "sum"), vol=("volumen_opt", "sum"), wpi=("wpi", "sum"),
                   rev_base=("rev_base", "sum"), vol_base=("volumen_base", "sum"), a=("a", "sum"),
                   n_cambia=("cambia", "sum"))
              .reset_index())
    esc["b"] = esc.rev - esc.a
    esc["dvol"] = esc.vol - esc.vol_base
    esc = esc.merge(vtm.drop(columns="id_optimizacion"), on=["territorio", "categoria", "escenario"], how="left")
    tablas = {g: d.sort_values("escenario").reset_index(drop=True)
              for g, d in esc.groupby(["territorio", "categoria"])}
    tablas = {g: tablas[g] for g in sorted(tablas)}
    prod = sub.drop_duplicates(["territorio", "id_producto"])
    opt = sub.groupby(["territorio", "id_producto"]).cambia.any()
    return Instancia(nombre, tablas, desc, productos=len(prod), prod_opt=int(opt.sum()))


def replicar(base, k, nombre, semilla=7):
    """Instancia sintética: k copias de cada grupo con perturbación ±10 % en las respuestas de cada
    escenario. La contribución al WPI se divide entre k para que el WPI conserve su escala."""
    rng = np.random.default_rng(semilla)
    tablas = {}
    for c in range(k):
        for g in base.grupos:
            t = base.tablas[g][["escenario", "rev", "vol", "wpi", "rev_base", "vol_base", "a", "b", "dvol"]].copy()
            f = 1 + 0.10 * rng.standard_normal(len(t))
            t["rev"] = t.rev_base + (t.rev - t.rev_base) * f
            t["vol"] = t.vol_base + (t.vol - t.vol_base) * f
            t["dvol"] = t.vol - t.vol_base
            t["a"] = t.rev_base + (t.a - t.rev_base) * f
            t["b"] = t.rev - t.a
            t["wpi"] = t.wpi * (1 + 0.10 * rng.standard_normal(len(t))) / k
            tablas[(f"{g[0]}#{c+1}", g[1])] = t
    return Instancia(nombre, tablas, f"{k} copias de I3 con perturbación", sintetica=True,
                     territorios=[f"{t}#{c}" for c in range(k) for t in base.territorios],
                     categorias=base.categorias, productos=base.productos * k, prod_opt=base.prod_opt * k)


TERRS = sorted(df.territorio.unique())
I1 = construir("I1", "Territorio TERR_F (7 categorías)", ["TERR_F"])
I2 = construir("I2", "Territorios TERR_A–TERR_E (categorías A–C)", [t for t in TERRS if t != "TERR_F"])
I3 = construir("I3", "Portafolio completo del reto")
REALES = [I1, I2, I3]
SINT = [replicar(I3, k, f"S{k}") for k in ([2] if ARGS.rapido else [5, 10, 20, 50])]

print("\n" + "=" * 90)
print("CARACTERÍSTICAS DE LAS INSTANCIAS")
print("=" * 90)
filas = []
for I in REALES + SINT:
    por_cat = pd.Series({c: sum(I.N_ESC[j] for j, g in enumerate(I.grupos) if g[1] == c) for c in I.categorias})
    fila = dict(instancia=I.nombre, descripcion=I.desc, territorios=len(I.territorios), categorias=len(I.categorias),
                grupos=I.NG, productos=I.productos, productos_optimizados=I.prod_opt,
                productos_no_optimizados=I.productos - I.prod_opt, escenarios=I.n,
                esc_prom_por_grupo=I.n / I.NG, esc_prom_por_categoria=por_cat.mean(),
                variables=I.n, restricciones=I.NG + 1, parametros=2 * I.n + 2,
                wpi_min=I.wmin, wpi_max=I.wmax, log10_combinaciones=np.log10(I.N_ESC.astype(float)).sum())
    filas.append(fila)
    print(f"{I.nombre}: {I.desc} | T = {fila['territorios']} | C = {fila['categorias']} | G = {I.NG} | "
          f"productos = {I.productos} (optimizados {I.prod_opt}) | escenarios = {I.n} | "
          f"esc/grupo = {fila['esc_prom_por_grupo']:.1f} | esc/categoría = {fila['esc_prom_por_categoria']:.1f} | "
          f"WPI alcanzable = [{I.wmin:.2f}, {I.wmax:.2f}] % | 10^{fila['log10_combinaciones']:.1f} combinaciones")
pd.DataFrame(filas).to_csv(SAL / "E0_instancias.csv", index=False)
print(f"SKU únicos en el portafolio: {df.id_producto.nunique()} | pares territorio-SKU: "
      f"{len(df.drop_duplicates(['territorio', 'id_producto']))}")

# =============================================================================
# E1. Modelo exacto (HiGHS)
# =============================================================================


def resolver(I, w_obj, delta=DELTA, elastico=False, tlim=300.0, gap=1e-9):
    n = I.n
    off = np.concatenate([[0], np.cumsum(I.N_ESC)])
    rev = np.concatenate([I.REV[j, : I.N_ESC[j]] for j in range(I.NG)])
    w = np.concatenate([I.WPI[j, : I.N_ESC[j]] for j in range(I.NG)])
    h = highspy.Highs()
    h.setOptionValue("output_flag", False)
    h.setOptionValue("mip_rel_gap", gap)
    h.setOptionValue("time_limit", tlim)
    inf = highspy.kHighsInf
    nv = n + (2 if elastico else 0)
    h.addVars(nv, np.zeros(nv), np.r_[np.ones(n), [inf, inf]][:nv])
    h.changeColsIntegrality(n, np.arange(n, dtype=np.int32), np.array([highspy.HighsVarType.kInteger] * n))
    costo = np.r_[np.zeros(n), [1.0, 1.0]] if elastico else -rev / 1e6      # se minimiza −Revenue (M MXN)
    h.changeColsCost(nv, np.arange(nv, dtype=np.int32), costo)
    for j in range(I.NG):
        idx = np.arange(off[j], off[j + 1], dtype=np.int32)
        h.addRow(1, 1, len(idx), idx, np.ones(len(idx)))
    todos = np.arange(n, dtype=np.int32)
    if elastico:
        h.addRow(w_obj, inf, n + 1, np.r_[todos, n].astype(np.int32), np.r_[w, 1.0])
        h.addRow(-inf, w_obj + delta, n + 1, np.r_[todos, n + 1].astype(np.int32), np.r_[w, -1.0])
    else:
        h.addRow(w_obj, w_obj + delta, n, todos, w)
    t0 = time.perf_counter()
    h.run()
    t = time.perf_counter() - t0
    info = h.getInfo()
    estado = h.modelStatusToString(h.getModelStatus())
    res = dict(estado=estado, tiempo=t, nodos=info.mip_node_count, n_var=nv, n_res=h.getNumRow(),
               x=None, R=np.nan, V=np.nan, WPI=np.nan, cota=np.nan, gap=np.nan, dist=np.nan)
    if info.primal_solution_status == 2:
        sol = np.array(h.getSolution().col_value)
        x = np.array([int(np.argmax(sol[off[j]:off[j + 1]])) for j in range(I.NG)])
        r, v, wp = I.evaluar(x)
        res.update(x=x, R=r, V=v, WPI=wp)
        if elastico:
            res["dist"] = sol[n] + sol[n + 1]
        else:
            res.update(cota=-info.mip_dual_bound * 1e6, gap=100 * info.mip_gap)
    return res


def ids(I, x):
    return [int(I.tablas[g].escenario.iloc[i]) for g, i in zip(I.grupos, x)]


def afectados(I, x):
    """Grupos cuyo escenario cambia algún precio y pares territorio-SKU con precio distinto al base."""
    g_cambia = sum(int(I.tablas[g].n_cambia.iloc[i] > 0) for g, i in zip(I.grupos, x))
    prod = sum(int(I.tablas[g].n_cambia.iloc[i]) for g, i in zip(I.grupos, x))
    return g_cambia, prod


print("\n" + "=" * 90)
print("E1. MODELO EXACTO (HiGHS, tolerancia relativa 1e-9, límite 300 s)")
print("=" * 90)
OPT, filas = {}, []
for I in REALES:
    for w in OBJETIVOS:
        r = resolver(I, w)
        fila = dict(instancia=I.nombre, W=w, estado=r["estado"], R=r["R"], V=r["V"], WPI=r["WPI"],
                    tiempo=r["tiempo"], cota=r["cota"], gap=r["gap"], nodos=r["nodos"],
                    variables=r["n_var"], restricciones=r["n_res"])
        if r["x"] is not None:
            OPT[(I.nombre, w)] = r["x"]
            gc, pc = afectados(I, r["x"])
            fila.update(dR=100 * (r["R"] / I.REV_BASE - 1), dV=100 * (r["V"] / I.VOL_BASE - 1),
                        grupos_cambian=gc, productos_afectados=pc, vector=str(ids(I, r["x"])))
            print(f"{I.nombre} W = {w} %: {r['estado']} | R = {r['R']/1e6:,.2f} M ({fila['dR']:+.2f} %) | "
                  f"WPI = {r['WPI']:.2f} % | V {fila['dV']:+.2f} % | cota = {r['cota']/1e6:,.2f} M | "
                  f"gap = {r['gap']:.1e} % | nodos = {r['nodos']} | t = {r['tiempo']:.2f} s | "
                  f"grupos con cambio = {gc}/{I.NG} | SKU afectados = {pc}/{I.prod_opt}")
        else:
            el = resolver(I, w, elastico=True)
            fila.update(WPI_cercano=el["WPI"], dist=el["dist"])
            print(f"{I.nombre} W = {w} %: {r['estado']} | t = {r['tiempo']:.2f} s | "
                  f"WPI alcanzable más cercano = {el['WPI']:.2f} % (distancia {el['dist']:.2f} pp)")
        filas.append(fila)
E1 = pd.DataFrame(filas)
E1.to_csv(SAL / "E1_exacto.csv", index=False)

# =============================================================================
# E2. Algoritmos genéticos (misma lógica que etapa2/01_modelo_distribuciones_ag_revenue.py)
# =============================================================================


def distancia(w, w_obj, delta=DELTA):
    return np.maximum(0, w_obj - w) + np.maximum(0, w - w_obj - delta)


def reparar(I, x, w_obj, delta=DELTA, max_pasos=40):
    x = x.copy()
    for _ in range(max_pasos):
        w = I.WPI[I.FILAS, x].sum()
        d = distancia(w, w_obj, delta)
        if d <= 0:
            return x
        objetivo = w_obj + delta / 2
        mejor, mejor_val = None, -np.inf
        for j in range(I.NG):
            n = I.N_ESC[j]
            dw = I.WPI[j, :n] - I.WPI[j, x[j]]
            nueva_d = distancia(w + dw, w_obj, delta)
            mejora = d - nueva_d
            dr = I.REV[j, :n] - I.REV[j, x[j]]
            val = np.where(mejora > 1e-9, dr / I.REV_BASE * 100 + 50 * mejora - 1e-3 * np.abs(w + dw - objetivo), -np.inf)
            s = int(np.argmax(val))
            if val[s] > mejor_val:
                mejor, mejor_val = (j, s), val[s]
        if mejor is None:
            return x
        x[mejor[0]] = mejor[1]
    return x


def busqueda_local(I, x, w_obj, delta=DELTA):
    x = x.copy()
    mejora = True
    while mejora:
        mejora = False
        w = I.WPI[I.FILAS, x].sum()
        for j in range(I.NG):
            n = I.N_ESC[j]
            nw = w + I.WPI[j, :n] - I.WPI[j, x[j]]
            ok = distancia(nw, w_obj, delta) <= 0
            dr = np.where(ok, I.REV[j, :n] - I.REV[j, x[j]], -np.inf)
            s = int(np.argmax(dr))
            if dr[s] > 1e-6:
                x[j] = s
                w = I.WPI[I.FILAS, x].sum()
                mejora = True
    return x


def ag(I, w_obj, variante="propuesto", pob=POB, gen=GEN, semilla=0, p_rep=0.3):
    """Devuelve (x o None, tiempo, historial del mejor Revenue factible de la población por generación)."""
    rng = np.random.default_rng(semilla)
    NG, F = I.NG, I.FILAS
    P = np.column_stack([rng.integers(0, I.N_ESC[j], pob) for j in range(NG)])
    mu, hist_fact, hist = 1.0, [], []
    t0 = time.perf_counter()

    def aptitud(P):
        r = I.REV[F, P].sum(axis=1)
        d = distancia(I.WPI[F, P].sum(axis=1), w_obj)
        if variante == "base":
            return np.where(d > 0, r - 1e12, r), d, r
        return r - mu * d * I.REV_BASE / 100 * 10, d, r

    fit, d, r = aptitud(P)
    for k in range(gen):
        nuevos = np.empty_like(P)
        elite = np.argsort(-fit, kind="stable")[:2]
        nuevos[:2] = P[elite]
        for i in range(2, pob):
            a = rng.choice(pob, 3)
            b = rng.choice(pob, 3)
            p1, p2 = P[a[np.argmax(fit[a])]], P[b[np.argmax(fit[b])]]
            hijo = np.where(rng.random(NG) < 0.5, p1, p2)
            for j in np.where(rng.random(NG) < 1 / NG)[0]:
                if variante == "propuesto" and rng.random() < 0.7:
                    r_ = np.clip(I.RANGO[j][hijo[j]] + rng.integers(-3, 4), 0, I.N_ESC[j] - 1)
                    hijo[j] = I.ORDEN[j][r_]
                else:
                    hijo[j] = rng.integers(0, I.N_ESC[j])
            if variante == "propuesto" and rng.random() < p_rep:
                hijo = reparar(I, hijo, w_obj)
            nuevos[i] = hijo
        P = nuevos
        fit, d, r = aptitud(P)
        hist.append(r[d <= 0].max() if (d <= 0).any() else np.nan)
        if variante == "propuesto":
            hist_fact.append(d[np.argmax(fit)] <= 0)
            if len(hist_fact) >= 10:
                ult = hist_fact[-10:]
                mu = mu * 1.5 if not any(ult) else mu / 1.2 if all(ult) else mu
                mu = float(np.clip(mu, 0.1, 1e3))
    factibles = np.where(d <= 0)[0]
    if len(factibles) == 0:
        return None, time.perf_counter() - t0, np.array(hist)
    x = P[factibles[np.argmax(I.REV[F, P[factibles]].sum(axis=1))]]
    if variante == "propuesto":
        x = busqueda_local(I, x, w_obj)
        hist[-1] = max(hist[-1], I.evaluar(x)[0])
    return x, time.perf_counter() - t0, np.array(hist)


def resumen_ag(revs, tiempos, wpis, r_opt, n):
    revs = np.asarray(revs, float)
    ok = len(revs) > 0
    return dict(factibles=len(revs), pct_factible=100 * len(revs) / n,
                mejor=revs.max() if ok else np.nan, peor=revs.min() if ok else np.nan,
                promedio=revs.mean() if ok else np.nan, mediana=np.median(revs) if ok else np.nan,
                desv=revs.std(ddof=1) if len(revs) > 1 else np.nan,
                cv=100 * revs.std(ddof=1) / revs.mean() if len(revs) > 1 else np.nan,
                gap_mejor=100 * (r_opt - revs.max()) / r_opt if ok else np.nan,
                gap_prom=100 * (r_opt - revs.mean()) / r_opt if ok else np.nan,
                gap_peor=100 * (r_opt - revs.min()) / r_opt if ok else np.nan,
                t_prom=np.mean(tiempos), t_min=np.min(tiempos), t_max=np.max(tiempos),
                wpi_prom=np.mean(wpis) if ok else np.nan)


print("\n" + "=" * 90)
print(f"E2. ALGORITMOS GENÉTICOS ({N_CORRIDAS} corridas por instancia y WPI, semillas 0–{N_CORRIDAS-1}, "
      f"población {POB}, {GEN} generaciones)")
print("=" * 90)
CORR, RES, HIST, MEJOR_AG = [], [], {}, {}
for I in REALES:
    for w in OBJETIVOS:
        if (I.nombre, w) not in OPT:
            continue
        r_opt = I.evaluar(OPT[(I.nombre, w)])[0]
        for var in ["base", "propuesto"]:
            revs, ts, wps, H, mejor = [], [], [], [], (None, -np.inf)
            for s in SEMILLAS:
                x, t, h = ag(I, w, var, semilla=s)
                ts.append(t)
                H.append(h)
                fila = dict(instancia=I.nombre, W=w, variante=var, semilla=s, tiempo=t, factible=x is not None)
                if x is not None:
                    rr, vv, ww = I.evaluar(x)
                    revs.append(rr)
                    wps.append(ww)
                    fila.update(R=rr, V=vv, WPI=ww, gap=100 * (r_opt - rr) / r_opt, vector=str(ids(I, x)))
                    if rr > mejor[1]:
                        mejor = (x, rr)
                CORR.append(fila)
            HIST[(I.nombre, w, var)] = np.array(H)
            MEJOR_AG[(I.nombre, w, var)] = mejor[0]
            s_ = resumen_ag(revs, ts, wps, r_opt, N_CORRIDAS)
            RES.append(dict(instancia=I.nombre, W=w, variante=var, R_opt=r_opt, **s_))
            print(f"{I.nombre} W = {w} % | {var:<9} | factibles {s_['factibles']}/{N_CORRIDAS} | "
                  f"mejor {s_['mejor']/1e6:,.2f} | peor {s_['peor']/1e6:,.2f} | media {s_['promedio']/1e6:,.2f} | "
                  f"mediana {s_['mediana']/1e6:,.2f} | sd {s_['desv']/1e6:.3f} M | CV {s_['cv']:.4f} % | "
                  f"gap medio {s_['gap_prom']:.3f} % | t medio {s_['t_prom']:.2f} s (mín {s_['t_min']:.2f}) | "
                  f"WPI medio {s_['wpi_prom']:.2f} %")
E2c = pd.DataFrame(CORR)
E2c.to_csv(SAL / "E2_ag_corridas.csv", index=False)
E2 = pd.DataFrame(RES)
E2.to_csv(SAL / "E2_ag_resumen.csv", index=False)
np.savez_compressed(SAL / "E2_historiales.npz", **{f"{i}_W{w}_{v}": H for (i, w, v), H in HIST.items()})
conv = []
for (inst, w, var), H in HIST.items():
    H = np.where(np.isfinite(H), H, -np.inf)
    H = np.maximum.accumulate(H, axis=1)                 # mejor factible encontrado hasta la generación k
    H[~np.isfinite(H)] = np.nan
    finales = np.isfinite(H[:, -1])                      # corridas que terminan con solución factible
    for k in range(H.shape[1]):
        col = H[finales, k]
        completo = finales.any() and np.isfinite(col).all()   # todas esas corridas ya tienen factible
        conv.append(dict(instancia=inst, W=w, variante=var, generacion=k + 1,
                         mediana=np.median(col) if completo else np.nan,
                         p25=np.percentile(col, 25) if completo else np.nan,
                         p75=np.percentile(col, 75) if completo else np.nan,
                         pct_con_factible=100 * np.isfinite(H[:, k]).mean()))
pd.DataFrame(conv).to_csv(SAL / "E2_convergencia.csv", index=False)

print("\nPrueba de Mann-Whitney (Revenue propuesto > base):")
for I in REALES:
    for w in OBJETIVOS:
        sb = E2c[(E2c.instancia == I.nombre) & (E2c.W == w) & (E2c.variante == "base") & E2c.factible].R
        sp = E2c[(E2c.instancia == I.nombre) & (E2c.W == w) & (E2c.variante == "propuesto") & E2c.factible].R
        txt = (f"p = {stats.mannwhitneyu(sp, sb, alternative='greater').pvalue:.2e}"
               if len(sb) and len(sp) else "no comparable (una variante sin corridas factibles)")
        print(f"{I.nombre} W = {w} %: {txt} | corridas del propuesto que igualan el óptimo = "
              f"{int((E2c[(E2c.instancia == I.nombre) & (E2c.W == w) & (E2c.variante == 'propuesto')].gap < 1e-6).sum())}")

# =============================================================================
# E3. Monte Carlo (1,000 réplicas) sobre soluciones seleccionadas
# =============================================================================
print("\n" + "=" * 90)
print(f"E3. MONTE CARLO ({N_MC:,} réplicas, λ_g ~ N(1, {SIGMA}), semilla {SEMILLA_MC}, números aleatorios comunes)")
print("=" * 90)
LAM = np.random.default_rng(SEMILLA_MC).normal(1.0, SIGMA, size=(N_MC, I3.NG))


def simular(I, x, lam=LAM):
    rev = (I.A[I.FILAS, x] + lam * I.B[I.FILAS, x]).sum(axis=1)
    vol = (I.VB + lam * I.DV[I.FILAS, x]).sum(axis=1)
    return rev, vol


def resumen_mc(I, x, nombre, W):
    rev, vol = simular(I, x)
    det = I.evaluar(x)
    m, s = rev.mean(), rev.std(ddof=1)
    tq = stats.t.ppf(0.975, N_MC - 1)
    q5 = np.percentile(rev, 5)
    return dict(solucion=nombre, W=W, WPI=det[2], R_det=det[0], E_R=m, sd_R=s, cv_R=100 * s / m,
                min_R=rev.min(), max_R=rev.max(), ic95_inf=m - tq * s / np.sqrt(N_MC), ic95_sup=m + tq * s / np.sqrt(N_MC),
                pi90_inf=q5, pi90_sup=np.percentile(rev, 95), P5=q5, CVaR5=rev[rev <= q5].mean(),
                P_R_bajo_base=(rev < I.REV_BASE).mean(), E_V=vol.mean(), sd_V=vol.std(ddof=1),
                P_V_perdida_3=(vol < 0.97 * I.VOL_BASE).mean(), P_cumple_WPI=1.0)


MC, MUESTRAS = [], {}
for w in OBJETIVOS:
    cand = [("Exacto", OPT[("I3", w)])]
    for var, nom in [("propuesto", "AG propuesto (mejor)"), ("base", "AG base (mejor)")]:
        if MEJOR_AG.get(("I3", w, var)) is not None:
            cand.append((nom, MEJOR_AG[("I3", w, var)]))
    for nom, x in cand:
        r = resumen_mc(I3, x, nom, w)
        MC.append(r)
        if nom == "Exacto":
            MUESTRAS[w] = simular(I3, x)[0]
        print(f"W = {w} % | {nom:<21} | WPI {r['WPI']:.2f} % | E[R] = {r['E_R']/1e6:,.2f} M "
              f"(IC95 {r['ic95_inf']/1e6:,.2f}–{r['ic95_sup']/1e6:,.2f}) | sd {r['sd_R']/1e6:.2f} | "
              f"mín {r['min_R']/1e6:,.1f} | máx {r['max_R']/1e6:,.1f} | P5 {r['P5']/1e6:,.1f} | "
              f"CVaR5 {r['CVaR5']/1e6:,.1f} | P(R<base) {r['P_R_bajo_base']:.3f} | "
              f"P(pérdida V > 3 %) {r['P_V_perdida_3']:.3f}")
E3 = pd.DataFrame(MC)
E3.to_csv(SAL / "E3_montecarlo.csv", index=False)
pd.DataFrame({f"W{w}": v for w, v in MUESTRAS.items()}).to_csv(SAL / "E3_muestras_exacto.csv", index=False)
# convergencia de la media con el número de réplicas (solución final)
rev_f = MUESTRAS[W_FINAL]
for n_ in [100, 250, 500, 1000]:
    print(f"  réplicas = {n_:>5}: E[R] = {rev_f[:n_].mean()/1e6:,.3f} M | semiancho IC95 = "
          f"{1.96*rev_f[:n_].std(ddof=1)/np.sqrt(n_)/1e6:.3f} M")
lam10 = np.random.default_rng(SEMILLA_MC + 1).normal(1.0, SIGMA, size=(10_000, I3.NG))
r10 = simular(I3, OPT[("I3", W_FINAL)], lam10)[0]
print(f"  contraste con 10,000 réplicas independientes: E[R] = {r10.mean()/1e6:,.3f} M | sd = {r10.std()/1e6:.3f} M | "
      f"P5 = {np.percentile(r10, 5)/1e6:,.2f} M")
print("  sensibilidad a σ (solución final, 1,000 réplicas):")
for sg in [0.1, 0.3, 0.5, 0.8]:
    lam_s = np.random.default_rng(SEMILLA_MC).normal(1.0, sg, size=(N_MC, I3.NG))
    rr = simular(I3, OPT[("I3", W_FINAL)], lam_s)[0]
    print(f"    σ = {sg:.1f}: E[R] = {rr.mean()/1e6:,.2f} M | sd = {rr.std()/1e6:.2f} M | P5 = {np.percentile(rr, 5)/1e6:,.1f} M | "
          f"P(R<base) = {(rr < I3.REV_BASE).mean():.3f}")

# =============================================================================
# E4. Análisis de factibilidad del WPI (I3)
# =============================================================================
print("\n" + "=" * 90)
print("E4. ANÁLISIS DE FACTIBILIDAD DEL WPI (I3, ventana [W, W + 1])")
print("=" * 90)
PASO = 0.001
dist = np.array([1.0])
for j in range(I3.NG):
    k = np.round((I3.WPI[j, : I3.N_ESC[j]] - I3.WPI[j, : I3.N_ESC[j]].min()) / PASO).astype(int)
    dist = np.convolve(dist, np.bincount(k) / I3.N_ESC[j])
soporte = I3.wmin + np.arange(len(dist)) * PASO
L10 = np.log10(I3.N_ESC.astype(float)).sum()
BARRIDO = [("bajo", 1), ("medio", 3), ("alto", 5), ("alto", 6), ("cerca del límite", 6.5),
           ("cerca del límite", 7.0), ("cerca del límite", 7.25), ("infactible", 7.5), ("infactible", 8.0)]
n_ag_barrido = min(N_CORRIDAS, 10)
filas = []
for etiqueta, w in BARRIDO:
    p = dist[(soporte >= w - 1e-9) & (soporte <= w + DELTA + 1e-9)].sum()
    r = resolver(I3, w)
    fila = dict(nivel=etiqueta, W=w, factible=r["x"] is not None, R=r["R"], WPI=r["WPI"], tiempo=r["tiempo"],
                nodos=r["nodos"], prob_aleatorio=p, log10_factibles=(np.log10(p) + L10) if p > 0 else -np.inf)
    if r["x"] is not None:
        fila["E_R"] = simular(I3, r["x"])[0].mean()
        fila["dR"] = 100 * (r["R"] / I3.REV_BASE - 1)
    else:
        el = resolver(I3, w, elastico=True)
        fila.update(WPI_cercano=el["WPI"], dist=el["dist"])
    for var in ["base", "propuesto"]:
        ok, ts = 0, []
        for s in range(n_ag_barrido):
            x, t, _ = ag(I3, w, var, semilla=s)
            ok += x is not None
            ts.append(t)
        fila[f"pct_fact_{var}"] = 100 * ok / n_ag_barrido
        fila[f"t_{var}"] = np.mean(ts)
    filas.append(fila)
    extra = (f"R* = {r['R']/1e6:,.2f} M ({fila['dR']:+.2f} %) | E[R] = {fila['E_R']/1e6:,.2f} M | WPI = {r['WPI']:.2f} %"
             if r["x"] is not None else f"INFACTIBLE | WPI alcanzable más cercano = {fila['WPI_cercano']:.2f} % "
                                        f"(faltan {fila['dist']:.2f} pp)")
    print(f"W = {w:>4} % ({etiqueta:<16}) | {extra} | t exacto = {r['tiempo']:.2f} s | nodos = {r['nodos']} | "
          f"P(aleatorio factible) = {p:.2e} | ~10^{fila['log10_factibles']:.1f} combinaciones factibles | "
          f"AG factible: base {fila['pct_fact_base']:.0f} %, propuesto {fila['pct_fact_propuesto']:.0f} % "
          f"({n_ag_barrido} corridas)")
E4 = pd.DataFrame(filas)
E4.to_csv(SAL / "E4_factibilidad_wpi.csv", index=False)
# curva fina de máximo Revenue contra WPI objetivo (para la figura)
curva = []
for w in np.round(np.arange(0, 7.51, 0.25), 2):
    r = resolver(I3, w)
    p = dist[(soporte >= w - 1e-9) & (soporte <= w + DELTA + 1e-9)].sum()
    curva.append(dict(W=w, R=r["R"], V=r["V"], WPI=r["WPI"], tiempo=r["tiempo"], prob_aleatorio=p))
pd.DataFrame(curva).to_csv(SAL / "E4_curva_wpi.csv", index=False)

# =============================================================================
# E5. Escalabilidad
# =============================================================================
print("\n" + "=" * 90)
print("E5. ESCALABILIDAD (exacto: W = 0–5; AG propuesto: W = 3)")
print("=" * 90)
filas = []
n_esc = 3 if ARGS.rapido else 5
for I in REALES + SINT:
    ts, gaps, est = [], [], []
    for w in OBJETIVOS:
        r = resolver(I, w)
        ts.append(r["tiempo"])
        est.append(r["estado"])
        gaps.append(r["gap"])
    r3 = resolver(I, W_FINAL)
    if I.sintetica:
        corr = [ag(I, W_FINAL, "propuesto", semilla=s) for s in range(n_esc)]
        tag = [c[1] for c in corr]
        gp = [100 * (r3["R"] - I.evaluar(c[0])[0]) / r3["R"] for c in corr if c[0] is not None]
        fact = 100 * np.mean([c[0] is not None for c in corr])
        corr_b = [ag(I, W_FINAL, "base", semilla=s) for s in range(n_esc)]
        tag_b = [c[1] for c in corr_b]
        fact_b = 100 * np.mean([c[0] is not None for c in corr_b])
        gp_b = [100 * (r3["R"] - I.evaluar(c[0])[0]) / r3["R"] for c in corr_b if c[0] is not None]
    else:
        q = E2[(E2.instancia == I.nombre) & (E2.W == W_FINAL)].set_index("variante")
        tag, gp, fact = [q.loc["propuesto", "t_prom"]], [q.loc["propuesto", "gap_prom"]], q.loc["propuesto", "pct_factible"]
        tag_b, gp_b, fact_b = [q.loc["base", "t_prom"]], [q.loc["base", "gap_prom"]], q.loc["base", "pct_factible"]
    fila = dict(instancia=I.nombre, grupos=I.NG, escenarios=I.n, variables=I.n, restricciones=I.NG + 1,
                log10_combinaciones=np.log10(I.N_ESC.astype(float)).sum(),
                t_exacto_prom=np.mean(ts), t_exacto_max=np.max(ts), gap_exacto_max=np.nanmax(gaps),
                todos_optimos=all(e == "Optimal" for e in est),
                t_ag_prop=np.mean(tag), gap_ag_prop=np.mean(gp) if gp else np.nan, fact_ag_prop=fact,
                t_ag_base=np.mean(tag_b), gap_ag_base=np.mean(gp_b) if gp_b else np.nan, fact_ag_base=fact_b,
                corridas_ag=n_esc if I.sintetica else N_CORRIDAS)
    filas.append(fila)
    print(f"{I.nombre}: G = {I.NG} | n = {I.n:,} | 10^{fila['log10_combinaciones']:.0f} | exacto t medio = "
          f"{fila['t_exacto_prom']:.2f} s (máx {fila['t_exacto_max']:.2f}) óptimos = {fila['todos_optimos']} | "
          f"AG propuesto t = {fila['t_ag_prop']:.1f} s, gap = {fila['gap_ag_prop']:.3f} %, factible {fila['fact_ag_prop']:.0f} % | "
          f"AG base t = {fila['t_ag_base']:.1f} s, gap = {fila['gap_ag_base']:.3f} %, factible {fila['fact_ag_base']:.0f} %")
E5 = pd.DataFrame(filas)
E5.to_csv(SAL / "E5_escalabilidad.csv", index=False)

# =============================================================================
# E6. Solución final (I3, WPI objetivo 3 %)
# =============================================================================
print("\n" + "=" * 90)
print(f"E6. SOLUCIÓN FINAL (I3, WPI objetivo {W_FINAL} %, ventana [{W_FINAL}, {W_FINAL + DELTA:.0f}] %)")
print("=" * 90)
t0 = time.perf_counter()
rf = resolver(I3, W_FINAL)
xf = rf["x"]
rev_f, vol_f = simular(I3, xf)
filas, vt = [], []
for j, (g, i) in enumerate(zip(I3.grupos, xf)):
    t = I3.tablas[g].iloc[i]
    pb, pr = t.rev_base / t.vol_base, t.a / t.vol_base
    sub = df[(df.territorio == g[0]) & (df.categoria == g[1]) & (df.escenario == t.escenario)]
    filas.append(dict(territorio=g[0], categoria=g[1], escenario=int(t.escenario), precio_base=pb, precio_rec=pr,
                      cambio_precio=100 * (pr / pb - 1), aporte_wpi=t.wpi, R_base=t.rev_base, R_rec=t.rev,
                      dR=t.rev - t.rev_base, V_base=t.vol_base, V_rec=t.vol, dV=100 * (t.vol / t.vol_base - 1),
                      E_R=(I3.A[j, i] + LAM[:, j] * I3.B[j, i]).mean(), skus=len(sub), skus_cambian=int(sub.cambia.sum())))
    vt.append({c: t["vtm_" + c] for c in CATS})
SF = pd.DataFrame(filas)
SF.to_csv(SAL / "E6_solucion_final.csv", index=False)
VT = pd.DataFrame(vt, index=[f"{g[0]}–{g[1]}" for g in I3.grupos])
VT.to_csv(SAL / "E6_transferencias.csv")
pd.set_option("display.width", 250)
print(SF.assign(R_base=SF.R_base / 1e6, R_rec=SF.R_rec / 1e6, dR=SF.dR / 1e6, E_R=SF.E_R / 1e6)
        .round(3).to_string(index=False))
print(f"WPI = {rf['WPI']:.3f} % | R = {rf['R']/1e6:,.2f} M ({100*(rf['R']/I3.REV_BASE-1):+.2f} %) | "
      f"E[R] = {rev_f.mean()/1e6:,.2f} M | P5 = {np.percentile(rev_f, 5)/1e6:,.1f} M | "
      f"V = {rf['V']:,.0f} ({100*(rf['V']/I3.VOL_BASE-1):+.2f} %) | tiempo del solver = {rf['tiempo']:.2f} s")
print(f"Vector de escenarios: {ids(I3, xf)}")
print("Transferencias de volumen (VTM, UC) hacia cada categoría generadas por la solución:")
print(VT.sum().round(0).to_string())
nc = SF[SF.skus_cambian == 0]
print(f"Grupos sin cambio de precio: {len(nc)} ({', '.join(nc.territorio + '–' + nc.categoria)}) | "
      f"SKU con precio distinto al base: {SF.skus_cambian.sum()} de {SF.skus.sum()} pares territorio-SKU | "
      f"SKU nunca optimizados en el portafolio: {I3.productos - I3.prod_opt}")

# =============================================================================
# E7. Figuras
# =============================================================================
plt.rcParams.update({"font.family": "serif", "font.size": 10, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "savefig.dpi": 200, "savefig.bbox": "tight"})
AZUL, ROJO, GRIS, VERDE = "#1F3B5C", "#C8102E", "#8A909A", "#2E7D32"
C = pd.read_csv(SAL / "E2_convergencia.csv")

# 1. Convergencia
fig, axs = plt.subplots(1, 3, figsize=(12, 3.6))
for ax, w in zip(axs, [0, 3, 5]):
    ropt = I3.evaluar(OPT[("I3", w)])[0] / 1e6
    for var, col, nom in [("base", GRIS, "AG base"), ("propuesto", AZUL, "AG propuesto")]:
        q = C[(C.instancia == "I3") & (C.W == w) & (C.variante == var)]
        ax.plot(q.generacion, q.mediana / 1e6, color=col, lw=1.8, label=f"{nom} (mediana)")
        ax.fill_between(q.generacion, q.p25 / 1e6, q.p75 / 1e6, color=col, alpha=0.2, lw=0)
    ax.axhline(ropt, color=ROJO, ls="--", lw=1.2, label="Óptimo exacto")
    ax.set_title(f"WPI objetivo {w} %")
    ax.set_xlabel("Generación")
    lo = C[(C.instancia == "I3") & (C.W == w)].p25.min() / 1e6
    ax.set_ylim(max(lo, ropt - 6) if np.isfinite(lo) else ropt - 6, ropt + 0.6)
axs[0].set_ylabel("Mejor Revenue factible (M MXN)")
axs[0].text(0.5, 0.5, "AG base: ninguna\nsolución factible", transform=axs[0].transAxes, ha="center", color=GRIS)
axs[1].legend(loc="lower right", fontsize=8)
fig.savefig(SAL / "fig1_convergencia.png")
plt.close(fig)

# 2. Boxplot de las corridas (gap contra el óptimo)
fig, ax = plt.subplots(figsize=(10, 3.8))
pos, datos, cols = [], [], []
for k, w in enumerate(OBJETIVOS):
    for d_, (var, col) in enumerate([("base", GRIS), ("propuesto", AZUL)]):
        q = E2c[(E2c.instancia == "I3") & (E2c.W == w) & (E2c.variante == var) & E2c.factible].gap
        pos.append(3 * k + d_)
        datos.append(q.values if len(q) else [np.nan])
        cols.append(col)
bp = ax.boxplot(datos, positions=pos, widths=0.75, patch_artist=True, showfliers=True,
                medianprops=dict(color="white", lw=1.5), flierprops=dict(markersize=3))
for patch, col in zip(bp["boxes"], cols):
    patch.set_facecolor(col)
ax.set_xticks([3 * k + 0.5 for k in range(6)])
ax.set_xticklabels([f"WPI {w} %" for w in OBJETIVOS])
ax.set_ylabel("Brecha contra el óptimo (%)")
ax.text(0, 0.02, "sin factibles", ha="center", fontsize=8, color=GRIS, rotation=90, va="bottom")
ax.legend([bp["boxes"][0], bp["boxes"][1]], ["AG base", "AG propuesto"], loc="upper left")
ax.set_title(f"Brecha de las {N_CORRIDAS} corridas por WPI objetivo (I3)")
fig.savefig(SAL / "fig2_boxplot_corridas.png")
plt.close(fig)

# 3. WPI vs función objetivo
cv = pd.DataFrame(curva)
fig, ax1 = plt.subplots(figsize=(8, 3.8))
ok = cv.R.notna()
ax1.plot(cv.W[ok], 100 * (cv.R[ok] / I3.REV_BASE - 1), "-o", color=AZUL, ms=4, label="Revenue (máx.)")
ax1.plot(cv.W[ok], 100 * (cv.V[ok] / I3.VOL_BASE - 1), "-s", color=ROJO, ms=4, label="Volume de esa solución")
ax1.axvspan(I3.wmax - DELTA, 7.6, color=GRIS, alpha=0.15)
ax1.axvspan(I3.wmax, 7.6, color=GRIS, alpha=0.3)
ax1.text(I3.wmax + 0.04, 0.5, "infactible", rotation=90, fontsize=8, color="k")
ax1.text(I3.wmax - DELTA + 0.05, -5.9, "cerca del\nlímite", fontsize=8, color="k")
ax1.axhline(0, color="k", lw=0.6)
ax1.set_xlabel("WPI objetivo W (ventana [W, W + 1] %)")
ax1.set_ylabel("Cambio contra la situación actual (%)")
ax1.legend(loc="lower left")
ax1.set_title("Máximo Revenue y volumen asociado según el WPI objetivo (I3)")
fig.savefig(SAL / "fig3_wpi_vs_objetivo.png")
plt.close(fig)

# 4. Tamaño vs tiempo
fig, ax = plt.subplots(figsize=(7, 3.8))
ax.loglog(E5.escenarios, E5.t_exacto_prom, "-o", color=ROJO, label="Modelo exacto (media W = 0–5)")
ax.loglog(E5.escenarios, E5.t_ag_prop, "-s", color=AZUL, label="AG propuesto (W = 3)")
ax.loglog(E5.escenarios, E5.t_ag_base, "-^", color=GRIS, label="AG base (W = 3)")
for _, r in E5.iterrows():
    ax.annotate(r.instancia, (r.escenarios, r.t_exacto_prom), textcoords="offset points", xytext=(0, -12),
                fontsize=8, ha="center")
ax.set_xlabel("Número de escenarios (variables binarias)")
ax.set_ylabel("Tiempo de cómputo (s)")
ax.legend()
ax.set_title("Escalabilidad: tamaño del problema contra tiempo")
fig.savefig(SAL / "fig4_escalabilidad.png")
plt.close(fig)

# 5. Exacto vs metaheurística
fig, axs = plt.subplots(1, 2, figsize=(11, 3.6))
for d_, (var, col, nom) in enumerate([("base", GRIS, "AG base"), ("propuesto", AZUL, "AG propuesto")]):
    q = E2[(E2.instancia == "I3") & (E2.variante == var)]
    axs[0].bar(np.arange(6) + (d_ - 0.5) * 0.38, q.pct_factible, width=0.38, color=col, label=nom)
    axs[1].bar(np.arange(6) + (d_ - 0.5) * 0.38, q.gap_prom.fillna(0), width=0.38, color=col, label=nom)
axs[0].axhline(100, color=ROJO, ls="--", lw=1.2, label="Exacto")
axs[1].axhline(0, color=ROJO, ls="--", lw=1.2, label="Exacto (0 %)")
for ax, t in zip(axs, ["Corridas factibles (%)", "Brecha media contra el óptimo (%)"]):
    ax.set_xticks(range(6))
    ax.set_xticklabels([f"{w} %" for w in OBJETIVOS])
    ax.set_xlabel("WPI objetivo")
    ax.set_title(t)
axs[0].legend(loc="lower right", fontsize=8)
fig.savefig(SAL / "fig5_exacto_vs_ag.png")
plt.close(fig)

# 6. Histograma Monte Carlo (solución final)
fig, ax = plt.subplots(figsize=(8, 3.8))
x6 = rev_f / 1e6
ax.hist(x6, bins=40, color=AZUL, alpha=0.85, edgecolor="white")
for v, col, nom in [(x6.mean(), "k", f"E[R] = {x6.mean():,.1f}"), (np.percentile(x6, 5), ROJO, f"P5 = {np.percentile(x6, 5):,.1f}"),
                    (I3.REV_BASE / 1e6, GRIS, f"Situación actual = {I3.REV_BASE/1e6:,.1f}")]:
    ax.axvline(v, color=col, ls="--", lw=1.4, label=nom)
ax.set_xlabel("Revenue simulado (M MXN)")
ax.set_ylabel("Frecuencia")
ax.legend(fontsize=8)
ax.set_title(f"Monte Carlo de la solución final ({N_MC:,} réplicas, σ = {SIGMA})")
fig.savefig(SAL / "fig6_histograma_mc.png")
plt.close(fig)

# 7. Portafolio recomendado
fig, ax = plt.subplots(figsize=(10, 5.2))
etq = SF.territorio.str.replace("TERR_", "T") + "–" + SF.categoria.str.replace("CAT_", "C")
yy = np.arange(len(SF))[::-1]
ax.barh(yy, SF.cambio_precio, color=np.where(SF.cambio_precio >= 0, AZUL, ROJO), height=0.6)
for y_, (cp, e, dr) in zip(yy, SF[["cambio_precio", "escenario", "dR"]].values):
    ax.text(max(cp, 0) + 0.15, y_, f"esc. {int(e)} | ΔR {dr/1e6:+.2f} M", va="center", fontsize=7.5)
ax.set_yticks(yy)
ax.set_yticklabels(etq, fontsize=8)
ax.axvline(0, color="k", lw=0.6)
ax.set_xlabel("Cambio de precio promedio del grupo (%)")
ax.set_xlim(SF.cambio_precio.min() - 0.5, SF.cambio_precio.max() + 4.5)
ax.set_title(f"Portafolio recomendado: WPI {rf['WPI']:.2f} %, Revenue {rf['R']/1e6:,.1f} M MXN "
             f"({100*(rf['R']/I3.REV_BASE-1):+.2f} %)")
fig.savefig(SAL / "fig7_portafolio_final.png")
plt.close(fig)
print("\nFiguras guardadas en", SAL)
