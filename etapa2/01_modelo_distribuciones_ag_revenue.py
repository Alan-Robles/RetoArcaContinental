"""
Anexo B – Modelo matemático, distribuciones y resultados preliminares (Etapa 2)
Reto: Optimización de recomendaciones de precio a nivel portafolio (Arca Continental)

Reproduce las tablas de la Etapa 2:
  - Sección 1: carga de datos y agregación grupo-escenario (misma base que el Anexo A).
  - Sección 2: nivel de competencia entre categorías a partir de las variables VTM.
  - Sección 3: distribución de probabilidad del WPI y del Revenue de portafolios aleatorios
               (exacta por convolución y por muestreo de Monte Carlo) y probabilidad de factibilidad.
  - Sección 4: modelo de programación entera binaria (PuLP + HiGHS): óptimo por WPI objetivo y
               modelo elástico para medir la distancia a la factibilidad.
  - Sección 5: algoritmo genético base (penalización binaria) y algoritmo genético propuesto
               (penalización continua adaptativa + reparación).
  - Sección 6: evaluación por Monte Carlo de las soluciones obtenidas.

Requiere: pandas, numpy, scipy, pulp (con HiGHS: pip install pulp highspy).
Archivos de entrada: data/"Resultados de Optimizacion.csv" y data/"Resumen de Escenarios.csv".

Entrega: Etapa 2 (Anexo B), secciones 2.4, 3.2–3.5, 4.1–4.4 y 5.1–5.4.
Reproduce: Tablas 3, 4, 5, 6, 7, 9, 10, 11, 12 y las cifras de la Sección 5.4 (λC = 1).
Autor: Alan Robles Gracia.
Uso (desde la carpeta Reto/):  python etapa2/01_modelo_distribuciones_ag_revenue.py
"""

import time
import numpy as np
import pandas as pd
import pulp
from scipy import stats

from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]          # carpeta Reto/
DATOS = RAIZ / "data"
RUTA_RESULTADOS = DATOS / "Resultados de Optimizacion.csv"
RUTA_RESUMEN = DATOS / "Resumen de Escenarios.csv"
DELTA = 1.0                      # amplitud de la ventana de WPI (puntos porcentuales)
OBJETIVOS = [0, 1, 2, 3, 4, 5]   # WPI objetivo (%)

# -----------------------------------------------------------------------------
# 1. Carga de datos y agregación grupo-escenario
# -----------------------------------------------------------------------------
df = pd.read_csv(RUTA_RESULTADOS)
vtm = pd.read_csv(RUTA_RESUMEN)

df["rev_base"] = df["precio_base"] * df["volumen_base"]
df["rev_opt"] = df["precio_simulado"] * df["volumen_opt"]
df["delta"] = df["precio_simulado"] / df["precio_base"] - 1
REV_BASE_TOTAL = df.drop_duplicates(["territorio", "categoria", "id_producto"])["rev_base"].sum()
df["contrib_wpi"] = df["delta"] * df["rev_base"] / REV_BASE_TOTAL
df["a"] = df["precio_simulado"] * df["volumen_base"]
df["b"] = df["precio_simulado"] * (df["volumen_opt"] - df["volumen_base"])

esc = (
    df.groupby(["territorio", "categoria", "escenario"])
    .agg(rev=("rev_opt", "sum"), vol=("volumen_opt", "sum"), vs=("value_share_opt", "first"),
         wpi=("contrib_wpi", "sum"), rev_base=("rev_base", "sum"), vol_base=("volumen_base", "sum"),
         vs_base=("value_share_base", "first"), a=("a", "sum"), b=("b", "sum"))
    .reset_index()
    .merge(vtm.drop(columns="id_optimizacion"), on=["territorio", "categoria", "escenario"])
)
esc["wpi"] *= 100                                   # contribución al WPI en puntos porcentuales
esc["rev_mercado"] = esc["rev"] / esc["vs"]
esc["dvol"] = esc["vol"] - esc["vol_base"]
CATS = sorted(c.replace("vtm_", "") for c in vtm.columns if c.startswith("vtm_"))
COLS_VTM = ["vtm_" + c for c in CATS]

GRUPOS = sorted(esc.groupby(["territorio", "categoria"]).groups.keys())
TABLAS = {g: d.reset_index(drop=True) for g, d in esc.groupby(["territorio", "categoria"])}
NG = len(GRUPOS)
N_ESC = np.array([len(TABLAS[g]) for g in GRUPOS])
SMAX = N_ESC.max()


def matriz(col, relleno=np.nan):
    """Matriz NG × SMAX con el valor de `col` por grupo y escenario (relleno fuera de rango)."""
    m = np.full((NG, SMAX), float(relleno))
    for j, g in enumerate(GRUPOS):
        m[j, : N_ESC[j]] = TABLAS[g][col].values
    return m


REV, WPI, VOL, RM = matriz("rev", -1e18), matriz("wpi", 0), matriz("vol", 0), matriz("rev_mercado", 0)
REV_BASE = sum(TABLAS[g].rev_base[0] for g in GRUPOS)
VOL_BASE = sum(TABLAS[g].vol_base[0] for g in GRUPOS)
VS_BASE = REV_BASE / sum(TABLAS[g].rev_base[0] / TABLAS[g].vs_base[0] for g in GRUPOS)
FILAS = np.arange(NG)


def evaluar(x):
    x = np.asarray(x)
    r, v, w = REV[FILAS, x].sum(), VOL[FILAS, x].sum(), WPI[FILAS, x].sum()
    return r, v, r / RM[FILAS, x].sum(), w


print(f"Base: Revenue = {REV_BASE/1e6:,.1f} M | Volume = {VOL_BASE:,.0f} UC | VS = {VS_BASE:.4f}")

# -----------------------------------------------------------------------------
# 2. Nivel de competencia entre categorías (Tabla de competencia)
#    κ_{c,c'} = Σ_s |VTM_{c,s,c'}| / Σ_s |ΔV_{c,s}|   (UC desplazadas hacia c' por UC que cambia en c)
#    ω_{c,c'} = κ_{c,c'} / Σ_{c''} κ_{c,c''}          (ponderación de competencia, suma 1 por fila)
# -----------------------------------------------------------------------------
kappa = pd.DataFrame(0.0, index=CATS, columns=CATS)
for c in CATS:
    sub = esc[esc["categoria"] == c]
    den = sub["dvol"].abs().sum()
    for c2 in CATS:
        kappa.loc[c, c2] = sub["vtm_" + c2].abs().sum() / den if den > 0 else 0.0
omega = kappa.div(kappa.sum(axis=1).replace(0, np.nan), axis=0).fillna(0)


def nivel(w):
    return "Alta" if w >= 0.25 else "Media" if w >= 0.10 else "Baja" if w > 0 else "Nula"


print("\nκ (UC desplazadas por cada 100 UC de cambio):")
print((100 * kappa).round(2).to_string())
print("\nω (ponderación de competencia):")
print(omega.round(3).to_string())
for c in CATS:
    orden = omega.loc[c].sort_values(ascending=False)
    top = [f"{k} ({v:.2f}, {nivel(v)})" for k, v in orden.items() if v > 0][:3]
    print(f"{c}: κ total = {100*kappa.loc[c].sum():.2f} | prioridad: {', '.join(top) or 'sin transferencias'}")

# Precio medio por UC de cada categoría (para valorar las transferencias en MXN)
base_prod = df.drop_duplicates(["territorio", "categoria", "id_producto"])
P_CAT = (base_prod.groupby("categoria")["rev_base"].sum() / base_prod.groupby("categoria")["volumen_base"].sum())
cat_g = [g[1] for g in GRUPOS]
CC = np.zeros((NG, SMAX))       # costo de canibalización ponderado por competencia (MXN)
for j, g in enumerate(GRUPOS):
    t = TABLAS[g]
    CC[j, : N_ESC[j]] = sum(omega.loc[cat_g[j], c2] * P_CAT[c2] * t["vtm_" + c2].abs().values for c2 in CATS)

# -----------------------------------------------------------------------------
# 3. Distribución de probabilidad de portafolios aleatorios
#    Un portafolio aleatorio elige un escenario uniforme en cada grupo. El WPI es suma de 22
#    variables discretas independientes → su distribución exacta es la convolución de las 22.
# -----------------------------------------------------------------------------
PASO = 0.001                                         # resolución de la rejilla (pp)
dist = np.array([1.0])
for j in range(NG):
    k = np.round(WPI[j, : N_ESC[j]] / PASO).astype(int)
    h = np.bincount(k) / N_ESC[j]
    dist = np.convolve(dist, h)
soporte = np.arange(len(dist)) * PASO
mu_ex = (soporte * dist).sum()
sd_ex = np.sqrt(((soporte - mu_ex) ** 2 * dist).sum())
print(f"\nWPI aleatorio (exacto): media = {mu_ex:.3f} %, desv. = {sd_ex:.3f} pp")

N_PORT = 200_000
rng = np.random.default_rng(42)
X = np.column_stack([rng.integers(0, N_ESC[j], N_PORT) for j in range(NG)])
wpi_x = WPI[FILAS, X].sum(axis=1)
rev_x = REV[FILAS, X].sum(axis=1)
vol_x = VOL[FILAS, X].sum(axis=1)
vs_x = rev_x / RM[FILAS, X].sum(axis=1)
print(f"WPI muestral: media = {wpi_x.mean():.3f}, sd = {wpi_x.std():.3f}, asimetría = {stats.skew(wpi_x):.3f}, "
      f"curtosis exceso = {stats.kurtosis(wpi_x):.3f}")
print(f"Revenue muestral: media = {rev_x.mean()/1e6:,.2f} M, sd = {rev_x.std()/1e6:.2f} M, "
      f"asimetría = {stats.skew(rev_x):.3f}, curtosis exceso = {stats.kurtosis(rev_x):.3f}")
print(f"Volume muestral: media = {vol_x.mean():,.0f}, sd = {vol_x.std():,.0f} | VS medio = {vs_x.mean():.4f}")
print(f"Correlación WPI–Revenue = {np.corrcoef(wpi_x, rev_x)[0,1]:.3f} | WPI–Volume = {np.corrcoef(wpi_x, vol_x)[0,1]:.3f}")
sub = rng.choice(N_PORT, 5000, replace=False)
print(f"KS normal (n=5000) WPI p = {stats.kstest((wpi_x[sub]-wpi_x.mean())/wpi_x.std(), 'norm').pvalue:.3f} | "
      f"Revenue p = {stats.kstest((rev_x[sub]-rev_x.mean())/rev_x.std(), 'norm').pvalue:.3f}")

print("\nProbabilidad de factibilidad de un portafolio aleatorio:")
for w in OBJETIVOS + [6, 7]:
    p_ex = dist[(soporte >= w - 1e-9) & (soporte <= w + DELTA + 1e-9)].sum()
    p_n = stats.norm.cdf(w + DELTA, mu_ex, sd_ex) - stats.norm.cdf(w, mu_ex, sd_ex)
    p_mc = ((wpi_x >= w) & (wpi_x <= w + DELTA)).mean()
    fact = (wpi_x >= w) & (wpi_x <= w + DELTA)
    rmed = rev_x[fact].mean() / 1e6 if fact.any() else np.nan
    print(f"W = {w} %: exacta = {p_ex:.3e} | normal = {p_n:.3e} | MC = {p_mc:.3e} | "
          f"log10 combinaciones factibles ≈ {np.log10(p_ex) + np.log10(N_ESC.astype(float)).sum():.1f} | "
          f"Revenue medio factible = {rmed:,.1f} M")

# Histograma del WPI por intervalos de 0.5 pp (para la figura)
bins = np.arange(0, 7.5 + 0.5, 0.5)
hist, _ = np.histogram(wpi_x, bins=bins)
print("Histograma WPI (0.5 pp):", dict(zip([f"{b:.1f}" for b in bins[:-1]], np.round(hist / N_PORT * 100, 2))))

# -----------------------------------------------------------------------------
# 4. Modelo de programación entera binaria
# -----------------------------------------------------------------------------
def resolver_pe(w_obj, objetivo="rev", vol_min=None, vs_min=None, lam_cc=0.0, elastico=False, delta=DELTA):
    """Resuelve el modelo. Con elastico=True minimiza la distancia (pp) a la ventana de WPI."""
    prob = pulp.LpProblem("ensamble", pulp.LpMinimize if elastico else pulp.LpMaximize)
    y = {(j, s): pulp.LpVariable(f"y_{j}_{s}", cat="Binary") for j in range(NG) for s in range(N_ESC[j])}
    expr = lambda M: pulp.lpSum(M[j, s] * y[j, s] for (j, s) in y)
    wpi = expr(WPI)
    if elastico:
        u_m, u_p = pulp.LpVariable("u_menos", 0), pulp.LpVariable("u_mas", 0)
        prob += u_m + u_p
        prob += wpi + u_m >= w_obj
        prob += wpi - u_p <= w_obj + delta
    else:
        f = {"rev": expr(REV), "vol": expr(VOL)}[objetivo]
        prob += f - lam_cc * expr(CC) if lam_cc else f
        prob += wpi >= w_obj
        prob += wpi <= w_obj + delta
    for j in range(NG):
        prob += pulp.lpSum(y[j, s] for s in range(N_ESC[j])) == 1
    if vol_min is not None:
        prob += expr(VOL) >= vol_min
    if vs_min is not None:                              # VS(x) ≥ VS_min  ⇔  R(x) − VS_min·RM(x) ≥ 0
        prob += expr(REV) - vs_min * expr(RM) >= 0
    t0 = time.time()
    # Tolerancia de optimalidad 1e-9: con la de HiGHS por defecto (1e-4) el óptimo de 2 % salía 0.08 M abajo.
    prob.solve(pulp.HiGHS(msg=False, timeLimit=120, gapRel=1e-9))
    t = time.time() - t0
    estado = pulp.LpStatus[prob.status]
    if estado != "Optimal":
        return None, estado, t, None
    x = np.array([next(s for s in range(N_ESC[j]) if y[j, s].value() > 0.5) for j in range(NG)])
    return x, estado, t, pulp.value(prob.objective)


print("\nModelo PE – máximo Revenue por WPI objetivo:")
OPT = {}
for w in OBJETIVOS:
    x, est, t, _ = resolver_pe(w)
    r, v, vs, wp = evaluar(x)
    OPT[w] = x
    print(f"W = {w} %: {est} | R = {r/1e6:,.2f} M ({100*(r/REV_BASE-1):+.2f} %) | V = {v:,.0f} ({100*(v/VOL_BASE-1):+.2f} %) | "
          f"VS = {vs:.4f} | WPI = {wp:.2f} % | t = {t:.2f} s")

print("\nModelo PE – máximo Volume por WPI objetivo:")
for w in OBJETIVOS:
    x, est, t, _ = resolver_pe(w, objetivo="vol")
    r, v, vs, wp = evaluar(x)
    print(f"W = {w} %: R = {r/1e6:,.2f} M | V = {v:,.0f} ({100*(v/VOL_BASE-1):+.2f} %) | VS = {vs:.4f} | WPI = {wp:.2f} %")

print("\nEfecto del término de competencia (λ_C = 1) sobre la solución de máximo Revenue:")
for w in OBJETIVOS:
    x, est, t, _ = resolver_pe(w, lam_cc=1.0)
    r, v, vs, wp = evaluar(x)
    cambios = int((x != OPT[w]).sum())
    print(f"W = {w} %: grupos que cambian = {cambios} | R = {r/1e6:,.2f} M | CC = {CC[FILAS, x].sum()/1e6:.3f} M "
          f"(vs {CC[FILAS, OPT[w]].sum()/1e6:.3f} M)")

print("\nDetección de infactibilidad (modelo elástico, distancia mínima a la ventana en pp):")
casos = [(w, None, DELTA, "solo WPI") for w in [6, 7, 7.5, 8, 9]]
casos += [(w, VOL_BASE * 0.99, DELTA, "pérdida de volumen ≤ 1 %") for w in [3, 4, 5]]
casos += [(w, VOL_BASE * 0.995, 0.25, "pérdida de volumen ≤ 0.5 %, δ = 0.25") for w in [2, 3]]
for w, vmin, d, nombre in casos:
    x, est, t, dist_pp = resolver_pe(w, vol_min=vmin, elastico=True, delta=d)
    wp = evaluar(x)[3] if x is not None else np.nan
    print(f"W = {w} % [{nombre}]: distancia = {dist_pp:.3f} pp | WPI más cercano = {wp:.2f} % | "
          f"{'factible' if dist_pp < 1e-6 else 'INFACTIBLE'}")

# -----------------------------------------------------------------------------
# 5. Algoritmos genéticos
# -----------------------------------------------------------------------------
ORDEN = [np.argsort(WPI[j, : N_ESC[j]]) for j in range(NG)]          # escenarios ordenados por WPI
RANGO = [np.empty(N_ESC[j], int) for j in range(NG)]
for j in range(NG):
    RANGO[j][ORDEN[j]] = np.arange(N_ESC[j])


def distancia(w, w_obj, delta=DELTA):
    return np.maximum(0, w_obj - w) + np.maximum(0, w - w_obj - delta)


def reparar(x, w_obj, delta=DELTA, max_pasos=40):
    """Reparación voraz: cambia el escenario que acerca el WPI a la ventana con menor pérdida de Revenue."""
    x = x.copy()
    for _ in range(max_pasos):
        w = WPI[FILAS, x].sum()
        d = distancia(w, w_obj, delta)
        if d <= 0:
            return x
        objetivo = w_obj + delta / 2                   # se apunta al centro de la ventana
        mejor, mejor_val = None, -np.inf
        for j in range(NG):
            n = N_ESC[j]
            dw = WPI[j, :n] - WPI[j, x[j]]
            nueva_d = distancia(w + dw, w_obj, delta)
            mejora = d - nueva_d
            dr = REV[j, :n] - REV[j, x[j]]
            val = np.where(mejora > 1e-9, dr / REV_BASE * 100 + 50 * mejora - 1e-3 * np.abs(w + dw - objetivo), -np.inf)
            s = int(np.argmax(val))
            if val[s] > mejor_val:
                mejor, mejor_val = (j, s), val[s]
        if mejor is None:
            return x
        x[mejor[0]] = mejor[1]
    return x


def ag(w_obj, variante="propuesto", pob=100, gen=300, semilla=0, p_rep=0.3):
    rng = np.random.default_rng(semilla)
    P = np.column_stack([rng.integers(0, N_ESC[j], pob) for j in range(NG)])
    mu, hist_fact = 1.0, []                            # coeficiente de penalización adaptativo
    t0 = time.time()

    def aptitud(P):
        r = REV[FILAS, P].sum(axis=1)
        d = distancia(WPI[FILAS, P].sum(axis=1), w_obj)
        if variante == "base":
            return np.where(d > 0, r - 1e12, r), d    # penalización binaria
        return r - mu * d * REV_BASE / 100 * 10, d    # penalización continua proporcional a la distancia

    fit, d = aptitud(P)
    for k in range(gen):
        nuevos = np.empty_like(P)
        elite = np.argsort(-fit, kind="stable")[:2]   # orden estable: empates reproducibles
        nuevos[:2] = P[elite]
        for i in range(2, pob):
            a = rng.choice(pob, 3); b = rng.choice(pob, 3)          # torneo de tamaño 3
            p1, p2 = P[a[np.argmax(fit[a])]], P[b[np.argmax(fit[b])]]
            hijo = np.where(rng.random(NG) < 0.5, p1, p2)          # cruza uniforme
            for j in np.where(rng.random(NG) < 1 / NG)[0]:         # mutación
                if variante == "propuesto" and rng.random() < 0.7:  # vecindad en el orden de WPI
                    r_ = np.clip(RANGO[j][hijo[j]] + rng.integers(-3, 4), 0, N_ESC[j] - 1)
                    hijo[j] = ORDEN[j][r_]
                else:
                    hijo[j] = rng.integers(0, N_ESC[j])
            if variante == "propuesto" and rng.random() < p_rep:
                hijo = reparar(hijo, w_obj)
            nuevos[i] = hijo
        P = nuevos
        fit, d = aptitud(P)
        if variante == "propuesto":                    # ajuste dinámico de la penalización
            hist_fact.append(d[np.argmax(fit)] <= 0)
            if len(hist_fact) >= 10:
                ult = hist_fact[-10:]
                mu = mu * 1.5 if not any(ult) else mu / 1.2 if all(ult) else mu
                mu = float(np.clip(mu, 0.1, 1e3))
    factibles = np.where(d <= 0)[0]
    if len(factibles) == 0:
        return None, time.time() - t0
    mejor = factibles[np.argmax(REV[FILAS, P[factibles]].sum(axis=1))]
    x = P[mejor]
    if variante == "propuesto":                        # búsqueda local final (primer mejor, 1 cambio)
        x = busqueda_local(x, w_obj)
    return x, time.time() - t0


def busqueda_local(x, w_obj, delta=DELTA):
    x = x.copy()
    mejora = True
    while mejora:
        mejora = False
        w = WPI[FILAS, x].sum()
        for j in range(NG):
            n = N_ESC[j]
            nw = w + WPI[j, :n] - WPI[j, x[j]]
            ok = distancia(nw, w_obj, delta) <= 0
            dr = np.where(ok, REV[j, :n] - REV[j, x[j]], -np.inf)
            s = int(np.argmax(dr))
            if dr[s] > 1e-6:
                x[j] = s
                w = WPI[FILAS, x].sum()
                mejora = True
    return x


N_CORRIDAS = 10
print(f"\nAlgoritmos genéticos ({N_CORRIDAS} corridas por objetivo, población 100, 300 generaciones):")
RES = []
for w in OBJETIVOS:
    r_opt = evaluar(OPT[w])[0]
    for variante in ["base", "propuesto"]:
        revs, tiempos, n_fact = [], [], 0
        for sem in range(N_CORRIDAS):
            x, t = ag(w, variante, semilla=sem)
            tiempos.append(t)
            if x is not None:
                n_fact += 1
                revs.append(evaluar(x)[0])
        revs = np.array(revs)
        gap = 100 * (r_opt - revs) / r_opt if len(revs) else np.array([np.nan])
        RES.append((w, variante, n_fact, revs, gap, np.mean(tiempos)))
        print(f"W = {w} % | {variante:<9} | factibles = {n_fact}/{N_CORRIDAS} | "
              f"R medio = {revs.mean()/1e6 if len(revs) else np.nan:,.2f} M | mejor = {revs.max()/1e6 if len(revs) else np.nan:,.2f} M | "
              f"brecha media = {np.nanmean(gap):.3f} % | brecha máx = {np.nanmax(gap):.3f} % | t medio = {np.mean(tiempos):.1f} s")

print("\nPrueba de Mann-Whitney (Revenue propuesto > base), por objetivo:")
for w in OBJETIVOS:
    rb = [r for (ww, v, _, r, _, _) in RES if ww == w and v == "base"][0]
    rp = [r for (ww, v, _, r, _, _) in RES if ww == w and v == "propuesto"][0]
    if len(rb) and len(rp):
        p = stats.mannwhitneyu(rp, rb, alternative="greater").pvalue
        print(f"W = {w} %: p = {p:.4f}")
    else:
        print(f"W = {w} %: no comparable (base sin corridas factibles)")

# -----------------------------------------------------------------------------
# 6. Evaluación por Monte Carlo de las soluciones óptimas (λ_g ~ N(1, 0.30), 10,000 réplicas)
# -----------------------------------------------------------------------------
A, B = matriz("a", 0), matriz("b", 0)
DV = matriz("dvol", 0)
VB = np.array([TABLAS[g].vol_base[0] for g in GRUPOS])
rng = np.random.default_rng(1)
LAM = rng.normal(1.0, 0.30, size=(10_000, NG))         # números aleatorios comunes para todas
print("\nMonte Carlo sobre las soluciones óptimas de Revenue:")
for w in OBJETIVOS:
    x = OPT[w]
    rev = (A[FILAS, x] + LAM * B[FILAS, x]).sum(axis=1)
    vol = (VB + LAM * DV[FILAS, x]).sum(axis=1)
    p5 = np.percentile(rev, 5)
    semi = 1.96 * rev.std(ddof=1) / np.sqrt(len(rev))
    print(f"W = {w} %: E[R] = {rev.mean()/1e6:,.2f} M ± {semi/1e6:.3f} | sd = {rev.std()/1e6:.2f} M | P5 = {p5/1e6:,.1f} M | "
          f"E[V] = {vol.mean():,.0f} | P(R < base) = {(rev < REV_BASE).mean():.4f}")

print("\nVectores óptimos (orden fijo de GRUPOS):")
for w in OBJETIVOS:
    esc_ids = [int(TABLAS[g].escenario[i]) for g, i in zip(GRUPOS, OPT[w])]
    print(f"W = {w} %: {esc_ids}")
