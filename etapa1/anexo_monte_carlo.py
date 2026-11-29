"""
Anexo – Simulación de Monte Carlo (Sección 10)
Reto: Optimización de recomendaciones de precio a nivel portafolio (Arca Continental)

Reproduce las Tablas 15, 16 y 17 del documento:
  - Tabla 15: evaluación por Monte Carlo de tres soluciones bajo incertidumbre en la respuesta de volumen.
  - Tabla 16: búsqueda aleatoria sobre el espacio de decisiones (muestreo de vectores x).
  - Tabla 17: convergencia del estimador y número de réplicas necesario.

Requiere: pandas, numpy. Archivo de entrada: "Resultados de Optimizacion.csv" en la misma carpeta.

Entrega: Etapa 1, Sección 10 (Simulación de Monte Carlo) — Tablas 15, 16 y 17 del reporte de la Etapa 1.
Autor: Alan Robles Gracia.
Origen: AnexoMonteCarlo.ipynb (convertido a script sin cambios de lógica; solo la ruta de datos).
Uso (desde la carpeta Reto/):  python etapa1/anexo_monte_carlo.py
"""

import numpy as np
import pandas as pd
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[1]          # carpeta Reto/
DATOS = RAIZ / "data"

RUTA_RESULTADOS = DATOS / "Resultados de Optimizacion.csv"

# -----------------------------------------------------------------------------
# 1. Carga de datos y cálculo de variables derivadas a nivel producto
# -----------------------------------------------------------------------------
df = pd.read_csv(RUTA_RESULTADOS)

df["rev_base"] = df["precio_base"] * df["volumen_base"]          # Revenue base del producto
df["rev_opt"] = df["precio_simulado"] * df["volumen_opt"]        # Revenue estimado en el escenario
df["delta"] = df["precio_simulado"] / df["precio_base"] - 1      # Incremento relativo de precio

# Peso del WPI: participación del producto en el Revenue base del portafolio.
# Se usa drop_duplicates porque el Revenue base se repite en cada escenario del grupo.
REV_BASE_TOTAL = (
    df.drop_duplicates(["territorio", "categoria", "id_producto"])["rev_base"].sum()
)
df["contrib_wpi"] = df["delta"] * df["rev_base"] / REV_BASE_TOTAL

# Términos para la simulación: Revenue = Σ P_sim·Q_base + λ·Σ P_sim·(Q_opt − Q_base)
df["a"] = df["precio_simulado"] * df["volumen_base"]
df["b"] = df["precio_simulado"] * (df["volumen_opt"] - df["volumen_base"])

# -----------------------------------------------------------------------------
# 2. Agregación a nivel grupo-escenario (una fila por escenario)
# -----------------------------------------------------------------------------
esc = (
    df.groupby(["territorio", "categoria", "escenario"])
    .agg(
        rev=("rev_opt", "sum"),
        vol=("volumen_opt", "sum"),
        vs=("value_share_opt", "first"),   # Value Share: un solo valor por escenario
        wpi=("contrib_wpi", "sum"),
        rev_base=("rev_base", "sum"),
        vol_base=("volumen_base", "sum"),
        vs_base=("value_share_base", "first"),
        a=("a", "sum"),
        b=("b", "sum"),
    )
    .reset_index()
)
esc["rev_mercado"] = esc["rev"] / esc["vs"]        # Revenue de mercado ≈ Revenue / Value Share
esc["dvol"] = esc["vol"] - esc["vol_base"]         # Cambio de volumen del escenario

# Orden fijo de los 22 grupos (define la posición de cada elemento del vector x)
GRUPOS = sorted(esc.groupby(["territorio", "categoria"]).groups.keys())
TABLAS = {g: d.reset_index(drop=True) for g, d in esc.groupby(["territorio", "categoria"])}


def evaluar(x):
    """Indicadores deterministas de un vector x (índice de escenario por grupo)."""
    filas = [TABLAS[g].iloc[i] for g, i in zip(GRUPOS, x)]
    revenue = sum(f.rev for f in filas)
    volume = sum(f.vol for f in filas)
    value_share = revenue / sum(f.rev_mercado for f in filas)
    wpi = 100 * sum(f.wpi for f in filas)
    return revenue, volume, value_share, wpi


# Valores base del portafolio
REV_BASE = sum(TABLAS[g].rev_base[0] for g in GRUPOS)
VOL_BASE = sum(TABLAS[g].vol_base[0] for g in GRUPOS)
VS_BASE = REV_BASE / sum(TABLAS[g].rev_base[0] / TABLAS[g].vs_base[0] for g in GRUPOS)
print(f"Base: Revenue = {REV_BASE/1e6:,.1f} M MXN | Volume = {VOL_BASE:,.0f} UC | Value Share = {VS_BASE:.4f}")

# Soluciones de referencia: mejor escenario de cada grupo por separado (Tabla 8)
SOLUCIONES = {
    "Máximo Revenue": [int(TABLAS[g]["rev"].idxmax()) for g in GRUPOS],
    "Máximo Value Share": [int(TABLAS[g]["vs"].idxmax()) for g in GRUPOS],
    "Máximo Volume": [int(TABLAS[g]["vol"].idxmax()) for g in GRUPOS],
}

# -----------------------------------------------------------------------------
# 3. Monte Carlo sobre la incertidumbre (Tabla 15)
#    Supuesto ilustrativo: la respuesta de volumen de cada grupo se escala por
#    λ_g ~ N(1, 0.30), independiente entre grupos.
#      Q_sim = Q_base + λ_g · (Q_opt − Q_base)
# -----------------------------------------------------------------------------
SIGMA_LAMBDA = 0.30


def simular(x, n, semilla, sigma=SIGMA_LAMBDA):
    """Devuelve n réplicas de Revenue y Volume para la solución x."""
    rng = np.random.default_rng(semilla)
    lam = rng.normal(1.0, sigma, size=(n, len(GRUPOS)))   # una columna por grupo
    revenue = np.zeros(n)
    volume = np.zeros(n)
    for j, (g, i) in enumerate(zip(GRUPOS, x)):
        f = TABLAS[g].iloc[i]
        revenue += f.a + lam[:, j] * f.b
        volume += f.vol_base + lam[:, j] * f.dvol
    return revenue, volume


N_REPLICAS = 10_000
print("\nTabla 15. Evaluación por Monte Carlo (10,000 réplicas)")
for nombre, x in SOLUCIONES.items():
    rev_det, _, _, wpi = evaluar(x)
    rev, vol = simular(x, N_REPLICAS, semilla=1)
    p5, p95 = np.percentile(rev, [5, 95])
    print(
        f"{nombre:<20} det = {rev_det/1e6:,.2f} | E[R] = {rev.mean()/1e6:,.2f} | "
        f"sd = {rev.std()/1e6:.2f} | P5–P95 = {p5/1e6:,.1f}–{p95/1e6:,.1f} | "
        f"E[V] = {vol.mean():,.0f} | sd V = {vol.std():,.0f} | WPI = {wpi:.2f} %"
    )

# -----------------------------------------------------------------------------
# 4. Búsqueda aleatoria sobre el espacio de decisiones (Tabla 16)
#    Esto NO es evaluación de incertidumbre: se muestrean vectores x al azar.
# -----------------------------------------------------------------------------
N_VECTORES = 200_000
rng = np.random.default_rng(42)
wpi_x = np.zeros(N_VECTORES)
rev_x = np.zeros(N_VECTORES)
for g in GRUPOS:
    idx = rng.integers(0, len(TABLAS[g]), N_VECTORES)   # escenario al azar en el grupo g
    wpi_x += 100 * TABLAS[g]["wpi"].values[idx]
    rev_x += TABLAS[g]["rev"].values[idx]

print(f"\nTabla 16. Búsqueda aleatoria ({N_VECTORES:,} vectores)")
print(f"WPI de los vectores: media = {wpi_x.mean():.2f} %, min = {wpi_x.min():.2f} %, max = {wpi_x.max():.2f} %")
for objetivo in range(6):
    factible = (wpi_x >= objetivo) & (wpi_x <= objetivo + 1)   # ventana [W, W+1]
    mejor = rev_x[factible].max() / 1e6 if factible.any() else float("nan")
    print(f"WPI {objetivo} %: factibles = {factible.mean()*100:.4f} % ({factible.sum()} vectores) | "
          f"mejor Revenue = {mejor:,.1f} M MXN")

# -----------------------------------------------------------------------------
# 5. Convergencia y número de réplicas (Tabla 17)
#    IC 95 %: media ± 1.96 · s / √N      ;      N ≥ (1.96 · s / ε)²
# -----------------------------------------------------------------------------
x_rev = SOLUCIONES["Máximo Revenue"]
print("\nTabla 17. Convergencia del estimador (Máximo Revenue)")
for n in [10, 100, 1_000, 10_000, 100_000]:
    rev, _ = simular(x_rev, n, semilla=7)
    semiamplitud = 1.96 * rev.std(ddof=1) / np.sqrt(n)
    print(f"N = {n:>7,}: E[R] = {rev.mean()/1e6:,.2f} M | semiamplitud IC95 = {semiamplitud/1e6:.3f} M")

rev_piloto, _ = simular(x_rev, 100_000, semilla=3)
s = rev_piloto.std(ddof=1)
print(f"\nDesviación estándar estimada: {s/1e6:.2f} M MXN")
for eps in [1e6, 0.5e6, 0.1e6]:
    n_min = int(np.ceil((1.96 * s / eps) ** 2))
    print(f"Precisión ±{eps/1e6:.1f} M MXN → N mínimo = {n_min:,}")
