"""
Etapa 3 – Escalabilidad por factor (complemento de 03_experimentacion.py, Sección 7.2 del reporte).

Mide por separado el efecto de cada factor de tamaño sobre el modelo exacto y el AG propuesto (W = 3 %):
  F1. Número de escenarios: se conserva una fracción (10, 25, 50, 75 y 100 %) de los escenarios de cada grupo
      de I3, elegida al azar (siempre se incluye el escenario 0, sin cambio de precio).
  F2. Número de territorios: se agregan territorios uno a uno (TERR_A, TERR_A–B, …, TERR_A–F).
  F3. Número de categorías: se agregan categorías una a una (CAT_A, CAT_A–B, …, CAT_A–J).
  F4. Número de productos: tiempo de la agregación producto → grupo-escenario al replicar los SKU 1 a 20 veces
      (los productos no entran al modelo; solo afectan esa etapa previa).
Reutiliza las funciones de 03_experimentacion.py (se extraen con ast para no ejecutar todo el script).
Salida: resultados/etapa3/E7_escalabilidad_factores.csv
Uso (desde la carpeta Reto/):  python etapa3/04_escalabilidad_factores.py
"""
import ast
import time
from pathlib import Path

import numpy as np
import pandas as pd

RAIZ = Path(__file__).resolve().parents[1]
SRC = (RAIZ / "etapa3" / "03_experimentacion.py").read_text(encoding="utf-8")
arbol = ast.parse(SRC)
NS = {}
exec("import time\nimport numpy as np\nimport pandas as pd\nimport highspy\nfrom scipy import stats\n"
     "DELTA = 1.0\nPOB, GEN = 100, 300\n", NS)
for n in arbol.body:
    if isinstance(n, (ast.ClassDef, ast.FunctionDef)) and n.name in (
            "Instancia", "resolver", "distancia", "reparar", "busqueda_local", "ag"):
        exec(compile(ast.Module([n], []), "03", "exec"), NS)
Instancia, resolver, ag = NS["Instancia"], NS["resolver"], NS["ag"]

df = pd.read_csv(RAIZ / "data" / "Resultados de Optimizacion.csv")
vtm = pd.read_csv(RAIZ / "data" / "Resumen de Escenarios.csv")


def agregar(d):
    d = d.copy()
    d["rev_base"] = d.precio_base * d.volumen_base
    d["rev_opt"] = d.precio_simulado * d.volumen_opt
    d["a"] = d.precio_simulado * d.volumen_base
    d["cambia"] = (d.precio_simulado - d.precio_base).abs() > 1e-9
    tot = d.drop_duplicates(["territorio", "categoria", "id_producto"]).rev_base.sum()
    d["wpi"] = 100 * (d.precio_simulado / d.precio_base - 1) * d.rev_base / tot
    esc = (d.groupby(["territorio", "categoria", "escenario"])
             .agg(rev=("rev_opt", "sum"), vol=("volumen_opt", "sum"), wpi=("wpi", "sum"),
                  rev_base=("rev_base", "sum"), vol_base=("volumen_base", "sum"), a=("a", "sum"),
                  n_cambia=("cambia", "sum")).reset_index())
    esc["b"] = esc.rev - esc.a
    esc["dvol"] = esc.vol - esc.vol_base
    return esc


def instancia(d, nombre, frac=1.0, semilla=0):
    esc = agregar(d)
    rng = np.random.default_rng(semilla)
    tablas = {}
    for g, t in esc.groupby(["territorio", "categoria"]):
        t = t.sort_values("escenario").reset_index(drop=True)
        if frac < 1:
            k = max(2, int(round(frac * len(t))))
            otros = rng.choice(np.arange(1, len(t)), size=min(k - 1, len(t) - 1), replace=False)
            t = t.iloc[np.sort(np.r_[0, otros])].reset_index(drop=True)
        tablas[g] = t
    tablas = {g: tablas[g] for g in sorted(tablas)}
    return Instancia(nombre, tablas, nombre)


def medir(I, factor, nivel, W=3, corridas=5):
    r = resolver(I, W)
    fila = dict(factor=factor, nivel=nivel, grupos=I.NG, escenarios=I.n, wpi_max=I.wmax,
                estado=r["estado"], t_exacto=r["tiempo"], R_opt=r["R"])
    if r["x"] is None:
        fila.update(t_ag=np.nan, gap_ag=np.nan, fact_ag=np.nan)
        return fila
    res = [ag(I, W, "propuesto", semilla=s) for s in range(corridas)]
    gaps = [100 * (r["R"] - I.evaluar(x)[0]) / r["R"] for x, _, _ in res if x is not None]
    fila.update(t_ag=np.mean([t for _, t, _ in res]), gap_ag=np.mean(gaps) if gaps else np.nan,
                fact_ag=100 * len(gaps) / corridas)
    return fila


filas = []
for frac in [0.10, 0.25, 0.50, 0.75, 1.00]:
    filas.append(medir(instancia(df, "frac", frac), "Escenarios por grupo", f"{100*frac:.0f} %"))
terrs = sorted(df.territorio.unique())
for k in range(1, len(terrs) + 1):
    filas.append(medir(instancia(df[df.territorio.isin(terrs[:k])], "terr"), "Territorios", f"{k}"))
cats = sorted(df.categoria.unique())
for k in range(1, len(cats) + 1):
    sub = df[df.categoria.isin(cats[:k])]
    filas.append(medir(instancia(sub, "cat"), "Categorías", f"{k}"))
for k in [1, 5, 10, 20]:
    rep = pd.concat([df.assign(id_producto=df.id_producto + f"_{c}") for c in range(k)], ignore_index=True)
    t0 = time.perf_counter()
    agregar(rep)
    filas.append(dict(factor="Productos (réplicas de cada SKU)", nivel=f"{k}×", grupos=22, escenarios=6535,
                      filas_datos=len(rep), t_agregacion=time.perf_counter() - t0))

E7 = pd.DataFrame(filas)
E7.to_csv(RAIZ / "resultados" / "etapa3" / "E7_escalabilidad_factores.csv", index=False)
pd.set_option("display.width", 200)
print(E7.round(4).to_string(index=False))
