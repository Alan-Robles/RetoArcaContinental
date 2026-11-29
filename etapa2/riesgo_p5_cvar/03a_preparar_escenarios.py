"""
Criterios adversos al riesgo: percentil 5 y CVaR (Etapa 2, Sección 3.6).
Paso 1 de 4. Agrega los datos a nivel grupo-escenario (g, w, R, b, vol) y guarda sc.pkl.
(antes prep.py)

Reproduce: Tabla 7b del reporte de la Etapa 2 (y las cifras del texto de la Sección 3.6).
Fórmulas: P5 = μ − 1.645 σ ; CVaR5% = μ − 2.063 σ ; σ² = 0.30² Σ b² y.
Autor: Landon Treviño.
Orden: 03a → 03c W (W = 0..5) → [03b W opcional] → 03d. Salidas en resultados/etapa2/riesgo_p5_cvar/.
"""
import os
from pathlib import Path
RAIZ = Path(__file__).resolve().parents[2]          # carpeta Reto/
DATOS = RAIZ / "data"
SALIDA = RAIZ / "resultados" / "etapa2" / "riesgo_p5_cvar"   # sc.pkl, *.json y final.csv
SALIDA.mkdir(parents=True, exist_ok=True); os.chdir(SALIDA)
import pandas as pd, numpy as np
r=pd.read_csv(DATOS / "Resultados de Optimizacion.csv")
G=["territorio","categoria"]
r["rev_base"]=r.precio_base*r.volumen_base
r["rev_opt"]=r.precio_simulado*r.volumen_opt
r["b"]=r.precio_simulado*(r.volumen_opt-r.volumen_base)
base=r.drop_duplicates(G+["id_producto"]); TOT=base.rev_base.sum()
r["wc"]=100*(r.precio_simulado/r.precio_base-1)*r.rev_base/TOT
sc=r.groupby(G+["escenario"]).agg(w=("wc","sum"),R=("rev_opt","sum"),b=("b","sum"),vol=("volumen_opt","sum")).reset_index()
sc["g"]=sc.groupby(G).ngroup()
sc.to_pickle("sc.pkl"); print(len(sc),sc.g.nunique(),TOT)
