"""
Entregable web - preparación de datos (se corre en local, no en Vercel).

1. Agrega los CSV del socio formador (data/) a nivel grupo-escenario con el mismo cálculo de
   etapa2/vsmo.py (Revenue, Volume, Value Share, Revenue de mercado, contribución al WPI,
   a = Revenue a volumen base, b = respuesta de Revenue, costo de canibalización CC).
2. Guarda la tabla (6,535 filas, sin productos) como .npz y la CIFRA con Fernet (AES-128 + HMAC):
   app/api/_datos.enc. Sin la clave el archivo no se puede leer, por eso sí se versiona.
3. La clave se guarda en app/.clave_datos (NO se versiona). Se carga en Vercel como la variable
   de entorno DATA_KEY.
4. Exporta los frentes de Pareto precalculados (resultados/etapa2/value_share_multiobjetivo/
   B_frente_wpi*.csv, ya públicos en el repo) a app/public/frentes.json con ids originales.

Uso:  python app/scripts/preparar_datos.py
"""
import io
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
from cryptography.fernet import Fernet

RAIZ = Path(__file__).resolve().parents[2]
APP = RAIZ / "app"
sys.path.insert(0, str(RAIZ / "etapa2"))
import vsmo  # noqa: E402

D = vsmo.cargar(str(RAIZ / "data" / "Resultados de Optimizacion.csv"),
                str(RAIZ / "data" / "Resumen de Escenarios.csv"))

# vsmo ordena los escenarios de cada grupo por w; aquí se guardan en el orden original
# (id de escenario), que es el que usa el algoritmo genético del script 01.
cols = {k: [] for k in ["g", "esc", "R", "V", "VS", "RM", "w", "a", "b", "CC"]}
for g in range(D.G):
    o = np.argsort(D.esc_ids[g], kind="stable")
    cols["g"].append(np.full(len(o), g))
    cols["esc"].append(np.asarray(D.esc_ids[g])[o])
    for k in ["R", "V", "VS", "RM", "w", "a", "b", "CC"]:
        cols[k].append(np.asarray(getattr(D, k)[g])[o])
arr = {k: np.concatenate(v) for k, v in cols.items()}
arr["g"] = arr["g"].astype(np.int16)
arr["esc"] = arr["esc"].astype(np.int32)
arr["terr"] = np.array([t for t, _ in D.grupos])
arr["cat"] = np.array([c for _, c in D.grupos])
arr["Rb"], arr["Vb"], arr["VSb"] = D.Rbase_g, D.Vbase_g, D.VSbase_g

buf = io.BytesIO()
np.savez_compressed(buf, **arr)

ruta_clave = APP / ".clave_datos"
if ruta_clave.exists():
    clave = ruta_clave.read_bytes().strip()
else:
    clave = Fernet.generate_key()
    ruta_clave.write_bytes(clave)
(APP / "api" / "_datos.enc").write_bytes(Fernet(clave).encrypt(buf.getvalue()))
print(f"Tabla cifrada: {len(arr['R'])} filas, {D.G} grupos -> app/api/_datos.enc")
print(f"Clave en {ruta_clave} (no se versiona; cárgala en Vercel como DATA_KEY)")

# ---- frentes de Pareto precalculados (WPI objetivo 0..5) ----
carpeta = RAIZ / "resultados" / "etapa2" / "value_share_multiobjetivo"
frentes = {}
for W in range(6):
    f = pd.read_csv(carpeta / f"B_frente_wpi{W}.csv")
    # se conservan hasta 600 puntos por WPI (extremos + submuestra uniforme ordenada por Revenue)
    f = f.sort_values("R", kind="stable").reset_index(drop=True)
    keep = set(np.linspace(0, len(f) - 1, min(600, len(f))).round().astype(int))
    keep |= {int(f.V.idxmax()), int(f.VS.idxmax()), int(f.R.idxmax())}
    f = f.loc[sorted(keep)]
    ids = [json.loads(v) for v in f.vector]      # ya vienen como ids originales de escenario
    frentes[str(W)] = dict(R=np.round(f.R / 1e6, 4).tolist(), V=np.round(f.V, 0).tolist(),
                           VS=np.round(f.VS, 6).tolist(), WPI=np.round(f.WPI, 4).tolist(), vector=ids)
base = dict(R=D.base["R"] / 1e6, V=D.base["V"], VS=D.base["VS"])
(APP / "public" / "frentes.json").write_text(json.dumps(dict(base=base, frentes=frentes),
                                                        separators=(",", ":")))
print("Frentes:", {k: len(v["R"]) for k, v in frentes.items()}, "-> app/public/frentes.json")
