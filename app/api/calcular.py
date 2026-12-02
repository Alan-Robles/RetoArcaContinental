"""
Entregable web - función serverless de Vercel (POST /api/calcular).

Cuerpo JSON con "accion":
  * "info"       -> valores base, grupos y rango alcanzable del WPI
  * "optimizar"  -> recomendación para un WPI objetivo: modelo exacto (Revenue, Volume, Value Share
                    por Dinkelbach, compromiso Revenue-Volume o máximo P5), restricciones opcionales,
                    diagnóstico elástico si no hay solución, detalle por grupo y riesgo
  * "comparar"   -> AG base vs AG propuesto vs modelo exacto (Revenue) con curvas de convergencia
  * "evaluar"    -> indicadores y detalle de un vector dado (p. ej. un punto del frente de Pareto)
  * "riesgo"     -> Monte Carlo de la demanda de una o dos soluciones (números aleatorios comunes)
"""
import json
import sys
import time
import traceback
from http.server import BaseHTTPRequestHandler
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import numpy as np  # noqa: E402

import _motor as m  # noqa: E402


def _num(p, k, defecto, lo, hi):
    v = p.get(k, defecto)
    v = defecto if v is None else float(v)
    return min(max(v, lo), hi)


def info(p):
    D = m.datos()
    wmin = float(sum(np.nanmin(D.M["w"][j]) for j in range(D.G)))
    wmax = float(sum(np.nanmax(D.M["w"][j]) for j in range(D.G)))
    return dict(base=dict(R=D.base["R"] / 1e6, V=D.base["V"], VS=D.base["VS"]),
                grupos=[dict(territorio=t, categoria=c, n_esc=int(n)) for t, c, n in zip(D.terr, D.cat, D.ns)],
                n_escenarios=int(D.n), wpi_min=wmin, wpi_max=wmax,
                log10_combinaciones=float(np.log10(D.ns.astype(float)).sum()))


def optimizar(p):
    D = m.datos()
    W = _num(p, "wpi", 3.0, -5, 15)
    delta = _num(p, "delta", 1.0, 0.05, 5)
    obj = p.get("objetivo", "R")
    lamC = _num(p, "lamC", 0.0, 0, 50)
    perdida = p.get("perdida_vol")
    perdida = None if perdida in (None, "") else _num(p, "perdida_vol", 1.0, 0, 50)
    filas = m.filas_restricciones(D, perdida, bool(p.get("vs_min_base")))
    t0 = time.time()
    if obj == "R":
        x, _, st = m.resolver(D, D.flat["R"] - lamC * D.flat["CC"], W, delta, filas); it = 1
    elif obj == "V":
        x, _, st = m.resolver(D, D.flat["V"], W, delta, filas); it = 1
    elif obj == "VS":
        x, st, it = m.dinkelbach(D, W, delta, filas, lamC)
    elif obj == "equilibrio":
        x, st, it = m.compromiso_rv(D, W, delta, filas, _num(p, "peso_r", 0.5, 0, 1), lamC)
    elif obj == "P5":
        x, st, it = m.max_p5(D, W, delta, filas)
    else:
        raise ValueError("objetivo desconocido")
    out = dict(wpi_obj=W, delta=delta, objetivo=obj, estado=st, modelos_resueltos=it)
    if x is None:
        xe, (um, up), _ = m.resolver(D, None, W, delta, filas, elastico=True)
        e = m.indicadores(D, xe, W, delta)
        out.update(factible=False, tiempo=time.time() - t0,
                   diagnostico=dict(distancia=um + up, falta=um, sobra=up, wpi_cercano=e["WPI"],
                                    wpi_sugerido=(np.floor((W - um) * 100) / 100 if um > 0 else np.ceil((W + up) * 100) / 100),
                                    por_volumen=perdida is not None, por_vs=bool(p.get("vs_min_base"))))
        return out
    out.update(factible=True, tiempo=time.time() - t0, indicadores=m.indicadores(D, x, W, delta),
               vector=D.a_ids(x), detalle=m.detalle(D, x))
    # referencia: máximo Revenue sin restricciones extra en la misma ventana
    xr, _, _ = m.resolver(D, D.flat["R"], W, delta)
    if xr is not None:
        out["ref_max_R"] = m.indicadores(D, xr, W, delta)
        out["ref_vector"] = D.a_ids(xr)
    return out


def evaluar(p):
    """Indicadores y detalle de un vector de escenarios dado (ids originales)."""
    D = m.datos()
    W = _num(p, "wpi", 0.0, -5, 15)
    delta = _num(p, "delta", 1.0, 0.05, 5)
    x = D.de_ids(p.get("vector") or [])
    if len(x) != D.G:
        raise ValueError(f"el vector debe tener {D.G} escenarios")
    out = dict(wpi_obj=W, delta=delta, objetivo=p.get("objetivo", "pareto"), estado="Evaluado",
               modelos_resueltos=0, factible=True, tiempo=0.0,
               indicadores=m.indicadores(D, x, W, delta), vector=D.a_ids(x), detalle=m.detalle(D, x))
    xr, _, _ = m.resolver(D, D.flat["R"], W, delta)
    if xr is not None:
        out["ref_max_R"] = m.indicadores(D, xr, W, delta)
        out["ref_vector"] = D.a_ids(xr)
    return out


def comparar(p):
    D = m.datos()
    W = _num(p, "wpi", 0.0, -5, 15)
    delta = _num(p, "delta", 1.0, 0.05, 5)
    corridas = int(_num(p, "corridas", 3, 1, 5))
    gen = int(_num(p, "generaciones", 300, 20, 300))
    t0 = time.time()
    xo, _, st = m.resolver(D, D.flat["R"], W, delta)
    t_exacto = time.time() - t0
    exacto = None if xo is None else dict(R=m.indicadores(D, xo, W, delta)["R"], tiempo=t_exacto,
                                          vector=D.a_ids(xo))
    res = {}
    for var in ("base", "propuesto"):
        filas = []
        for s in range(corridas):
            x, t, curva = m.ag(D, W, delta, var, gen=gen, semilla=s)
            r = None if x is None else m.indicadores(D, x, W, delta)
            filas.append(dict(semilla=s, factible=x is not None, tiempo=t,
                              R=None if r is None else r["R"],
                              brecha_pct=None if (r is None or exacto is None) else 100 * (exacto["R"] - r["R"]) / exacto["R"],
                              WPI=None if r is None else r["WPI"],
                              vector=None if x is None else D.a_ids(x),
                              curva=curva))
        res[var] = filas
    return dict(wpi_obj=W, delta=delta, corridas=corridas, generaciones=gen, exacto=exacto, ag=res,
                base=dict(R=D.base["R"] / 1e6))


def riesgo(p):
    D = m.datos()
    sigma = _num(p, "sigma", 0.30, 0.0, 1.0)
    N = int(_num(p, "N", 10000, 1000, 20000))
    sols = p.get("vectores") or []
    if not 1 <= len(sols) <= 3:
        raise ValueError("se esperan de 1 a 3 vectores")
    sims = [m.montecarlo(D, D.de_ids(v), N, sigma) for v in sols]
    todasR = np.concatenate([s[0] for s in sims]) / 1e6
    todasS = np.concatenate([s[2] for s in sims])
    loR, hiR = float(todasR.min()), float(todasR.max())
    loS, hiS = float(todasS.min()), float(todasS.max())
    salida = []
    for Rk, Vk, Sk in sims:
        salida.append(dict(
            R=m.resumen_mc(Rk / 1e6, D.base["R"] / 1e6), V=m.resumen_mc(Vk, D.base["V"]),
            VS=m.resumen_mc(Sk, D.base["VS"]),
            hist_R=m.histograma(Rk / 1e6, loR, hiR), hist_VS=m.histograma(Sk, loS, hiS)))
    return dict(sigma=sigma, N=N, soluciones=salida,
                base=dict(R=D.base["R"] / 1e6, V=D.base["V"], VS=D.base["VS"]))


ACCIONES = dict(info=info, optimizar=optimizar, evaluar=evaluar, comparar=comparar, riesgo=riesgo)


def atender(cuerpo: bytes):
    try:
        p = json.loads(cuerpo or b"{}")
        f = ACCIONES.get(p.get("accion"))
        if f is None:
            return 400, dict(error="accion desconocida")
        return 200, f(p)
    except ValueError as e:
        return 400, dict(error=str(e))
    except Exception as e:  # noqa: BLE001
        traceback.print_exc()
        return 500, dict(error=f"{type(e).__name__}: {e}")


class handler(BaseHTTPRequestHandler):
    def _responder(self, codigo, datos):
        cuerpo = json.dumps(datos, allow_nan=False, default=float).encode()
        self.send_response(codigo)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Cache-Control", "no-store")
        self.end_headers()
        self.wfile.write(cuerpo)

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        self._responder(*atender(self.rfile.read(n)))

    def do_GET(self):
        self._responder(*atender(b'{"accion":"info"}'))
