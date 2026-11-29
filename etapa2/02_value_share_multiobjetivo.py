"""
Experimentos de la Etapa 2: Value Share y multiobjetivo (antes experimentos.py).

Entrega: Etapa 2, secciones 3.3 (muestra ampliada), 3.5 (Value Share bajo incertidumbre),
4.5, 5.5 y 5.6.
Reproduce: Tablas 6a, 7a, 13, 14, 15, 16, 17, 18 y 19, y Figuras 1, 2 y 3
(archivos A1–A5, S1–S2, B1–B4 y fig_*.png).
Autor: Ignacio Kume Kiyota.
Usa el módulo vsmo.py (misma carpeta).

Uso (desde la carpeta Reto/):
    python etapa2/02_value_share_multiobjetivo.py            # corrida completa (~1 h)
    python etapa2/02_value_share_multiobjetivo.py --rapido   # 3 semillas, 100 generaciones
También acepta las rutas explícitas: RESULTS.csv SUMMARY.csv SALIDA/ [--rapido]
Por defecto lee data/ y escribe en resultados/etapa2/value_share_multiobjetivo/.
"""
import sys, os, json, time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from scipy.stats import mannwhitneyu, kstest

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from vsmo import *

WPIS = [0, 1, 2, 3, 4, 5]


def fila_sol(D, x, wobj, delta=1.0, extra=None):
    e = evaluar(D, x)
    r = dict(WPI_obj=wobj, WPI=e["WPI"][0], Revenue_M=e["R"][0] / 1e6,
             dR_pct=100 * (e["R"][0] / D.base["R"] - 1), Volume=e["V"][0],
             dV_pct=100 * (e["V"][0] / D.base["V"] - 1), ValueShare=e["VS"][0],
             dVS_pb=1e4 * (e["VS"][0] - D.base["VS"]), CC_M=e["CC"][0] / 1e6,
             cumple=bool(distancia(e["WPI"][0], wobj, delta) <= 1e-9),
             vector=json.dumps(vector_escenarios(D, x)))
    if extra:
        r.update(extra)
    return r


def main(res, summ, out, rapido=False):
    os.makedirs(out, exist_ok=True)
    seeds = 3 if rapido else 10
    gens = 100 if rapido else 300
    nmo = 2 if rapido else 5
    grid = 4 if rapido else 6
    nsamp = 400_000 if rapido else 2_000_000
    log = open(os.path.join(out, "log.txt"), "w")
    def p(*a):
        s = " ".join(str(x) for x in a); print(s, flush=True); log.write(s + "\n"); log.flush()

    D = cargar(res, summ)
    p("Grupos:", D.G, "escenarios:", int(D.ns.sum()), "base:", D.base)
    pd.DataFrame([dict(territorio=t, categoria=c, n_esc=n) for (t, c), n in zip(D.grupos, D.ns)]) \
      .to_csv(os.path.join(out, "orden_grupos.csv"), index_label="g")
    if D.omega is not None:
        D.omega.round(4).to_csv(os.path.join(out, "omega_competencia.csv"))
    mip = MIP(D)
    # Sin límite de tiempo efectivo: con tlim=30 el frente dependía de la velocidad de la computadora.
    mip_eps = MIP(D, gap=1e-6, tlim=3600)

    # ------------------------------------------------------------------ A1
    p("\n== A1. Maximo Value Share exacto (Dinkelbach) ==")
    A1, solVS, solR, solV, dink = [], {}, {}, {}, []
    for W in WPIS:
        xR, *_ = mip.max_lineal("R", W); solR[W] = xR
        xV, *_ = mip.max_lineal("V", W); solV[W] = xV
        t0 = time.time()
        xS, q, hist = mip.dinkelbach(W, x0=xR)
        tt = time.time() - t0
        solVS[W] = xS
        for h in hist:
            dink.append(dict(WPI_obj=W, **h))
        A1.append(fila_sol(D, xS, W, extra=dict(iter_dinkelbach=len(hist), tiempo_s=tt)))
        p(A1[-1])
    pd.DataFrame(A1).to_csv(os.path.join(out, "A1_max_value_share.csv"), index=False)
    pd.DataFrame(dink).to_csv(os.path.join(out, "A1_iteraciones_dinkelbach.csv"), index=False)

    # Variante con competencia (lambda_C = 1)
    A1c = []
    for W in WPIS:
        xS, q, hist = mip.dinkelbach(W, lamC=1.0, x0=solR[W])
        e0, e1 = evaluar(D, solVS[W]), evaluar(D, xS)
        A1c.append(fila_sol(D, xS, W, extra=dict(
            grupos_cambiados=int((xS != solVS[W]).sum()),
            CC_sin_comp_M=e0["CC"][0] / 1e6)))
    pd.DataFrame(A1c).to_csv(os.path.join(out, "A1c_value_share_con_competencia.csv"), index=False)
    p(pd.DataFrame(A1c)[["WPI_obj", "ValueShare", "CC_M", "CC_sin_comp_M", "grupos_cambiados"]])

    # ------------------------------------------------------------------ A2
    p("\n== A2. Comparacion de indicadores: max R vs max V vs max VS ==")
    A2 = []
    for W in WPIS:
        for nom, x in [("Max Revenue", solR[W]), ("Max Volume", solV[W]), ("Max Value Share", solVS[W])]:
            A2.append(fila_sol(D, x, W, extra=dict(criterio=nom)))
    pd.DataFrame(A2).to_csv(os.path.join(out, "A2_comparacion_criterios.csv"), index=False)

    # ------------------------------------------------------------------ A3 curva VS*(WPI)
    p("\n== A3. Curva de Value Share maximo vs WPI (ventana 0.25) ==")
    A3 = []
    for W in np.arange(0, 7.01, 0.25):
        xR, vR, st, _ = mip.max_lineal("R", W, 0.25)
        if xR is None:
            continue
        xS, q, _ = mip.dinkelbach(W, 0.25, x0=xR)
        xV, *_ = mip.max_lineal("V", W, 0.25)
        A3.append(dict(WPI_obj=W, R_max_M=vR / 1e6, V_max=evaluar(D, xV)["V"][0], VS_max=q,
                       VS_en_maxR=evaluar(D, xR)["VS"][0]))
    A3 = pd.DataFrame(A3); A3.to_csv(os.path.join(out, "A3_curva_wpi.csv"), index=False)
    fig, ax = plt.subplots(1, 3, figsize=(13, 3.6))
    ax[0].plot(A3.WPI_obj, A3.R_max_M, "o-", color="#2a6fdb"); ax[0].set_title("Revenue máximo (millones MXN)")
    ax[1].plot(A3.WPI_obj, A3.V_max / 1e6, "o-", color="#e07b39"); ax[1].set_title("Volume máximo (millones UC)")
    ax[2].plot(A3.WPI_obj, A3.VS_max, "o-", color="#2c9c6a", label="máx. Value Share")
    ax[2].plot(A3.WPI_obj, A3.VS_en_maxR, "s--", color="#888", label="Value Share en máx. Revenue")
    ax[2].axhline(D.base["VS"], ls=":", color="k", label="base"); ax[2].legend(fontsize=8)
    ax[2].set_title("Value Share global")
    for a in ax:
        a.set_xlabel("WPI objetivo (%), ventana de 0.25 pp"); a.grid(alpha=.3)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_A3_curvas_wpi.png"), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ A4 Value Share como restriccion
    p("\n== A4. Max Revenue sujeto a Value Share >= base ==")
    A4 = []
    for W in WPIS:
        fila = mip.fila_vs_min(D.base["VS"])
        x, v, st, dt = mip.resolver(mip.cat("R"), W, 1.0, [fila])
        if x is None:
            xe, Dst, st2, _ = mip.resolver(np.zeros(mip.n), W, 1.0, [fila], elastico=True)
            A4.append(dict(WPI_obj=W, factible=False, distancia_pp=Dst,
                           WPI_mas_cercano=evaluar(D, xe)["WPI"][0] if xe is not None else np.nan))
        else:
            A4.append(dict(factible=True, distancia_pp=0.0, **fila_sol(D, x, W),
                           costo_R_vs_maxR_M=(evaluar(D, solR[W])["R"][0] - v) / 1e6))
        p(A4[-1])
    pd.DataFrame(A4).to_csv(os.path.join(out, "A4_revenue_con_vs_minimo.csv"), index=False)

    # ------------------------------------------------------------------ A5 metaheuristica VS
    p("\n== A5. AG base (penalizacion binaria) vs AG propuesto para Value Share ==")
    A5, A5r = [], []
    for W in WPIS:
        vsopt = evaluar(D, solVS[W])["VS"][0]
        for alg, binaria in [("Base", True), ("Propuesto", False)]:
            vals, tiempos = [], []
            for s in range(seeds):
                x, t = ag_mono(D, W, "VS", binaria=binaria, semilla=s, gens=gens)
                tiempos.append(t)
                vs = evaluar(D, x)["VS"][0] if x is not None else np.nan
                vals.append(vs)
                A5r.append(dict(WPI_obj=W, algoritmo=alg, semilla=s, VS=vs, tiempo=t))
            v = np.array(vals); ok = ~np.isnan(v)
            gap = 100 * (vsopt - v[ok]) / vsopt
            A5.append(dict(WPI_obj=W, algoritmo=alg, factibles=f"{ok.sum()}/{seeds}",
                           VS_media=v[ok].mean() if ok.any() else np.nan,
                           brecha_media_pct=gap.mean() if ok.any() else np.nan,
                           brecha_max_pct=gap.max() if ok.any() else np.nan,
                           brecha_media_pb=1e4 * (vsopt - v[ok]).mean() if ok.any() else np.nan,
                           tiempo_medio_s=np.mean(tiempos)))
            p(A5[-1])
    A5 = pd.DataFrame(A5); A5r = pd.DataFrame(A5r)
    pv = []
    for W in WPIS:
        a = A5r[(A5r.WPI_obj == W) & (A5r.algoritmo == "Base")].VS.dropna()
        b = A5r[(A5r.WPI_obj == W) & (A5r.algoritmo == "Propuesto")].VS.dropna()
        pv.append(mannwhitneyu(b, a, alternative="greater").pvalue if len(a) and len(b) else np.nan)
    A5["mann_whitney_p"] = [pv[WPIS.index(w)] if alg == "Base" else np.nan for w, alg in zip(A5.WPI_obj, A5.algoritmo)]
    A5.to_csv(os.path.join(out, "A5_ag_value_share.csv"), index=False)
    A5r.to_csv(os.path.join(out, "A5_ag_value_share_corridas.csv"), index=False)

    # ------------------------------------------------------------------ S1 simulacion de portafolios
    p("\n== S1. Distribucion de Value Share en portafolios aleatorios ==")
    smp = muestreo_aleatorio(D, nsamp)
    S1 = []
    for W in WPIS:
        f = smp[(smp.WPI >= W) & (smp.WPI <= W + 1)]
        S1.append(dict(WPI_obj=W, n_factibles=len(f), P_factible=len(f) / len(smp),
                       VS_media=f.VS.mean(), VS_sd=f.VS.std(), VS_p5=f.VS.quantile(.05),
                       VS_p95=f.VS.quantile(.95), VS_max_muestra=f.VS.max(),
                       VS_optimo=evaluar(D, solVS[W])["VS"][0],
                       P_VS_mayor_base=(f.VS >= D.base["VS"]).mean() if len(f) else np.nan,
                       KS_normal_p=kstest((f.VS - f.VS.mean()) / f.VS.std(), "norm").pvalue if len(f) > 20 else np.nan))
        p(S1[-1])
    S1 = pd.DataFrame(S1); S1.to_csv(os.path.join(out, "S1_value_share_aleatorio.csv"), index=False)
    infe = smp[~((smp.WPI >= 0) & (smp.WPI <= 6))]
    p("correlaciones:", smp[["WPI", "R", "V", "VS", "CC"]].corr().round(3).to_dict())
    smp[["WPI", "R", "V", "VS", "CC"]].corr().round(3).to_csv(os.path.join(out, "S1_correlaciones.csv"))
    fig, ax = plt.subplots(1, 2, figsize=(12, 4))
    ax[0].hexbin(smp.WPI, smp.VS, gridsize=60, cmap="Greens", bins="log")
    for W in WPIS:
        ax[0].plot(evaluar(D, solVS[W])["WPI"], evaluar(D, solVS[W])["VS"], "r*", ms=10)
    ax[0].axhline(D.base["VS"], ls=":", color="k")
    ax[0].set_xlabel("WPI (%)"); ax[0].set_ylabel("Value Share global")
    ax[0].set_title(f"{len(smp):,} portafolios aleatorios (★ = óptimo Dinkelbach)")
    for W in [1, 2, 3]:
        f = smp[(smp.WPI >= W) & (smp.WPI <= W + 1)]
        ax[1].hist(f.VS, bins=80, density=True, alpha=.5, label=f"WPI obj. {W} %")
    ax[1].axvline(D.base["VS"], ls=":", color="k", label="base")
    ax[1].set_xlabel("Value Share global"); ax[1].set_title("Value Share de portafolios factibles"); ax[1].legend()
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_S1_value_share_aleatorio.png"), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ B multiobjetivo
    p("\n== B1-B2. Frente exacto (epsilon-restriccion) vs NSGA-II ==")
    B1, B2, B3, frentes = [], [], [], {}
    for W in WPIS:
        S, FS, te = frente_epsilon(mip_eps, W, nV=grid, nS=grid)
        resultados = []
        for s in range(nmo):
            A, FA, ta = nsga2(D, W, gens=gens, semilla=s, pop=200)
            resultados.append((A, FA, ta))
        FAll = np.vstack([FS] + [r[1] for r in resultados])
        ideal, nadir = FAll.max(0), FAll.min(0)
        hv_ex = hipervolumen_3d(normalizar(FS, ideal, nadir))
        for s, (A, FA, ta) in enumerate(resultados):
            # puntos de NSGA-II dominados por algun punto exacto (Pareto-optimo)
            domex = ((FS[None, :, :] >= FA[:, None, :]).all(-1) & (FS[None, :, :] > FA[:, None, :]).any(-1)).any(1)
            # brecha exacta: para una muestra de puntos de NSGA-II, max R s.a. V >= V_i, VS >= VS_i
            brechas = []
            if s == 0:
                rs = np.random.default_rng(0)
                for i in rs.choice(len(FA), min(15, len(FA)), replace=False):
                    _, rmax, st, _ = mip_eps.resolver(mip_eps.cat("R"), W, 1.0,
                                                      [mip_eps.fila_min("V", FA[i, 1] * (1 - 1e-12)),
                                                       mip_eps.fila_vs_min(FA[i, 2] - 1e-12)])
                    if rmax is not None:
                        brechas.append(100 * max(rmax - FA[i, 0], 0) / rmax)
            B2.append(dict(
                pct_dominados_por_exacto=100 * domex.mean(),
                brecha_R_media_pct=np.mean(brechas) if brechas else np.nan,
                brecha_R_max_pct=np.max(brechas) if brechas else np.nan,WPI_obj=W, semilla=s, n_puntos=len(A), tiempo_s=ta,
                           HV=hipervolumen_3d(normalizar(FA, ideal, nadir)), HV_exacto=hv_ex,
                           IGD=igd(normalizar(FS, ideal, nadir), normalizar(FA, ideal, nadir)),
                           cobertura_exacto_pct=100 * np.mean([
                               ((FA >= f * (1 - 1e-7)).all(1)).any() for f in FS])))
        p(pd.DataFrame(B2[-nmo:])[["WPI_obj", "n_puntos", "HV", "HV_exacto", "IGD", "tiempo_s"]].mean().to_dict())
        # union de frentes -> no dominados
        XU = np.vstack([S] + [r[0] for r in resultados]); FU = np.vstack([FS] + [r[1] for r in resultados])
        XU, iu = np.unique(XU, axis=0, return_index=True); FU = FU[iu]
        nd = no_dominados(FU); XU, FU = XU[nd], FU[nd]
        frentes[W] = (XU, FU, FS)
        B1.append(dict(WPI_obj=W, puntos_exacto=len(S), tiempo_exacto_s=te, puntos_union=len(XU)))
        pd.DataFrame(np.column_stack([FU, evaluar(D, XU)["WPI"]]), columns=["R", "V", "VS", "WPI"]) \
          .assign(vector=[json.dumps(vector_escenarios(D, x)) for x in XU]) \
          .to_csv(os.path.join(out, f"B_frente_wpi{W}.csv"), index=False)
        # soluciones de compromiso
        for nom, pw in [("Equilibrado (1/3,1/3,1/3)", (1/3, 1/3, 1/3)),
                        ("Revenue prioritario (0.5,0.25,0.25)", (.5, .25, .25)),
                        ("Mercado prioritario (0.2,0.4,0.4)", (.2, .4, .4))]:
            k = compromiso(FU, pw)
            B3.append(fila_sol(D, XU[k], W, extra=dict(pesos=nom)))
        p(B3[-3:])
    pd.DataFrame(B1).to_csv(os.path.join(out, "B1_frente_exacto.csv"), index=False)
    B2 = pd.DataFrame(B2); B2.to_csv(os.path.join(out, "B2_nsga2_corridas.csv"), index=False)
    B2.groupby("WPI_obj").agg(n_puntos=("n_puntos", "mean"), HV=("HV", "mean"), HV_sd=("HV", "std"),
                              HV_exacto=("HV_exacto", "first"), IGD=("IGD", "mean"),
                              cobertura_pct=("cobertura_exacto_pct", "mean"),
                              pct_dominados_por_exacto=("pct_dominados_por_exacto", "mean"),
                              brecha_R_media_pct=("brecha_R_media_pct", "first"),
                              brecha_R_max_pct=("brecha_R_max_pct", "first"), tiempo_s=("tiempo_s", "mean")) \
      .to_csv(os.path.join(out, "B2_nsga2_resumen.csv"))
    B3 = pd.DataFrame(B3); B3.to_csv(os.path.join(out, "B3_compromiso.csv"), index=False)

    fig, axs = plt.subplots(2, 3, figsize=(14, 8))
    for ax, W in zip(axs.ravel(), WPIS):
        XU, FU, FS = frentes[W]
        sc = ax.scatter(FU[:, 1] / 1e6, FU[:, 0] / 1e6, c=FU[:, 2], cmap="viridis", s=14)
        ax.scatter(FS[:, 1] / 1e6, FS[:, 0] / 1e6, facecolors="none", edgecolors="r", s=40, lw=.8, label="ε-restricción")
        c = B3[(B3.WPI_obj == W) & B3.pesos.str.startswith("Equilibrado")].iloc[0]
        ax.plot(c.Volume / 1e6, c.Revenue_M, "k*", ms=14, label="compromiso")
        ax.set_title(f"WPI objetivo {W} %"); ax.set_xlabel("Volume (millones UC)"); ax.set_ylabel("Revenue (millones MXN)")
        plt.colorbar(sc, ax=ax, label="Value Share"); ax.grid(alpha=.3)
    axs[0, 0].legend(fontsize=8)
    fig.tight_layout(); fig.savefig(os.path.join(out, "fig_B_frentes.png"), dpi=160); plt.close(fig)

    # ------------------------------------------------------------------ B4 Monte Carlo
    p("\n== B4. Monte Carlo de la demanda ==")
    B4 = []
    rng = np.random.default_rng(1)
    lam = rng.normal(1.0, 0.30, (10_000, D.G))      # numeros aleatorios comunes
    for W in WPIS:
        c = B3[(B3.WPI_obj == W) & B3.pesos.str.startswith("Equilibrado")].iloc[0]
        xc = np.array([list(D.esc_ids[g]).index(e) for g, e in enumerate(json.loads(c.vector))])
        for nom, x in [("Max Revenue", solR[W]), ("Max Value Share", solVS[W]), ("Compromiso equilibrado", xc)]:
            sim = montecarlo_demanda(D, x, lam=lam)
            B4.append(dict(WPI_obj=W, solucion=nom, **resumen_mc(sim, D.base)))
    B4 = pd.DataFrame(B4); B4.to_csv(os.path.join(out, "B4_montecarlo.csv"), index=False)
    p(B4.round(5).to_string())

    # ------------------------------------------------------------------ S2 dominancia de portafolios aleatorios
    p("\n== S2. Portafolios aleatorios factibles dominados por el frente ==")
    S2 = []
    for W in WPIS:
        f = smp[(smp.WPI >= W) & (smp.WPI <= W + 1)]
        if len(f) == 0:
            S2.append(dict(WPI_obj=W, n=0)); continue
        F = f[["R", "V", "VS"]].values[:20000]
        FU = frentes[W][1]
        dom = np.zeros(len(F), bool)
        for i in range(0, len(F), 2000):
            B = F[i:i + 2000]
            dom[i:i + 2000] = ((FU[None, :, :] >= B[:, None, :]).all(-1) & (FU[None, :, :] > B[:, None, :]).any(-1)).any(1)
        S2.append(dict(WPI_obj=W, n=len(F), pct_dominados=100 * dom.mean()))
    pd.DataFrame(S2).to_csv(os.path.join(out, "S2_dominancia_aleatorios.csv"), index=False)
    p(S2)
    p("FIN")


if __name__ == "__main__":
    RAIZ = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
    args = [a for a in sys.argv[1:] if not a.startswith("--")]
    if len(args) < 3:
        args = [os.path.join(RAIZ, "data", "Resultados de Optimizacion.csv"),
                os.path.join(RAIZ, "data", "Resumen de Escenarios.csv"),
                os.path.join(RAIZ, "resultados", "etapa2", "value_share_multiobjetivo")]
    main(args[0], args[1], args[2], "--rapido" in sys.argv)
