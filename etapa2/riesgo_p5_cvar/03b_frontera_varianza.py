"""
Criterios adversos al riesgo: percentil 5 y CVaR (Etapa 2, Sección 3.6).
Paso 2 de 4 (opcional). Frontera ε-restricción: max μ(y) s.a. σ²(y) ≤ V0 para un WPI objetivo.
Uso: python etapa2/riesgo_p5_cvar/03b_frontera_varianza.py W   (W = 0..5; con W = 3 no termina en tiempo razonable)
(antes opt1.py)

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
import numpy as np, pandas as pd, json, time, sys
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse
from scipy.stats import norm
sc=pd.read_pickle("sc.pkl"); n=len(sc)
g=sc.g.values; w=sc.w.values; R=sc.R.values; b=sc.b.values
var=0.09*b**2   # varianza por escenario (lambda~N(1,0.30))
Aeq=sparse.csr_matrix((np.ones(n),(g,np.arange(n))),shape=(22,n))
z5=norm.ppf(0.95); k_cvar=norm.pdf(z5)/0.05
def solve(obj,Wo,V0=None,delta=1.0,tl=45):
    cons=[LinearConstraint(Aeq,1,1),LinearConstraint(w.reshape(1,-1),Wo,Wo+delta)]
    if V0 is not None: cons.append(LinearConstraint(var.reshape(1,-1),-np.inf,V0))
    r=milp(-obj,constraints=cons,integrality=np.ones(n),bounds=Bounds(0,1),options={"time_limit":tl,"mip_rel_gap":1e-9})
    return None if r.x is None else np.round(r.x).astype(int)
def stats(y):
    mu=R@y; V=var@y; s=np.sqrt(V)
    return dict(mu=mu/1e6,sd=s/1e6,p5=(mu-z5*s)/1e6,cvar=(mu-k_cvar*s)/1e6,wpi=float(w@y),vol=float(sc.vol.values@y))
out={}; sols={}
for Wo in [int(sys.argv[1])]:
    t=time.time()
    y0=solve(R,Wo); s0=stats(y0)
    ymv=solve(-var,Wo)                          # mínima varianza
    if ymv is None:                             # sin solución en el límite de tiempo (p. ej. W = 5)
        ymv=solve(-var,Wo,tl=600)
    if ymv is None: sys.exit(f"W={Wo}: el modelo de mínima varianza no encontró solución")
    smv=stats(ymv)
    # frontera: max mu s.t. V<=V0
    V0s=np.linspace(var@ymv,var@y0,31)[1:-1]
    cand=[(s0,y0),(smv,ymv)]
    for V0 in V0s:
        y=solve(R,Wo,V0); 
        if y is not None: cand.append((stats(y),y))
    best=max(cand,key=lambda c:c[0]["p5"])
    # refinar alrededor del mejor
    Vb=(best[1]*var).sum(); step=(var@y0-var@ymv)/30
    for V0 in np.linspace(max(var@ymv,Vb-step),min(var@y0,Vb+step),15):
        y=solve(R,Wo,V0)
        if y is not None:
            cand.append((stats(y),y))
    best=max(cand,key=lambda c:c[0]["p5"])
    bestc=max(cand,key=lambda c:c[0]["cvar"])
    out[Wo]=dict(esp=s0,p5=best[0],cvar=bestc[0],minvar=smv,
        cambia_p5=int((best[1]!=y0).reshape(-1)[:].sum()//2), 
        grupos_dif_p5=int(sum(1 for gi in range(22) if (best[1]*(g==gi)).argmax()!=(y0*(g==gi)).argmax())),
        grupos_dif_cvar=int(sum(1 for gi in range(22) if (bestc[1]*(g==gi)).argmax()!=(y0*(g==gi)).argmax())),
        same=bool((best[1]==bestc[1]).all()), nfront=len(cand))
    sols[Wo]=dict(esp=y0.tolist(),p5=best[1].tolist(),cvar=bestc[1].tolist())
    print(Wo,"%.0fs"%(time.time()-t)); 
    for k in("esp","p5","cvar","minvar"): print("  ",k,{a:round(v,3) for a,v in out[Wo][k].items()})
    print("   grupos dif p5",out[Wo]["grupos_dif_p5"],"cvar",out[Wo]["grupos_dif_cvar"],"misma sol",out[Wo]["same"])
json.dump(out,open(f"out_{Wo}.json","w")); json.dump(sols,open(f"sols_{Wo}.json","w"))
