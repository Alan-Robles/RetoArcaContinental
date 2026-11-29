"""
Criterios adversos al riesgo: percentil 5 y CVaR (Etapa 2, Sección 3.6).
Paso 3 de 4. Barrido lagrangiano max μ(y) − θ σ²(y) (70 valores de θ) y refinamiento θ = k/(2σ).
Uso: python etapa2/riesgo_p5_cvar/03c_barrido_lagrangiano.py W   (W = 0..5)
(antes lag.py)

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
import numpy as np, pandas as pd, json, sys, os, time
from scipy.optimize import milp, LinearConstraint, Bounds
from scipy import sparse
from scipy.stats import norm
Wo=int(sys.argv[1])
sc=pd.read_pickle("sc.pkl"); n=len(sc); g=sc.g.values; w=sc.w.values; R=sc.R.values; b=sc.b.values
var=0.09*b**2; vol=sc.vol.values
Aeq=sparse.csr_matrix((np.ones(n),(g,np.arange(n))),shape=(22,n))
z5=norm.ppf(0.95); kc=norm.pdf(z5)/0.05
M=1e6
def solve(c,tl=30):
    r=milp(-c,constraints=[LinearConstraint(Aeq,1,1),LinearConstraint(w.reshape(1,-1),Wo,Wo+1.0)],integrality=np.ones(n),bounds=Bounds(0,1),options={"time_limit":tl,"mip_rel_gap":1e-8})
    return None if r.x is None else np.round(r.x).astype(int)
def st(y):
    mu=R@y/M; s=np.sqrt(var@y)/M
    return dict(mu=mu,sd=s,p5=mu-z5*s,cvar=mu-kc*s,wpi=float(w@y),vol=float(vol@y))
cands={}
def add(y):
    if y is None: return
    cands[tuple(np.where(y)[0])]=y
# candidatos previos
for f in (f"sols_{Wo}.json",):
    if os.path.exists(f):
        for y in json.load(open(f))[str(Wo)].values(): add(np.array(y))
y0=solve(R); add(y0); s0=st(y0)
# Lagrange: max mu - theta*V  (unidades M)  theta desde z/(2 sd_esp) hacia arriba
th0=kc/(2*max(s0["sd"],1e-6))
for f in np.geomspace(0.3,60,70):
    th=th0*f
    add(solve(R/M-th*var/M**2))   # mismo escalamiento: mu[M] - th*V[M^2]*... ver abajo
# refinamiento por punto fijo sobre la mejor
def best(key): return max(cands.values(),key=lambda y:st(y)[key])
for key,k in (("p5",z5),("cvar",kc)):
    y=best(key)
    for _ in range(12):
        s=st(y)["sd"]; th=k/(2*max(s,1e-9)); 
        yn=solve(R/M-th*var/M**2); add(yn)
        if yn is None or (yn==y).all(): break
        y=yn if st(yn)[key]>st(y)[key] else y
yp,yc=best("p5"),best("cvar")
dg=lambda y:int(sum(1 for gi in range(22) if y[g==gi].argmax()!=y0[g==gi].argmax()))
out=dict(esp=s0,p5=st(yp),cvar=st(yc),grupos_dif_p5=dg(yp),grupos_dif_cvar=dg(yc),same=bool((yp==yc).all()),n=len(cands))
json.dump({str(Wo):out},open(f"outL_{Wo}.json","w")); json.dump({str(Wo):dict(esp=y0.tolist(),p5=yp.tolist(),cvar=yc.tolist())},open(f"solsL_{Wo}.json","w"))
print(Wo,{k:{a:round(v,3) for a,v in out[k].items()} for k in("esp","p5","cvar")},out["grupos_dif_p5"],out["same"],len(cands),flush=True)
