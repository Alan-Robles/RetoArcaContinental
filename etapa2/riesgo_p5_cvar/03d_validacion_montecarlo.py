"""
Criterios adversos al riesgo: percentil 5 y CVaR (Etapa 2, Sección 3.6).
Paso 4 de 4. Junta candidatos de 03b/03c, elige la mejor solución por criterio y la valida con
Monte Carlo (10,000 réplicas, λ ~ N(1, 0.30), semilla 1, números aleatorios comunes). Escribe final.csv.
(antes final.py)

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
import numpy as np, pandas as pd, json
from scipy.stats import norm
sc=pd.read_pickle("sc.pkl"); g=sc.g.values; w=sc.w.values; R=sc.R.values; b=sc.b.values; a=R-b; vol=sc.vol.values
var=0.09*b**2; z5=norm.ppf(.95); kc=norm.pdf(z5)/.05
BASE=1490.0997  # Revenue base (M MXN)
def st(y): mu=R@y/1e6; s=np.sqrt(var@y)/1e6; return mu,s,mu-z5*s,mu-kc*s
rows=[];sel={}
for W in range(6):
    pool={"esp":[],"p5":[],"cvar":[]}
    for f in (f"sols_{W}.json",f"solsL_{W}.json"):
        import os
        if not os.path.exists(f): continue
        S=json.load(open(f))[str(W)]
        for k,y in S.items(): pool[k].append(np.array(y))
    y_esp=pool["esp"][0]
    allc=[y for v in pool.values() for y in v]
    y_p5=max(allc,key=lambda y:st(y)[2]); y_cv=max(allc,key=lambda y:st(y)[3])
    sel[W]=dict(esp=y_esp,p5=y_p5,cvar=y_cv)
    for k,y in sel[W].items():
        idx=np.where(y)[0]; idx=idx[np.argsort(g[idx])]
        lam=np.random.default_rng(1).normal(1,.3,size=(10000,22)); tot=(a[idx]+lam*b[idx]).sum(1)/1e6
        p5=np.percentile(tot,5); mu,s,_,_=st(y)
        d=sum(1 for gi in range(22) if y[g==gi].argmax()!=y_esp[g==gi].argmax())
        rows.append(dict(W=W,crit=k,mu=tot.mean(),sd=tot.std(ddof=1),p5=p5,cvar=tot[tot<=p5].mean(),worst=tot.min(),
            p_lt_base=(tot<BASE).mean(),wpi=w@y,vol=vol@y/1e6,grupos_dif=d,mu_an=mu,p5_an=st(y)[2],cvar_an=st(y)[3]))
df=pd.DataFrame(rows); df.to_csv("final.csv",index=False); pd.set_option("display.width",250)
print(df.round(3).to_string(index=False))
json.dump({str(W):{k:v.tolist() for k,v in d.items()} for W,d in sel.items()},open("sel.json","w"))
