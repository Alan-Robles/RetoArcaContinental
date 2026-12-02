# Entregable web: Optimizador de precios por escenario

Página de una sola vista con back end en funciones de Python de Vercel.

```
app/
  vercel.json              configuración de la función (60 s, 1 GB) y encabezado noindex
  requirements.txt         numpy, highspy, cryptography (lo que instala Vercel)
  api/calcular.py          función POST /api/calcular: info, optimizar, evaluar, comparar, riesgo
  api/_motor.py            modelos: exacto (HiGHS), Dinkelbach, elástico, compromiso, máx. P5, AG base/propuesto, Monte Carlo
  api/_datos.enc           tabla grupo-escenario (6,535 filas, sin productos) cifrada con Fernet
  public/                  front estático: index.html, styles.css, app.js, frentes.json (frentes de Pareto precalculados)
  scripts/preparar_datos.py  regenera _datos.enc y frentes.json desde data/ (local)
  servidor_local.py        servidor de desarrollo: sirve public/ y la misma función
```

## Datos y privacidad

Los CSV del socio formador no se suben. `scripts/preparar_datos.py` los agrega a nivel grupo-escenario y cifra el
resultado; la clave queda en `app/.clave_datos` (ignorado por git). Sin la clave, `_datos.enc` no se puede leer.
En Vercel la clave se carga como variable de entorno `DATA_KEY`.

## Correr en local

```bash
pip install -r app/requirements.txt pandas
python app/scripts/preparar_datos.py      # solo si cambian los datos
python app/servidor_local.py 8000         # http://127.0.0.1:8000
```

## Deploy en Vercel

1. En vercel.com → Add New → Project → importar `Alan-Robles/RetoArcaContinental`.
2. Root Directory: `app`. Framework Preset: Other. Sin comando de build.
3. Environment Variables: `DATA_KEY` = contenido de `app/.clave_datos`.
4. Deploy. Cada push a `main` vuelve a desplegar.
