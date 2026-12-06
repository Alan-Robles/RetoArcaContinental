# Reto Arca Continental - Optimización de recomendaciones de precio a nivel portafolio

Optimización Estocástica (MA2004B), Tecnológico de Monterrey.
Equipo: Ignacio Kume Kiyota, Alan Robles Gracia, Pablo Alonso Robles Nava, Landon Treviño.
Profesores: Fernando Elizalde y Rafael Muñoz.

## El problema

Hay 22 grupos territorio-categoría con 6,535 escenarios de precio en total. Una recomendación elige
**exactamente un escenario por grupo** (mochila de elección múltiple) y debe cumplir la ventana de
WPI `W_obj ≤ WPI ≤ W_obj + 1 pp`, donde el WPI se pondera con el Revenue base de los 22 grupos.
Se maximiza Revenue, Value Share (programa fraccional, Dinkelbach) o el problema multiobjetivo
Revenue–Volume–Value Share (ε-restricción y NSGA-II); la incertidumbre de la demanda se modela con
`λ_g ~ N(1, 0.30)` por grupo y se evalúa con Monte Carlo (P5 y CVaR).

Situación base: Revenue 1,490.10 M MXN, Volume 12,700,428 UC, Value Share 0.602115.

## Estructura

```
Reto/
  README.md, requirements.txt
  RetoArcaContinental.ipynb               notebook de principio a fin (datos → soluciones finales)
  data/                                   CSV del socio formador (no versionados; ver data/LEEME.md)
  etapa1/anexo_monte_carlo.py             Etapa 1, Sección 10 (Tablas 15–17)
  etapa2/
    01_modelo_distribuciones_ag_revenue.py   Secc. 2.4, 3.2–3.5, 4, 5.1–5.4 (Tablas 3–7, 9–12)
    02_value_share_multiobjetivo.py          Secc. 3.3, 3.5, 4.5, 5.5–5.6 (Tablas 6a, 7a, 13–19, Figs. 1–3)
    02_value_share_multiobjetivo.ipynb       versión notebook del anterior
    vsmo.py                                  módulo de modelos/algoritmos que usa 02_
    riesgo_p5_cvar/03a…03d_*.py              Secc. 3.6, criterios P5 y CVaR (Tabla 7b)
  etapa3/03_experimentacion.py             Etapa 3 (reporte final): instancias, exacto, 30 corridas de AG, Monte Carlo,
                                           factibilidad del WPI, escalabilidad y solución final (Tablas 3–18, Figs. 1–7)
  etapa3/04_escalabilidad_factores.py      Etapa 3: escalabilidad por factor (escenarios, territorios, categorías, productos; Tabla 13)
  resultados/                              salidas generadas; soluciones_finales.csv = vectores e indicadores por propuesta y WPI
  reportes/                                PDFs de las entregas (Etapa_2.pdf es la versión final) y descripción del reto
  app/                                     entregable web (Vercel): simulador interactivo; ver app/LEEME.md
```

## Notebook principal

`RetoArcaContinental.ipynb` recorre el proceso completo que pide la guía del reto: lectura de datos, WPI, distribuciones,
modelo exacto y elástico, AG base contra propuesto, Value Share (Dinkelbach), multiobjetivo, P5/CVaR y la **tabla de
soluciones finales** (`resultados/soluciones_finales.csv`): para cada WPI objetivo de 0 % a 5 % y cada una de las ocho
propuestas, el vector de escenarios, WPI obtenido, Revenue, Volume, Value Share y si cumple la ventana. Las secciones 8 y 9
leen los resultados de `02_` y `riesgo_p5_cvar/`; con `RECALCULAR = True` los vuelve a generar (≈ 1 h).

## Entregable web (`app/`)

Página interactiva desplegada en Vercel que usa los modelos del repositorio como back end (funciones de Python con
numpy + highspy): simulador de recomendación para cualquier WPI objetivo, diagnóstico elástico cuando no hay solución,
detalle por grupo, comparación en vivo AG base vs AG propuesto vs modelo exacto, riesgo por Monte Carlo y frente de
Pareto con compromiso de Tchebycheff. La tabla agregada grupo-escenario va cifrada (`app/api/_datos.enc`); la clave
no se versiona. Instrucciones en `app/LEEME.md`.

## Cómo correr (desde la carpeta `Reto/`)

```bash
# 1) Copia los dos CSV del reto a data/ (ver data/LEEME.md)
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt

python etapa1/anexo_monte_carlo.py                         # ~10 s
python etapa2/01_modelo_distribuciones_ag_revenue.py       # ~5 min (120 corridas de AG)
python etapa2/02_value_share_multiobjetivo.py              # ~1 h (usa --rapido para una prueba)
python etapa2/riesgo_p5_cvar/03a_preparar_escenarios.py
for W in 0 1 2 3 4 5; do python etapa2/riesgo_p5_cvar/03c_barrido_lagrangiano.py $W; done   # ~30 min
python etapa2/riesgo_p5_cvar/03d_validacion_montecarlo.py
python etapa3/03_experimentacion.py                        # ~40 min (usa --rapido para una prueba de ~5 min)
python etapa3/04_escalabilidad_factores.py                 # ~2 min
```

`03b_frontera_varianza.py W` es opcional (agrega candidatos); con W = 3 no termina y con W = 5 falla.

Todas las rutas son relativas a `data/`; cada script escribe en `resultados/etapa*/`.

## Reproducibilidad

Semillas fijas (Monte Carlo con semilla 1 y números aleatorios comunes en los tres códigos).
Desde la revisión del 29/11/2026: tolerancia de optimalidad 1e-9 en `01_` (antes 1e-4), sin límite de
tiempo efectivo en la ε-restricción de `02_` (antes 30 s) y `argsort(kind="stable")` en el AG y en NSGA-II,
de modo que los resultados ya no dependen de la computadora ni de la versión de numpy. Los tiempos sí varían.
