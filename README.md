# Reto Arca Continental — Optimización de recomendaciones de precio a nivel portafolio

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
  data/                                   CSV del socio formador (no versionados; ver data/LEEME.md)
  etapa1/anexo_monte_carlo.py             Etapa 1, Sección 10 (Tablas 15–17)
  etapa2/
    01_modelo_distribuciones_ag_revenue.py   Secc. 2.4, 3.2–3.5, 4, 5.1–5.4 (Tablas 3–7, 9–12)
    02_value_share_multiobjetivo.py          Secc. 3.3, 3.5, 4.5, 5.5–5.6 (Tablas 6a, 7a, 13–19, Figs. 1–3)
    02_value_share_multiobjetivo.ipynb       versión notebook del anterior
    vsmo.py                                  módulo de modelos/algoritmos que usa 02_
    riesgo_p5_cvar/03a…03d_*.py              Secc. 3.6, criterios P5 y CVaR (Tabla 7b)
  resultados/                              salidas generadas (CSV, PNG, logs)
  reportes/                                PDFs de las entregas (Etapa_2.pdf es la versión final) y descripción del reto
```

## Autoría de los códigos

| Archivo | Autor |
|---|---|
| `etapa1/anexo_monte_carlo.py`, `etapa2/01_modelo_distribuciones_ag_revenue.py` | Alan Robles Gracia |
| `etapa2/02_value_share_multiobjetivo.py` (.ipynb), `etapa2/vsmo.py` | Ignacio Kume Kiyota |
| `etapa2/riesgo_p5_cvar/03a…03d` | Landon Treviño |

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
```

`03b_frontera_varianza.py W` es opcional (agrega candidatos); con W = 3 no termina y con W = 5 falla.

Todas las rutas son relativas a `data/`; cada script escribe en `resultados/etapa*/`.

## Reproducibilidad

Semillas fijas (Monte Carlo con semilla 1 y números aleatorios comunes en los tres códigos).
Desde la revisión del 29/11/2026: tolerancia de optimalidad 1e-9 en `01_` (antes 1e-4), sin límite de
tiempo efectivo en la ε-restricción de `02_` (antes 30 s) y `argsort(kind="stable")` en el AG y en NSGA-II,
de modo que los resultados ya no dependen de la computadora ni de la versión de numpy. Los tiempos sí varían.
