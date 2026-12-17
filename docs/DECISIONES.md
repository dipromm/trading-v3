# Registro de decisiones

## 2026-12-16: reescribir en vez de reutilizar dipromm/trading

El repo viejo (unas 12.500 líneas) está pensado para otra cosa: predecir si mañana
sube o baja cada acción de una lista fija de 46, a diario. El plan v3 opera un
ranking semanal entre acciones con el riesgo por régimen como motor principal.
Además, los fallos conocidos (el Juez no se usa en paper, VIX congelado, nunca vende,
tamaño sobre el capital inicial, falsas alertas del Cazador) viven justo en el motor
y en `run_daily`, que había que rehacer de todas formas.

Se reescribe el núcleo desde cero (motor, datos, validación). Del repo viejo se
aprovechará, cuando toque, la lectura de Form 4 de la SEC (`mas/data/insiders.py`,
para el Cazador v2 de la fase 2) y como referencia el panel (para la UI). Nada más
se copia.

## 2026-12-16: decisiones de diseño de la fase 0

- **DuckDB** como almacén: un archivo, sin servidor, SQL rápido, varios lectores.
  Tres archivos (`market`, `news`, `runs`) para que el archivo de noticias pueda
  escribir mientras corre un backtest.
- **Precios sin ajustar por dividendos** + dividendos aparte. El "adj close" de
  Yahoo se recalcula con dividendos futuros: no es point-in-time.
- **Ejecución en la apertura siguiente** a la decisión: es lo que pasará en real.
- **Datos gratis (Yahoo) en las fases 0 y 1**, de pago sin sesgo al empezar la fase 2
  (decisión de Mario).

## Simplificaciones conocidas (a resolver antes de la fase indicada)

| Simplificación | Antes de |
|---|---|
| Impuestos en la divisa de la cuenta (USD), no en euros al cambio de cada día | Fase 5 |
| El impuesto se cobra el primer día hábil del año siguiente, no en junio | Fase 5 |
| Regla de los dos meses: solo se bloquea la recompra posterior; no se mira la compra en los 2 meses anteriores | Fase 2 |
| Pérdidas patrimoniales no compensan el 25 % de rendimientos (dividendos) | Fase 5 |
| Splits: los precios de Yahoo vienen ajustados en todo el histórico; en paper, un split real exigirá ajustar las acciones de los lotes | Fase 4 |
| Calendario de días de mercado del NYSE: el motor usa los días con datos | Fase 4 |

## 2026-12-17: ML, rotación con ETFs, radar GDELT y Lazy Prices (todo con datos gratis, 2000-2022)

Resultados en el PC de Mario, con costes IBKR, impuestos españoles y sin tocar 2023+:

- ML (árboles potenciados, walk-forward purgado): ml_gbm, ml_gbm_s3, ml_v2. En el universo amplio
  ordenan bien (ml_v2 IC 0,042, t 4,7, pasa el examen de señal), en el S&P 500 no (IC 0,017).
  Pero la cartera de 50 acciones no bate al SPY: ml_v2_50 5,0 %/año, ml_gbm_s3_50 6,2 %, SPY 8,0 %
  (2007-2022). La rotación mensual y los impuestos se comen la ventaja. Línea aparcada.
- Rotación con ~65 ETF (rot5, rot5_va, rot5_c2), 2004-2022: la mejor (rot5_c2) 7,9 % frente a 8,4 %
  del SPY, mismo Sharpe, caída -40 % frente a -55 %. Muy buena 2004-2013, 1-3 %/año 2013-2022. No pasa.
- Radar de sucesos v0 (GDELT 2006-2022, 655 M eventos): las noticias de un país no anticipan su bolsa
  (IC -0,012, placebo p 0,82); el conflicto no anticipa petróleo ni oro; inclinar la rotación la empeora.
- Lazy Prices (10-K del S&P 500 desde 2009): IC 0,005, t 0,9. No pasa.

Pruebas registradas: 3 variantes ML, 4 de rotación (rot5, rot5_va, rot5_c2, rot5_radar), 4 hipótesis
del radar, lazy_prices; más las de la fase 2. Decisión vigente: paper de c2_votes sobre SPY.
