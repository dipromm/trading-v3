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
