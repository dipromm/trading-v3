# Arquitectura

## Flujo

```
 Fuentes (Yahoo, SEC, RSS, Finnhub; más adelante datos de pago)
        │  guardan con known_at (cuándo fue público) e ingested_at (cuándo lo guardamos)
        ▼
 data/market.duckdb ── data/news.duckdb          (almacenes point-in-time, solo se añade)
        │
        ▼
 Market (panel en memoria) ──► DataView(as_of)   (candado: solo lo conocido en as_of)
                                    │
                                    ▼
                         Estrategia.target_weights(view, cartera) -> {símbolo: peso}
                                    │
                                    ▼
 Engine.step(día):  ejecuta órdenes en la apertura ─► dividendos ─► impuestos de fin de año
                    ─► valora al cierre ─► pide pesos ─► prepara órdenes para mañana
                                    │
                                    ▼
 data/runs.duckdb: runs, equity, fills, decisions, paper_state, holdout_log
                                    │
                                    ▼
                         UI (más adelante) solo lee de aquí
```

## Reglas que el código hace cumplir

1. **Nadie ve el futuro.** Una estrategia recibe una `DataView`; no tiene acceso al
   almacén. El test anti-fuga lo comprueba además cambiando el futuro por basura.
2. **Backtest = paper.** Solo existe `Engine.step`. El paper guarda el estado en
   `runs.duckdb` y al día siguiente lo recupera. `validate` comprueba que 20 días
   de paper (cargando cada día solo lo que existía) dan lo mismo que el backtest.
3. **El periodo bloqueado no se toca.** En modo `research`, `Market.from_store`
   recorta todo antes del 1-1-2023. Desbloquearlo se hace una sola vez con
   `RunStore.unlock_holdout` y queda en `holdout_log`.
4. **Todo queda registrado.** Cada backtest es una fila en `runs` (estrategia,
   parámetros, hash de la configuración, resultados). Ese número de pruebas es el
   que usa el Deflated Sharpe.
5. **Sin apalancamiento.** El motor rechaza pesos que sumen más de 1.

## Cómo se añadirá cada fase

- **Fase 1 (Conspiranoico v2)**: una estrategia nueva que devuelve
  `{"SPY": exposición}` con exposición entre 0 y 1. Se compara con `spy` y `spy_trend`.
- **Fase 2 (señales)**: cada señal será una función `señal(view) -> Serie por símbolo`
  en `trader/signals/`, con su IC medido por `trader/validation/`. El Combinador y el
  Gestor serán otra estrategia que combine señales. Los datos nuevos (resultados,
  estimaciones, Form 4) entran como tablas nuevas del almacén, siempre con `known_at`.
- **Fase 4 (paper con bróker)**: un `Executor` que lea `state.pending` (las órdenes
  propuestas) y las mande a IBKR paper, guardando precio esperado y real. El
  Vigilante leerá `runs.duckdb` y `news_fetch_log` para avisar de fallos.

## Cómo se enchufará la UI

La UI no toca el motor. Lee las tablas de `runs.duckdb` (y `news.duckdb`):

| Pantalla | Tabla |
|---|---|
| Rendimiento vs índice | `equity` de la ejecución de paper + `equity` de `spy` |
| Cartera | `paper_state.state` (lotes, caja, órdenes pendientes) |
| Señales y decisiones | `decisions` (pesos objetivo por día) |
| Operaciones | `fills` |
| Régimen | `decisions` del Conspiranoico (exposición) cuando exista |
| Noticias | `news` |
| Registro de pruebas | `runs` |

El plan es una API pequeña (FastAPI) de solo lectura sobre esas tablas y un panel web.
Como DuckDB permite varios lectores, la UI puede estar abierta mientras corre todo.
