# trading-v3

Sistema de trading construido según el Plan v3: batir a comprar el S&P 500 (SPY)
después de costes e impuestos, o igualarlo con bastante menos caída máxima.

Estado: **fase 0 aprobada con datos reales; fase 1 (motor de riesgo) en examen**.
Hay motor, datos point-in-time, listones 1 a 3, exámenes de validación, archivo de
noticias y el Conspiranoico v2. Aún no hay señales de acciones (fase 2).

## Qué hay

| Pieza | Dónde | Qué hace |
|---|---|---|
| Almacén point-in-time | `trader/store.py` | Precios y dividendos con la fecha en que se conocieron y la fecha en que los guardamos. Las correcciones añaden versión, nunca pisan. |
| Candado anti-futuro | `trader/market.py` | Las estrategias solo ven una `DataView` con lo conocido en ese instante. |
| Periodo bloqueado | `trader/market.py`, `trader/runs.py` | En modo investigación no se puede cargar nada desde el 1-1-2023. Se desbloquea una vez, en la fase 3, y queda anotado. |
| Motor único | `trader/engine/engine.py` | El mismo `step(día)` hace backtest y paper. Órdenes tras el cierre, ejecución en la apertura siguiente. |
| Costes | `trader/engine/costs.py` | Comisión IBKR (0,005 $/acción, mín. 1 $) y deslizamiento. |
| Impuestos España | `trader/engine/tax.py` | FIFO, tramos del ahorro, compensación de pérdidas 4 años, retención de dividendos, regla de los dos meses. |
| Conspiranoico v2 | `trader/strategies/conspiranoico.py` | Exposición a SPY de 0 a 100 % según tendencia, pánico (VIX), crédito (Baa) y volatilidad. Reglas fijadas antes de ver resultados. |
| Listones 1 a 3 | `trader/strategies/benchmarks.py` | SPY, SPY con filtro de tendencia de 10 meses, ETF de factores (MTUM + QUAL). |
| Exámenes fase 0 | `trader/validation/` | Réplica de SPY, test anti-fuga por fuerza bruta, paper 20 días = backtest, walk-forward purgado, Deflated Sharpe. |
| Registro | `trader/runs.py` | Cada backtest y cada día de paper en `data/runs.duckdb`: es el registro de pruebas y lo que leerá la UI. |
| Archivo de noticias | `trader/news/archive.py` | SEC EDGAR, RSS de notas de prensa y Finnhub, guardando la hora a la que nos llegó cada noticia. |

## Instalar (en el PC con acceso a internet)

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate    Linux/Mac: source .venv/bin/activate
pip install -r requirements.txt
cp config/local.example.yaml config/local.yaml   # y pon tu nombre y correo para la SEC
python -m pytest -q                               # tiene que salir todo en verde
```

## Uso

```bash
python -m trader data update            # SPY, MTUM, QUAL, VIX, VIX3M, letras (Yahoo) y crédito Baa (FRED)
python -m trader validate               # exámenes de la fase 0 -> reports/phase0_validation.md
python -m trader benchmarks             # listones 1 a 3, 2000-2022 -> reports/benchmarks.md
python -m trader phase1                 # examen del Conspiranoico v2 -> reports/phase1.md
python -m trader universe update        # precios de todos los que han estado en el S&P 500 desde 1998
python -m trader insiders update        # compras y ventas de directivos (Form 4) desde 2003, de la SEC
python -m trader earnings update        # beneficio por acción trimestral (XBRL de la SEC, desde 2009)
python -m trader signals test           # examen de señales de la fase 2 -> reports/phase2_signals.md
python -m trader paper step spy_trend --start 2026-12-17   # primer día de paper
python -m trader paper step spy_trend   # cada día después del cierre: procesa lo nuevo
python -m trader news collect --every 10   # archivo de noticias, en bucle cada 10 minutos
python -m trader news stats
```

Para Finnhub: crea una clave gratis en finnhub.io y ponla en la variable de entorno
`FINNHUB_API_KEY`. Sin clave, esa fuente se salta y el resto sigue.

### Dejar el archivo de noticias corriendo

- **Windows**: Programador de tareas, tarea al iniciar sesión que ejecute
  `C:\ruta\trading-v3\.venv\Scripts\python.exe -m trader news collect --every 10`
  con "Iniciar en" = la carpeta del repo.
- **Linux/Mac**: `crontab -e` y la línea
  `*/10 * * * * cd /ruta/trading-v3 && .venv/bin/python -m trader news collect`

Cuantos más meses lleve encendido, más vale el archivo.

## Más

- `docs/ARQUITECTURA.md`: cómo encaja todo y cómo se enchufará la UI.
- `docs/DECISIONES.md`: registro de decisiones (por qué se reescribió, simplificaciones conocidas).
