"""Registro de ejecuciones y de pruebas (runs.duckdb).

Todo lo que el sistema hace queda aquí: cada backtest, cada día de paper, cada orden
y cada decisión. La UI de más adelante solo tiene que leer estas tablas.

`trials` es el registro de pruebas del plan: cada variante probada, también las que
fallan. El Deflated Sharpe de la fase 3 se calcula con ese número total.
"""
from __future__ import annotations

import hashlib
import json
import uuid

import duckdb
import pandas as pd

from trader.config import data_dir

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id VARCHAR PRIMARY KEY, created_at TIMESTAMP, kind VARCHAR, strategy VARCHAR,
    params JSON, family VARCHAR, config_hash VARCHAR, start_date DATE, end_date DATE,
    summary JSON, note VARCHAR
);
CREATE TABLE IF NOT EXISTS equity (run_id VARCHAR, date DATE, equity DOUBLE, cash DOUBLE,
    invested DOUBLE, exposure DOUBLE);
CREATE TABLE IF NOT EXISTS fills (run_id VARCHAR, date DATE, symbol VARCHAR, shares DOUBLE,
    price DOUBLE, commission DOUBLE, status VARCHAR);
CREATE TABLE IF NOT EXISTS decisions (run_id VARCHAR, date DATE, target JSON);
CREATE TABLE IF NOT EXISTS holdout_log (logged_at TIMESTAMP, who VARCHAR, reason VARCHAR);
CREATE TABLE IF NOT EXISTS paper_state (name VARCHAR PRIMARY KEY, run_id VARCHAR,
    updated_at TIMESTAMP, state JSON);
"""


def config_hash(cfg: dict) -> str:
    return hashlib.sha256(json.dumps(cfg, sort_keys=True, default=str).encode()).hexdigest()[:12]


class RunStore:
    def __init__(self, path):
        self.con = duckdb.connect(str(path))
        self.con.execute(SCHEMA)

    @classmethod
    def from_config(cls, cfg: dict) -> "RunStore":
        return cls(data_dir(cfg) / "runs.duckdb")

    def close(self):
        self.con.close()

    def new_run(self, kind: str, strategy, cfg: dict, family: str | None = None, note: str = "") -> str:
        run_id = f"{kind}-{pd.Timestamp.now(tz='UTC'):%Y%m%d-%H%M%S}-{uuid.uuid4().hex[:6]}"
        self.con.execute(
            "INSERT INTO runs VALUES (?, ?, ?, ?, ?, ?, ?, NULL, NULL, NULL, ?)",
            [run_id, pd.Timestamp.now(tz="UTC").tz_localize(None), kind, strategy.name,
             json.dumps(strategy.params(), sort_keys=True), family or strategy.name.split("_")[0],
             config_hash(cfg), note],
        )
        return run_id

    def finish_run(self, run_id: str, engine, summary: dict) -> None:
        eq = engine.equity_frame().reset_index()
        if len(eq):
            eq.insert(0, "run_id", run_id)
            self._append("equity", eq[["run_id", "date", "equity", "cash", "invested", "exposure"]])
        if engine.fills:
            f = pd.DataFrame(engine.fills)
            f.insert(0, "run_id", run_id)
            self._append("fills", f[["run_id", "date", "symbol", "shares", "price", "commission", "status"]])
        if engine.decisions:
            d = pd.DataFrame([{"run_id": run_id, "date": x["date"], "target": json.dumps(x["target"], sort_keys=True)}
                              for x in engine.decisions])
            self._append("decisions", d)
        self.con.execute(
            "UPDATE runs SET start_date = ?, end_date = ?, summary = ? WHERE run_id = ?",
            [summary.get("start"), summary.get("end"), json.dumps(summary, default=float), run_id],
        )

    def _append(self, table: str, df: pd.DataFrame) -> None:
        self.con.register("tmp_df", df)
        self.con.execute(f"INSERT INTO {table} SELECT * FROM tmp_df")
        self.con.unregister("tmp_df")

    # --------------------------------------------------------------- registro de pruebas
    def n_trials(self, family: str | None = None) -> int:
        q = "SELECT count(*) FROM runs WHERE kind = 'backtest'" + (" AND family = ?" if family else "")
        return int(self.con.execute(q, [family] if family else []).fetchall()[0][0])

    def trials(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM runs WHERE kind = 'backtest' ORDER BY created_at").df()

    # --------------------------------------------------------------- periodo bloqueado
    def holdout_uses(self) -> pd.DataFrame:
        return self.con.execute("SELECT * FROM holdout_log ORDER BY logged_at").df()

    def unlock_holdout(self, who: str, reason: str) -> None:
        """Solo se usa en la fase 3, una vez. Queda anotado para siempre."""
        if len(self.holdout_uses()):
            raise RuntimeError("El periodo bloqueado ya se usó: el siguiente examen limpio es el paper")
        self.con.execute("INSERT INTO holdout_log VALUES (?, ?, ?)",
                         [pd.Timestamp.now(tz="UTC").tz_localize(None), who, reason])

    # --------------------------------------------------------------- paper
    def load_paper(self, name: str):
        r = self.con.execute("SELECT run_id, state FROM paper_state WHERE name = ?", [name]).fetchall()
        r = r[0] if r else None
        return (r[0], r[1]) if r else (None, None)

    def save_paper(self, name: str, run_id: str, state_json: str) -> None:
        self.con.execute(
            "INSERT OR REPLACE INTO paper_state VALUES (?, ?, ?, ?)",
            [name, run_id, pd.Timestamp.now(tz="UTC").tz_localize(None), state_json],
        )
