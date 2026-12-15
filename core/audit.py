"""Append-only audit store: one row per run, one row per node / decision event."""

import json
import sqlite3
import statistics
import threading
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

SCHEMA = """
CREATE TABLE IF NOT EXISTS runs (
    run_id TEXT PRIMARY KEY,
    created_at TEXT NOT NULL,
    updated_at TEXT NOT NULL,
    requester_sub TEXT NOT NULL,
    requester_role TEXT NOT NULL,
    query TEXT NOT NULL,
    intent TEXT DEFAULT '',
    status TEXT NOT NULL,
    compliance TEXT DEFAULT '',
    reviewer TEXT DEFAULT '',
    llm_calls INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    wall_ms REAL DEFAULT 0
);
CREATE TABLE IF NOT EXISTS events (
    id INTEGER PRIMARY KEY AUTOINCREMENT,
    run_id TEXT NOT NULL,
    ts TEXT NOT NULL,
    kind TEXT NOT NULL,
    node TEXT DEFAULT '',
    status TEXT DEFAULT '',
    latency_ms REAL DEFAULT 0,
    llm_calls INTEGER DEFAULT 0,
    input_tokens INTEGER DEFAULT 0,
    output_tokens INTEGER DEFAULT 0,
    cost_usd REAL DEFAULT 0,
    detail TEXT DEFAULT '{}'
);
CREATE INDEX IF NOT EXISTS idx_events_run ON events(run_id);
CREATE INDEX IF NOT EXISTS idx_runs_requester ON runs(requester_sub, created_at);
"""


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def _percentile(values: list[float], pct: float) -> float:
    if not values:
        return 0.0
    if len(values) == 1:
        return values[0]
    return statistics.quantiles(values, n=100, method="inclusive")[int(pct) - 1]


class AuditStore:
    def __init__(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self._con = sqlite3.connect(str(path), check_same_thread=False)
        self._con.row_factory = sqlite3.Row
        self._lock = threading.Lock()
        with self._lock:
            self._con.execute("PRAGMA journal_mode=WAL")
            self._con.executescript(SCHEMA)
            self._con.commit()

    def _write(self, sql: str, params: tuple) -> None:
        with self._lock:
            self._con.execute(sql, params)
            self._con.commit()

    def _read(self, sql: str, params: tuple = ()) -> list[dict[str, Any]]:
        with self._lock:
            return [dict(r) for r in self._con.execute(sql, params).fetchall()]

    def start_run(self, run_id: str, requester: dict, query: str) -> None:
        now = _now()
        self._write(
            "INSERT OR IGNORE INTO runs(run_id, created_at, updated_at, requester_sub, requester_role, query, status)"
            " VALUES (?, ?, ?, ?, ?, ?, 'running')",
            (run_id, now, now, requester["sub"], requester["role"], query),
        )

    def finish_step(self, run_id: str, *, status: str, intent: str, compliance: str, totals: dict, wall_ms: float,
                    reviewer: str = "") -> None:
        self._write(
            "UPDATE runs SET updated_at=?, status=?, intent=?, compliance=?, reviewer=COALESCE(NULLIF(?, ''), reviewer),"
            " llm_calls=?, input_tokens=?, output_tokens=?, cost_usd=?, wall_ms=wall_ms+? WHERE run_id=?",
            (_now(), status, intent, compliance, reviewer, totals["llm_calls"], totals["input_tokens"],
             totals["output_tokens"], totals["cost_usd"], wall_ms, run_id),
        )

    def mark_failed(self, run_id: str, error: str) -> None:
        self._write("UPDATE runs SET updated_at=?, status='failed' WHERE run_id=?", (_now(), run_id))
        self.record_decision(run_id, "error", {"error": error})

    def record_node(self, event: dict) -> None:
        self._write(
            "INSERT INTO events(run_id, ts, kind, node, status, latency_ms, llm_calls, input_tokens, output_tokens,"
            " cost_usd, detail) VALUES (?, ?, 'node', ?, ?, ?, ?, ?, ?, ?, ?)",
            (event.get("thread_id", ""), _now(), event["node"], event["status"], event["latency_ms"],
             event["llm_calls"], event["input_tokens"], event["output_tokens"], event["cost_usd"],
             json.dumps({"note": event.get("note", "")})),
        )

    def record_decision(self, run_id: str, kind: str, detail: dict) -> None:
        self._write(
            "INSERT INTO events(run_id, ts, kind, detail) VALUES (?, ?, ?, ?)",
            (run_id, _now(), kind, json.dumps(detail, default=str)),
        )

    def get_run(self, run_id: str) -> dict | None:
        rows = self._read("SELECT * FROM runs WHERE run_id=?", (run_id,))
        if not rows:
            return None
        run = rows[0]
        run["events"] = self._read("SELECT * FROM events WHERE run_id=? ORDER BY id", (run_id,))
        for e in run["events"]:
            e["detail"] = json.loads(e["detail"] or "{}")
        return run

    def list_runs(self, requester_sub: str | None = None, limit: int = 50) -> list[dict]:
        if requester_sub:
            return self._read(
                "SELECT * FROM runs WHERE requester_sub=? ORDER BY created_at DESC LIMIT ?", (requester_sub, limit)
            )
        return self._read("SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,))

    def metrics(self) -> dict[str, Any]:
        nodes: dict[str, list[float]] = {}
        for row in self._read("SELECT node, latency_ms FROM events WHERE kind='node' AND status='ok'"):
            nodes.setdefault(row["node"], []).append(row["latency_ms"])
        per_node = {
            name: {"count": len(v), "p50_ms": round(_percentile(v, 50), 1), "p95_ms": round(_percentile(v, 95), 1)}
            for name, v in sorted(nodes.items())
        }
        runs = self._read("SELECT status, compliance, cost_usd, llm_calls, wall_ms FROM runs")
        walls = [r["wall_ms"] for r in runs if r["wall_ms"]]
        return {
            "runs": len(runs),
            "by_status": _count(r["status"] for r in runs),
            "by_compliance": _count(r["compliance"] or "n/a" for r in runs),
            "avg_cost_usd": round(statistics.fmean([r["cost_usd"] for r in runs]), 5) if runs else 0.0,
            "avg_llm_calls": round(statistics.fmean([r["llm_calls"] for r in runs]), 2) if runs else 0.0,
            "wall_p50_ms": round(_percentile(walls, 50), 1),
            "wall_p95_ms": round(_percentile(walls, 95), 1),
            "per_node": per_node,
        }


def _count(values) -> dict[str, int]:
    out: dict[str, int] = {}
    for v in values:
        out[v] = out.get(v, 0) + 1
    return out


_store: AuditStore | None = None


def get_audit() -> AuditStore:
    global _store
    if _store is None:
        from core.config import get_settings

        _store = AuditStore(get_settings().audit_db_path)
    return _store


def reset_audit(path: Path | None = None) -> AuditStore:
    global _store
    _store = AuditStore(path) if path else None
    return _store
