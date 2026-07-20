"""Immutable run directories plus a lightweight SQLite result registry."""

from __future__ import annotations

import json
import re
import sqlite3
import threading
from datetime import datetime, timezone
from pathlib import Path
from typing import Iterable, Mapping


def utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def safe_slug(value: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", value.casefold()).strip("-")
    return slug or "benchmark"


def atomic_json(path: Path, payload: Mapping) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    temporary.replace(path)


class ResultRegistry:
    def __init__(self, root: Path):
        self.path = root / "index.sqlite3"
        self.path.parent.mkdir(parents=True, exist_ok=True)
        connection = self._connect()
        try:
            connection.execute(
                """
                CREATE TABLE IF NOT EXISTS runs (
                    run_id TEXT PRIMARY KEY,
                    benchmark_name TEXT NOT NULL,
                    status TEXT NOT NULL,
                    model TEXT,
                    primary_metric TEXT,
                    path TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    updated_at TEXT NOT NULL,
                    summary_json TEXT
                )
                """
            )
            connection.commit()
        finally:
            connection.close()

    def _connect(self):
        return sqlite3.connect(self.path)

    def upsert(
        self,
        *,
        run_id: str,
        benchmark_name: str,
        status: str,
        model: str,
        primary_metric: str,
        path: Path,
        created_at: str,
        summary: Mapping | None = None,
    ) -> None:
        now = utc_now()
        connection = self._connect()
        try:
            connection.execute(
                """
                INSERT INTO runs (
                    run_id, benchmark_name, status, model, primary_metric,
                    path, created_at, updated_at, summary_json
                ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)
                ON CONFLICT(run_id) DO UPDATE SET
                    status=excluded.status,
                    updated_at=excluded.updated_at,
                    summary_json=excluded.summary_json
                """,
                (
                    run_id,
                    benchmark_name,
                    status,
                    model,
                    primary_metric,
                    str(path),
                    created_at,
                    now,
                    json.dumps(summary, ensure_ascii=False) if summary else None,
                ),
            )
            connection.commit()
        finally:
            connection.close()

    def list(self, limit: int = 50) -> list[dict]:
        connection = self._connect()
        try:
            connection.row_factory = sqlite3.Row
            rows = connection.execute(
                "SELECT * FROM runs ORDER BY created_at DESC LIMIT ?", (limit,)
            ).fetchall()
        finally:
            connection.close()
        return [dict(row) for row in rows]


class RunStore:
    def __init__(self, root: Path, run_dir: Path, manifest: Mapping):
        self.root = root.resolve()
        self.run_dir = run_dir.resolve()
        self.manifest = dict(manifest)
        self.run_id = str(self.manifest["run_id"])
        self.trials_path = self.run_dir / "trials.jsonl"
        self._lock = threading.Lock()
        self.registry = ResultRegistry(self.root)

    @classmethod
    def create(cls, root: str | Path, name: str, signature: str, manifest: Mapping) -> "RunStore":
        root_path = Path(root).expanduser().resolve()
        timestamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        run_id = f"{timestamp}-{safe_slug(name)}-{signature[:8]}"
        run_dir = root_path / run_id
        if run_dir.exists():
            raise FileExistsError(f"Run already exists: {run_dir}")
        run_dir.mkdir(parents=True)
        created_at = utc_now()
        full_manifest = {
            **manifest,
            "run_id": run_id,
            "created_at": created_at,
            "status": "running",
        }
        atomic_json(run_dir / "manifest.json", full_manifest)
        store = cls(root_path, run_dir, full_manifest)
        execution = full_manifest["plan"]["execution"]
        store.registry.upsert(
            run_id=run_id,
            benchmark_name=name,
            status="running",
            model=str(execution["model"]),
            primary_metric=str(full_manifest["plan"]["primary_metric"]),
            path=run_dir,
            created_at=created_at,
        )
        return store

    @classmethod
    def open(cls, run_dir: str | Path) -> "RunStore":
        path = Path(run_dir).expanduser().resolve()
        manifest = json.loads((path / "manifest.json").read_text(encoding="utf-8"))
        return cls(path.parent, path, manifest)

    def append_trial(self, payload: Mapping) -> None:
        encoded = json.dumps(payload, ensure_ascii=False, separators=(",", ":"))
        with self._lock:
            with self.trials_path.open("a", encoding="utf-8") as handle:
                handle.write(encoded + "\n")
                handle.flush()

    def trials(self) -> list[dict]:
        if not self.trials_path.exists():
            return []
        rows: list[dict] = []
        for line in self.trials_path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                rows.append(json.loads(line))
        return rows

    def completed_trial_ids(self) -> frozenset[str]:
        return frozenset(row["trial_id"] for row in self.trials())

    def finish(self, summary: Mapping, report: str) -> None:
        atomic_json(self.run_dir / "summary.json", summary)
        (self.run_dir / "report.md").write_text(report, encoding="utf-8")
        self.manifest["status"] = "complete"
        self.manifest["completed_at"] = utc_now()
        atomic_json(self.run_dir / "manifest.json", self.manifest)
        execution = self.manifest["plan"]["execution"]
        self.registry.upsert(
            run_id=self.run_id,
            benchmark_name=str(self.manifest["plan"]["name"]),
            status="complete",
            model=str(execution["model"]),
            primary_metric=str(self.manifest["plan"]["primary_metric"]),
            path=self.run_dir,
            created_at=str(self.manifest["created_at"]),
            summary=summary,
        )
