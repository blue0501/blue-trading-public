"""Minimal local SQLite KV store — drop-in replacement for the DynamoDB client.

Persists two kinds of records keyed by (trader_id, open_timestamp_token):
  1. Trailing stop-loss state (written by PositionMonitor every tick update)
  2. Closed-position trade history (written once per close)

Only ``write_data`` and ``read_data_with_pk`` are implemented because that is
all the futures_monitor service actually calls.
"""

from __future__ import annotations

import json
import logging
import os
import sqlite3
import threading
from typing import Any

from pydantic import BaseModel, ConfigDict, Field

logger = logging.getLogger(__name__)


class BasicKVResponseModel(BaseModel):
    """Response shape for read_data_with_pk. Matches the old Dynamo wrapper so
    the monitor does not need to change."""

    next_page_token: dict[str, Any] | None = Field(default=None)
    count: int = Field(default=0)
    data: list[dict[str, Any]] = Field(default_factory=list)

    model_config = ConfigDict(arbitrary_types_allowed=True)


class SqliteKVClient:
    """Thread-safe SQLite-backed KV store with the subset of the DynamoDB
    client surface that futures_monitor uses."""

    def __init__(self, db_path: str):
        self.db_path = db_path
        parent = os.path.dirname(os.path.abspath(db_path))
        if parent:
            os.makedirs(parent, exist_ok=True)
        self._lock = threading.Lock()
        self._conn = sqlite3.connect(db_path, check_same_thread=False, isolation_level=None)
        self._conn.execute("PRAGMA journal_mode=WAL;")
        self._conn.execute(
            """
            CREATE TABLE IF NOT EXISTS kv_store (
                trader_id TEXT NOT NULL,
                open_timestamp_token TEXT NOT NULL,
                data_json TEXT NOT NULL,
                updated_at TEXT NOT NULL DEFAULT CURRENT_TIMESTAMP,
                PRIMARY KEY (trader_id, open_timestamp_token)
            )
            """
        )

    def write_data(self, pk: str, sk: str, data: dict[str, Any]) -> None:
        payload = json.dumps(data, default=str)
        with self._lock:
            self._conn.execute(
                """
                INSERT INTO kv_store (trader_id, open_timestamp_token, data_json)
                VALUES (?, ?, ?)
                ON CONFLICT(trader_id, open_timestamp_token)
                DO UPDATE SET data_json = excluded.data_json,
                              updated_at = CURRENT_TIMESTAMP
                """,
                (pk, sk, payload),
            )
        logger.info(f"data for {pk} on {sk} updated in sqlite")

    def read_data_with_pk(
        self,
        pk: str,
        sk: str | None = None,
        sk_begins_with: str | None = None,
        last_evaluated_key: dict[str, Any] | None = None,
    ) -> BasicKVResponseModel:
        with self._lock:
            if sk:
                rows = self._conn.execute(
                    "SELECT trader_id, open_timestamp_token, data_json "
                    "FROM kv_store WHERE trader_id = ? AND open_timestamp_token = ? "
                    "ORDER BY open_timestamp_token DESC LIMIT 50",
                    (pk, sk),
                ).fetchall()
            elif sk_begins_with:
                rows = self._conn.execute(
                    "SELECT trader_id, open_timestamp_token, data_json "
                    "FROM kv_store WHERE trader_id = ? AND open_timestamp_token LIKE ? "
                    "ORDER BY open_timestamp_token DESC LIMIT 50",
                    (pk, sk_begins_with + "%"),
                ).fetchall()
            else:
                rows = self._conn.execute(
                    "SELECT trader_id, open_timestamp_token, data_json "
                    "FROM kv_store WHERE trader_id = ? "
                    "ORDER BY open_timestamp_token DESC LIMIT 50",
                    (pk,),
                ).fetchall()

        items = [
            {
                "trader_id": r[0],
                "open_timestamp_token": r[1],
                "data": json.loads(r[2]),
            }
            for r in rows
        ]
        logger.info(
            f"Read {len(items)} items for trader_id: {pk}, "
            f"open_timestamp_token: {sk if sk else 'None'}"
        )
        return BasicKVResponseModel(count=len(items), data=items)

    def close(self) -> None:
        with self._lock:
            self._conn.close()
