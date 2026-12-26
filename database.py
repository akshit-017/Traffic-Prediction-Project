"""
database.py — MySQL Telemetry Pipeline
========================================

Connects to a local MySQL server via pymysql and handles both writing
and reading route records in the `route_telemetry` table of `traffic_db`.

Resilience: Every database operation is wrapped in try/except.
If MySQL is unreachable, a short retry cooldown prevents repeated
connect timeouts on every route request while routing continues normally.
"""

import json
import os
import time
from datetime import datetime, timedelta, timezone

IST = timezone(timedelta(hours=5, minutes=30))

# ── Connection parameters ────────────────────────────────────────────
DB_HOST = os.environ.get("DB_HOST", "localhost")
DB_USER = os.environ.get("DB_USER", "root")
DB_PASSWORD = os.environ.get("DB_PASSWORD", "")
DB_NAME = os.environ.get("DB_NAME", "traffic_db")

_RETRY_COOLDOWN_SEC = 60.0
_last_failure_ts = 0.0


def _get_connection(force_retry: bool = False):
    """Return a new pymysql connection, or None if MySQL is unavailable."""
    global _last_failure_ts

    if not force_retry and _last_failure_ts and (time.time() - _last_failure_ts) < _RETRY_COOLDOWN_SEC:
        return None

    try:
        import pymysql
        conn = pymysql.connect(
            host=DB_HOST,
            user=DB_USER,
            password=DB_PASSWORD,
            database=DB_NAME,
            charset="utf8mb4",
            cursorclass=pymysql.cursors.DictCursor,
            connect_timeout=3,
        )
        _last_failure_ts = 0.0
        return conn
    except Exception as exc:
        _last_failure_ts = time.time()
        print(f"[DB] MySQL connection failed (non-fatal): {exc}")
        return None


def init_db():
    """
    Create the route_telemetry table if it doesn't exist.
    Silently skips if MySQL is unreachable.
    """
    conn = _get_connection(force_retry=True)
    if conn is None:
        print("[DB] Skipping table creation — MySQL unavailable.")
        return

    try:
        with conn.cursor() as cursor:
            cursor.execute("""
                CREATE TABLE IF NOT EXISTS route_telemetry (
                    id                  INT AUTO_INCREMENT PRIMARY KEY,
                    source_node         VARCHAR(100),
                    destination_node    VARCHAR(100),
                    routing_mode        VARCHAR(20),
                    total_distance_km   FLOAT,
                    travel_time_min     INT,
                    estimated_cost_inr  INT,
                    path_taken          TEXT,
                    fallback_triggered  BOOLEAN DEFAULT FALSE,
                    query_timestamp     DATETIME DEFAULT CURRENT_TIMESTAMP
                )
            """)
        conn.commit()
        print("[DB] route_telemetry table ready.")
    except Exception as exc:
        print(f"[DB] Table creation failed (non-fatal): {exc}")
    finally:
        conn.close()


def retrieve_telemetry(
    source_node: str = None,
    destination_node: str = None,
    limit: int = 50,
) -> list:
    """
    Retrieve recent route telemetry records from MySQL.
    Matches TelemetryDatabase.retrieveTelemetry() from the design diagram.
    Returns an empty list if MySQL is unavailable.
    """
    conn = _get_connection()
    if conn is None:
        return []

    safe_limit = max(1, min(int(limit or 50), 200))
    clauses = []
    params = []

    if source_node:
        clauses.append("source_node = %s")
        params.append(source_node)
    if destination_node:
        clauses.append("destination_node = %s")
        params.append(destination_node)

    where_sql = f" WHERE {' AND '.join(clauses)}" if clauses else ""
    sql = (
        f"SELECT id, source_node, destination_node, routing_mode, "
        f"total_distance_km, travel_time_min, estimated_cost_inr, "
        f"path_taken, fallback_triggered, query_timestamp "
        f"FROM route_telemetry{where_sql} "
        f"ORDER BY id DESC LIMIT %s"
    )
    params.append(safe_limit)

    try:
        with conn.cursor() as cursor:
            cursor.execute(sql, tuple(params))
            rows = cursor.fetchall() or []
        for row in rows:
            ts = row.get("query_timestamp")
            if hasattr(ts, "isoformat"):
                row["query_timestamp"] = ts.isoformat()
            raw_path = row.get("path_taken")
            if isinstance(raw_path, str):
                try:
                    row["path_taken"] = json.loads(raw_path)
                except (ValueError, TypeError):
                    pass
        return rows
    except Exception as exc:
        print(f"[DB] Telemetry retrieve failed (non-fatal): {exc}")
        return []
    finally:
        conn.close()


def log_telemetry(
    source_node: str,
    destination_node: str,
    routing_mode: str,
    total_distance_km: float,
    travel_time_min: int,
    estimated_cost_inr: int,
    path_taken: list,
    fallback_triggered: bool = False,
):
    """
    Insert a route telemetry record.

    Entire operation is wrapped in try/except — if MySQL is stopped,
    this function returns silently without raising.
    """
    conn = _get_connection()
    if conn is None:
        return

    try:
        with conn.cursor() as cursor:
            cursor.execute(
                """
                INSERT INTO route_telemetry
                    (source_node, destination_node, routing_mode,
                     total_distance_km, travel_time_min, estimated_cost_inr,
                     path_taken, fallback_triggered, query_timestamp)
                VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s)
                """,
                (
                    source_node,
                    destination_node,
                    routing_mode,
                    round(total_distance_km, 1),
                    travel_time_min,
                    estimated_cost_inr,
                    json.dumps(path_taken),
                    fallback_triggered,
                    datetime.now(IST).strftime("%Y-%m-%d %H:%M:%S"),
                ),
            )
        conn.commit()
    except Exception as exc:
        print(f"[DB] Telemetry insert failed (non-fatal): {exc}")
    finally:
        conn.close()
