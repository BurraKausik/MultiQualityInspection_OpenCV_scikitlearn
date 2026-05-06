"""
core/database.py
=================
SQLite logger for inspection results.
"""

import sqlite3
import threading
import logging
from datetime import datetime
from pathlib import Path
from typing import List, Dict

from core.inspector import InspectionResult

log = logging.getLogger(__name__)
DB_PATH = Path(__file__).parent.parent / "data" / "inspections.db"


class InspectionDatabase:

    def __init__(self, db_path: Path = DB_PATH):
        self.db_path = db_path
        self._lock   = threading.Lock()
        self._init()

    def _init(self):
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            c.execute("""
                CREATE TABLE IF NOT EXISTS inspections (
                    id           INTEGER PRIMARY KEY AUTOINCREMENT,
                    timestamp    TEXT    NOT NULL,
                    passed       INTEGER NOT NULL,
                    defect_type  TEXT    NOT NULL,
                    confidence   REAL,
                    severity     REAL,
                    inference_ms REAL
                )""")
            c.execute("CREATE INDEX IF NOT EXISTS idx_ts ON inspections(timestamp)")

    def _conn(self):
        c = sqlite3.connect(str(self.db_path))
        c.row_factory = sqlite3.Row
        return c

    def log(self, result: InspectionResult):
        with self._lock:
            with self._conn() as c:
                c.execute("""INSERT INTO inspections
                    (timestamp, passed, defect_type, confidence, severity, inference_ms)
                    VALUES (?,?,?,?,?,?)""",
                    (datetime.now().isoformat(),
                     int(result.passed), result.defect_type,
                     result.confidence, result.severity, result.inference_ms))

    def get_stats(self) -> Dict:
        with self._lock:
            with self._conn() as c:
                row = c.execute("""
                    SELECT COUNT(*) total,
                           SUM(passed) passed,
                           AVG(confidence) avg_conf,
                           AVG(inference_ms) avg_ms
                    FROM inspections""").fetchone()
                defects = c.execute("""
                    SELECT defect_type, COUNT(*) n
                    FROM inspections WHERE passed=0
                    GROUP BY defect_type ORDER BY n DESC""").fetchall()
                hourly = c.execute("""
                    SELECT strftime('%H:%M', timestamp) t,
                           COUNT(*) total,
                           SUM(passed) passed
                    FROM inspections
                    WHERE timestamp >= datetime('now','-1 hour')
                    GROUP BY strftime('%H:%M', timestamp)
                    ORDER BY t""").fetchall()
                return {
                    'total':    row['total'] or 0,
                    'passed':   row['passed'] or 0,
                    'failed':   (row['total'] or 0) - (row['passed'] or 0),
                    'pass_rate': (row['passed'] or 0) / max(row['total'] or 1, 1),
                    'avg_conf': row['avg_conf'] or 0.0,
                    'avg_ms':   row['avg_ms'] or 0.0,
                    'defect_counts': {r['defect_type']: r['n'] for r in defects},
                    'hourly':   [dict(r) for r in hourly],
                }

    def clear(self):
        with self._lock:
            with self._conn() as c:
                c.execute("DELETE FROM inspections")
