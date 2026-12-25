"""SQLite database layer for RetinaReach with parameterized SQL,
bilateral (OD/OS) screening records, camp management, audit logs,
offline sync queue status, and CSV/Excel export.

Designed with clean repository functions so a PostgreSQL backend
can be swapped in later without changing UI code.
"""
import io
import json
import sqlite3
import uuid
from contextlib import contextmanager
from datetime import datetime, timedelta
from pathlib import Path

import pandas as pd
from src.config import DB_PATH, DR_CLASSES


@contextmanager
def get_connection(db_path: Path = DB_PATH):
    conn = sqlite3.connect(str(db_path), check_same_thread=False)
    conn.row_factory = sqlite3.Row
    conn.execute("PRAGMA foreign_keys = ON;")
    try:
        yield conn
        conn.commit()
    finally:
        conn.close()


def init_db(db_path: Path = DB_PATH):
    """Create tables if they do not exist and seed clearly labelled synthetic demo records once."""
    with get_connection(db_path) as conn:
        conn.executescript(
            """
            CREATE TABLE IF NOT EXISTS camps (
                camp_id TEXT PRIMARY KEY,
                camp_name TEXT NOT NULL,
                location TEXT NOT NULL,
                camp_date TEXT NOT NULL,
                coordinator TEXT,
                status TEXT DEFAULT 'Active',
                created_at TEXT NOT NULL
            );

            CREATE TABLE IF NOT EXISTS patients (
                patient_ref_id TEXT PRIMARY KEY,
                age_group TEXT,
                gender TEXT,
                diabetes_duration_yrs INTEGER,
                camp_id TEXT,
                consent_confirmed INTEGER DEFAULT 1,
                created_at TEXT NOT NULL,
                FOREIGN KEY (camp_id) REFERENCES camps(camp_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS screenings (
                screening_id TEXT PRIMARY KEY,
                patient_ref_id TEXT NOT NULL,
                camp_id TEXT,
                eye_side TEXT NOT NULL CHECK(eye_side IN ('OD', 'OS')),
                quality_state TEXT NOT NULL,
                predicted_class INTEGER,
                predicted_label TEXT,
                confidence_pct REAL,
                probabilities_json TEXT,
                model_version TEXT,
                inference_time_ms REAL,
                referral_status TEXT,
                follow_up_status TEXT DEFAULT 'Pending',
                source_mode TEXT DEFAULT 'Upload',
                is_synthetic_demo INTEGER DEFAULT 0,
                sync_status TEXT DEFAULT 'Queued (Local SQLite)',
                created_at TEXT NOT NULL,
                FOREIGN KEY (patient_ref_id) REFERENCES patients(patient_ref_id) ON DELETE CASCADE,
                FOREIGN KEY (camp_id) REFERENCES camps(camp_id) ON DELETE SET NULL
            );

            CREATE TABLE IF NOT EXISTS audit_logs (
                log_id INTEGER PRIMARY KEY AUTOINCREMENT,
                actor_role TEXT NOT NULL,
                actor_name TEXT NOT NULL,
                action TEXT NOT NULL,
                target_id TEXT,
                details TEXT,
                created_at TEXT NOT NULL
            );
            """
        )

        count = conn.execute("SELECT COUNT(*) FROM camps").fetchone()[0]
        if count == 0:
            _seed_synthetic_demo(conn)


def _seed_synthetic_demo(conn: sqlite3.Connection):
    """Insert clearly labelled synthetic demonstration records (no real patient data)."""
    now = datetime.utcnow()
    camps = [
        ("CAMP-MP-001", "Sehore Rural Health Camp (Synthetic Demo)", "Sehore, MP", (now - timedelta(days=5)).strftime("%Y-%m-%d"), "Demo Coordinator", "Completed", now.isoformat()),
        ("CAMP-MP-002", "Raisen Mobile Eye Camp (Synthetic Demo)", "Raisen, MP", (now - timedelta(days=2)).strftime("%Y-%m-%d"), "Demo Coordinator", "Active", now.isoformat()),
        ("CAMP-MP-003", "Vidisha Community Screening (Synthetic Demo)", "Vidisha, MP", now.strftime("%Y-%m-%d"), "Demo Coordinator", "Active", now.isoformat()),
    ]
    conn.executemany(
        "INSERT INTO camps (camp_id, camp_name, location, camp_date, coordinator, status, created_at) VALUES (?, ?, ?, ?, ?, ?, ?)",
        camps,
    )

    demo_patients = [
        ("SYNTH-PT-1001", "45-54", "M", 6, "CAMP-MP-001"),
        ("SYNTH-PT-1002", "55-64", "F", 11, "CAMP-MP-001"),
        ("SYNTH-PT-1003", "35-44", "M", 3, "CAMP-MP-002"),
        ("SYNTH-PT-1004", "65+", "F", 15, "CAMP-MP-002"),
        ("SYNTH-PT-1005", "45-54", "M", 8, "CAMP-MP-003"),
    ]
    for pid, age, gen, yrs, cid in demo_patients:
        conn.execute(
            "INSERT INTO patients (patient_ref_id, age_group, gender, diabetes_duration_yrs, camp_id, consent_confirmed, created_at) VALUES (?, ?, ?, ?, ?, 1, ?)",
            (pid, age, gen, yrs, cid, now.isoformat()),
        )

    demo_screenings = [
        ("SCR-SYN-01", "SYNTH-PT-1001", "CAMP-MP-001", "OD", 0, 88.4, "Pending", 5),
        ("SCR-SYN-02", "SYNTH-PT-1001", "CAMP-MP-001", "OS", 1, 74.2, "Pending", 5),
        ("SCR-SYN-03", "SYNTH-PT-1002", "CAMP-MP-001", "OD", 2, 79.5, "Referred", 5),
        ("SCR-SYN-04", "SYNTH-PT-1002", "CAMP-MP-001", "OS", 3, 81.1, "Referred", 5),
        ("SCR-SYN-05", "SYNTH-PT-1003", "CAMP-MP-002", "OD", 0, 91.0, "Completed", 2),
        ("SCR-SYN-06", "SYNTH-PT-1003", "CAMP-MP-002", "OS", 0, 89.3, "Completed", 2),
        ("SCR-SYN-07", "SYNTH-PT-1004", "CAMP-MP-002", "OD", 4, 84.6, "Urgent Follow-Up", 2),
        ("SCR-SYN-08", "SYNTH-PT-1004", "CAMP-MP-002", "OS", 3, 76.8, "Urgent Follow-Up", 2),
        ("SCR-SYN-09", "SYNTH-PT-1005", "CAMP-MP-003", "OD", 1, 72.0, "Pending", 0),
        ("SCR-SYN-10", "SYNTH-PT-1005", "CAMP-MP-003", "OS", 2, 77.4, "Pending", 0),
    ]
    for sid, pid, cid, eye, cls_id, conf, fstatus, days_ago in demo_screenings:
        cls_info = DR_CLASSES[cls_id]
        ts = (now - timedelta(days=days_ago)).isoformat()
        conn.execute(
            """
            INSERT INTO screenings (
                screening_id, patient_ref_id, camp_id, eye_side, quality_state,
                predicted_class, predicted_label, confidence_pct, probabilities_json,
                model_version, inference_time_ms, referral_status, follow_up_status,
                source_mode, is_synthetic_demo, sync_status, created_at
            ) VALUES (?, ?, ?, ?, 'Suitable for model processing', ?, ?, ?, ?, '1.0.0-demo', 42.0, ?, ?, 'Synthetic Demo', 1, 'Local Demo Record', ?)
            """,
            (
                sid, pid, cid, eye, cls_id, cls_info["name"], conf,
                json.dumps({DR_CLASSES[i]["name"]: (conf if i == cls_id else round((100 - conf) / 4, 2)) for i in range(5)}),
                cls_info["badge"], fstatus, ts,
            ),
        )


def log_audit(actor_role: str, actor_name: str, action: str, target_id: str = "", details: str = "", db_path: Path = DB_PATH):
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO audit_logs (actor_role, actor_name, action, target_id, details, created_at) VALUES (?, ?, ?, ?, ?, ?)",
            (actor_role, actor_name, action, target_id, details, datetime.utcnow().isoformat()),
        )


def create_camp(camp_name: str, location: str, camp_date: str, coordinator: str, db_path: Path = DB_PATH) -> str:
    camp_id = f"CAMP-{uuid.uuid4().hex[:6].upper()}"
    with get_connection(db_path) as conn:
        conn.execute(
            "INSERT INTO camps (camp_id, camp_name, location, camp_date, coordinator, status, created_at) VALUES (?, ?, ?, ?, ?, 'Active', ?)",
            (camp_id, camp_name.strip(), location.strip(), camp_date, coordinator.strip(), datetime.utcnow().isoformat()),
        )
    return camp_id


def get_camps(db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query("SELECT * FROM camps ORDER BY camp_date DESC, created_at DESC", conn)


def register_patient(
    patient_ref_id: str | None,
    age_group: str,
    gender: str,
    diabetes_duration_yrs: int,
    camp_id: str | None,
    consent_confirmed: bool = True,
    db_path: Path = DB_PATH,
) -> str:
    pid = (patient_ref_id or "").strip() or f"PT-{uuid.uuid4().hex[:8].upper()}"
    with get_connection(db_path) as conn:
        existing = conn.execute("SELECT patient_ref_id FROM patients WHERE patient_ref_id = ?", (pid,)).fetchone()
        if not existing:
            conn.execute(
                """
                INSERT INTO patients (patient_ref_id, age_group, gender, diabetes_duration_yrs, camp_id, consent_confirmed, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?)
                """,
                (pid, age_group, gender, int(diabetes_duration_yrs), camp_id, int(consent_confirmed), datetime.utcnow().isoformat()),
            )
    return pid


def save_screening_record(
    patient_ref_id: str,
    camp_id: str | None,
    eye_side: str,
    quality_state: str,
    prediction: dict | None,
    source_mode: str = "Upload",
    db_path: Path = DB_PATH,
) -> str:
    screening_id = f"SCR-{uuid.uuid4().hex[:8].upper()}"
    now = datetime.utcnow().isoformat()
    with get_connection(db_path) as conn:
        conn.execute(
            """
            INSERT INTO screenings (
                screening_id, patient_ref_id, camp_id, eye_side, quality_state,
                predicted_class, predicted_label, confidence_pct, probabilities_json,
                model_version, inference_time_ms, referral_status, follow_up_status,
                source_mode, is_synthetic_demo, sync_status, created_at
            ) VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0, 'Queued (Local SQLite)', ?)
            """,
            (
                screening_id,
                patient_ref_id,
                camp_id,
                eye_side,
                quality_state,
                prediction["predicted_class"] if prediction else None,
                prediction["predicted_label"] if prediction else "Manual Assessment Required",
                prediction["confidence_pct"] if prediction else None,
                json.dumps(prediction["probabilities_pct"]) if prediction else None,
                prediction.get("model_version", "1.0.0") if prediction else None,
                prediction.get("inference_time_ms") if prediction else None,
                prediction["severity_badge"] if prediction else "Manual Exam Required",
                "Pending",
                source_mode,
                now,
            ),
        )
    return screening_id


def get_screenings(camp_id: str | None = None, db_path: Path = DB_PATH) -> pd.DataFrame:
    query = """
        SELECT s.*, c.camp_name, c.location, p.age_group, p.gender, p.diabetes_duration_yrs
        FROM screenings s
        LEFT JOIN camps c ON s.camp_id = c.camp_id
        LEFT JOIN patients p ON s.patient_ref_id = p.patient_ref_id
    """
    params = []
    if camp_id and camp_id != "ALL":
        query += " WHERE s.camp_id = ?"
        params.append(camp_id)
    query += " ORDER BY s.created_at DESC"
    with get_connection(db_path) as conn:
        return pd.read_sql_query(query, conn, params=params)


def update_follow_up_status(screening_id: str, status: str, db_path: Path = DB_PATH):
    with get_connection(db_path) as conn:
        conn.execute(
            "UPDATE screenings SET follow_up_status = ? WHERE screening_id = ?",
            (status, screening_id),
        )


def delete_patient_record(patient_ref_id: str, db_path: Path = DB_PATH):
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM patients WHERE patient_ref_id = ?", (patient_ref_id,))


def delete_screening_record(screening_id: str, db_path: Path = DB_PATH):
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM screenings WHERE screening_id = ?", (screening_id,))


def get_audit_logs(limit: int = 100, db_path: Path = DB_PATH) -> pd.DataFrame:
    with get_connection(db_path) as conn:
        return pd.read_sql_query(
            "SELECT * FROM audit_logs ORDER BY created_at DESC LIMIT ?",
            conn,
            params=[limit],
        )


def export_dataframe_csv(df: pd.DataFrame) -> bytes:
    return df.to_csv(index=False).encode("utf-8")


def export_dataframe_excel(df: pd.DataFrame) -> tuple[bytes | None, str | None]:
    """Export dataframe to Excel bytes using openpyxl if available."""
    try:
        buf = io.BytesIO()
        with pd.ExcelWriter(buf, engine="openpyxl") as writer:
            df.to_excel(writer, index=False, sheet_name="RetinaReach_Records")
        return buf.getvalue(), None
    except Exception as exc:
        return None, f"Excel export requires openpyxl ({exc}). Use CSV export or install openpyxl."
