import sqlite3
import re
from pathlib import Path


# Keep the database beside this Python file so every app run uses the same DB.
DB_PATH = Path(__file__).resolve().parent / "autofix_history.db"

# Ignore an exact repeat of the same diagnosis submitted within this window.
DUPLICATE_WINDOW_MINUTES = 5


def _normalize_text(value):
    """Normalize text so casing and repeated spaces do not create duplicates."""
    if value is None:
        return ""
    return re.sub(r"\s+", " ", str(value)).strip().casefold()


def create_database():
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        cursor = conn.cursor()
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS diagnosis_history (
                id INTEGER PRIMARY KEY AUTOINCREMENT,
                vehicle_make TEXT,
                vehicle_model TEXT,
                vehicle_year INTEGER,
                transmission_type TEXT,
                symptoms TEXT,
                predicted_problem TEXT,
                confidence REAL,
                possible_cause TEXT,
                recommended_action TEXT,
                severity TEXT,
                repair_cost REAL,
                ai_explanation TEXT,
                created_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("""
            CREATE TABLE IF NOT EXISTS user_profile (
                id INTEGER PRIMARY KEY CHECK (id = 1),
                full_name TEXT NOT NULL DEFAULT '',
                email TEXT NOT NULL DEFAULT '',
                phone TEXT NOT NULL DEFAULT '',
                address TEXT NOT NULL DEFAULT '',
                photo_path TEXT NOT NULL DEFAULT '',
                updated_at TIMESTAMP DEFAULT CURRENT_TIMESTAMP
            )
        """)
        cursor.execute("PRAGMA table_info(user_profile)")
        profile_columns = {row[1] for row in cursor.fetchall()}
        if "photo_path" not in profile_columns:
            cursor.execute("ALTER TABLE user_profile ADD COLUMN photo_path TEXT NOT NULL DEFAULT ''")
        cursor.execute("INSERT OR IGNORE INTO user_profile (id) VALUES (1)")
        # Migrate existing databases without deleting or rewriting old records.
        cursor.execute("PRAGMA table_info(diagnosis_history)")
        existing_columns = {row[1] for row in cursor.fetchall()}
        if "transmission_type" not in existing_columns:
            cursor.execute("ALTER TABLE diagnosis_history ADD COLUMN transmission_type TEXT")
        conn.commit()
    finally:
        conn.close()


def save_diagnosis(data):
    """Save a diagnosis unless the same vehicle/symptom/category was saved
    recently. Returns True when inserted, or False when a duplicate is skipped.
    Existing history records are never deleted or modified.
    """
    make = _normalize_text(data.get("make"))
    model = _normalize_text(data.get("model"))
    year = _normalize_text(data.get("year"))
    symptoms = _normalize_text(data.get("symptoms"))
    prediction = _normalize_text(data.get("prediction"))
    transmission_type = _normalize_text(data.get("transmission_type"))

    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        cursor = conn.cursor()

        # Serialize check-and-insert so two fast submissions cannot both pass.
        cursor.execute("BEGIN IMMEDIATE")

        cursor.execute(f"""
            SELECT vehicle_make, vehicle_model, vehicle_year,
                   symptoms, predicted_problem, transmission_type
            FROM diagnosis_history
            WHERE created_at >= datetime('now', '-{DUPLICATE_WINDOW_MINUTES} minutes')
              AND lower(trim(coalesce(vehicle_make, ''))) = ?
              AND lower(trim(coalesce(vehicle_model, ''))) = ?
              AND trim(coalesce(vehicle_year, '')) = ?
              AND lower(trim(coalesce(predicted_problem, ''))) = ?
              AND lower(trim(coalesce(transmission_type, ''))) = ?
        """, (make, model, year, prediction, transmission_type))

        recent_records = cursor.fetchall()
        for existing in recent_records:
            if _normalize_text(existing[3]) == symptoms:
                conn.rollback()
                return False

        cursor.execute("""
            INSERT INTO diagnosis_history (
                vehicle_make,
                vehicle_model,
                vehicle_year,
                transmission_type,
                symptoms,
                predicted_problem,
                confidence,
                possible_cause,
                recommended_action,
                severity,
                repair_cost,
                ai_explanation
            )
            VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
        """, (
            data["make"],
            data["model"],
            data["year"],
            data.get("transmission_type", "Not specified"),
            data["symptoms"],
            data["prediction"],
            data["confidence"],
            data["possible_cause"],
            data["recommended_action"],
            data["severity"],
            data["repair_cost"],
            data["ai_explanation"]
        ))

        conn.commit()
        return True
    except Exception:
        conn.rollback()
        raise
    finally:
        conn.close()


if __name__ == "__main__":
    create_database()
    print(f"AutoFix AI database ready: {DB_PATH}")


def get_user_profile():
    """Return the single local profile, creating the database if needed."""
    create_database()
    conn = sqlite3.connect(DB_PATH, timeout=10)
    conn.row_factory = sqlite3.Row
    try:
        row = conn.execute("SELECT full_name, email, phone, address, photo_path FROM user_profile WHERE id = 1").fetchone()
        return dict(row) if row else {"full_name": "", "email": "", "phone": "", "address": "", "photo_path": ""}
    finally:
        conn.close()


def save_user_profile(data):
    """Save the app's single optional user profile (no account/login)."""
    create_database()
    values = (
        str(data.get("full_name", "")).strip()[:120],
        str(data.get("email", "")).strip()[:254],
        str(data.get("phone", "")).strip()[:40],
        str(data.get("address", "")).strip()[:300],
        str(data.get("photo_path", "")).strip()[:500],
    )
    conn = sqlite3.connect(DB_PATH, timeout=10)
    try:
        conn.execute("""
            INSERT INTO user_profile (id, full_name, email, phone, address, photo_path, updated_at)
            VALUES (1, ?, ?, ?, ?, ?, CURRENT_TIMESTAMP)
            ON CONFLICT(id) DO UPDATE SET
                full_name=excluded.full_name, email=excluded.email,
                phone=excluded.phone, address=excluded.address,
                photo_path=excluded.photo_path, updated_at=CURRENT_TIMESTAMP
        """, values)
        conn.commit()
    finally:
        conn.close()
