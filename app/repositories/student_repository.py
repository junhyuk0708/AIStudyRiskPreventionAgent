from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sqlite3
from typing import Protocol

from app.config import DEFAULT_MASTERY, RECENT_WINDOW, TOPICS
from app.services.mastery_engine import normalized, update_mastery


def now() -> str:
    return datetime.now(timezone.utc).isoformat()


class StudentRepository(Protocol):
    def load(self, student_id: str) -> dict: ...
    def start_session(self, student_id: str, session_id: str, initial: dict) -> None: ...
    def record_attempt(self, student_id: str, session_id: str, question: dict, grade: dict) -> dict: ...
    def save_analysis(self, session_id: str, question_id: str, analysis: dict) -> None: ...
    def finish_session(self, student_id: str, session_id: str, report: dict) -> None: ...


class SQLiteStudentRepository:
    def __init__(self, path: Path, sample_path: Path | None = None):
        self.path = Path(path)
        self.path.parent.mkdir(parents=True, exist_ok=True)
        self.sample = json.loads(sample_path.read_text(encoding="utf-8")) if sample_path and sample_path.exists() else {}
        with self.connection() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS students (
                    student_id TEXT PRIMARY KEY, baseline_accuracy REAL NOT NULL, created_at TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS study_sessions (
                    session_id TEXT PRIMARY KEY, student_id TEXT NOT NULL REFERENCES students(student_id),
                    started_at TEXT NOT NULL, completed_at TEXT, initial_json TEXT NOT NULL, report_json TEXT
                );
                CREATE TABLE IF NOT EXISTS topic_mastery (
                    student_id TEXT NOT NULL REFERENCES students(student_id), topic TEXT NOT NULL,
                    mastery REAL NOT NULL CHECK(mastery BETWEEN 0 AND 1), PRIMARY KEY(student_id, topic)
                );
                CREATE TABLE IF NOT EXISTS question_attempts (
                    attempt_id INTEGER PRIMARY KEY AUTOINCREMENT,
                    student_id TEXT NOT NULL REFERENCES students(student_id),
                    session_id TEXT NOT NULL REFERENCES study_sessions(session_id),
                    question_id TEXT NOT NULL, topic TEXT NOT NULL, correct INTEGER NOT NULL,
                    selected_index INTEGER NOT NULL, mastery_after REAL NOT NULL,
                    question_json TEXT NOT NULL, created_at TEXT NOT NULL,
                    UNIQUE(session_id, question_id)
                );
                CREATE TABLE IF NOT EXISTS wrong_answers (
                    attempt_id INTEGER PRIMARY KEY REFERENCES question_attempts(attempt_id),
                    error_type TEXT NOT NULL DEFAULT 'unknown', reason TEXT NOT NULL DEFAULT '',
                    recommended_action TEXT NOT NULL DEFAULT ''
                );
            """)

    @contextmanager
    def connection(self):
        db = sqlite3.connect(self.path, timeout=15)
        db.row_factory = sqlite3.Row
        db.execute("PRAGMA foreign_keys=ON")
        try:
            with db:
                yield db
        finally:
            db.close()

    def load(self, student_id: str) -> dict:
        if not re.fullmatch(r"[\w-]{1,64}", student_id):
            raise ValueError("학생 ID는 한글·영문·숫자·밑줄·하이픈 1~64자입니다.")
        seed = self.sample if student_id == self.sample.get("student_id") else {}
        with self.connection() as db:
            db.execute("INSERT OR IGNORE INTO students VALUES (?, ?, ?)",
                       (student_id, normalized(seed.get("recent_accuracy", .5)), now()))
            for topic in TOPICS:
                db.execute("INSERT OR IGNORE INTO topic_mastery VALUES (?, ?, ?)",
                           (student_id, topic, normalized(seed.get("mastery_score", {}).get(topic, DEFAULT_MASTERY))))
            mastery = {r["topic"]: r["mastery"] for r in db.execute("SELECT * FROM topic_mastery WHERE student_id=?", (student_id,))}
            recent = db.execute("SELECT correct FROM question_attempts WHERE student_id=? ORDER BY attempt_id DESC LIMIT ?",
                                (student_id, RECENT_WINDOW)).fetchall()
            baseline = db.execute("SELECT baseline_accuracy FROM students WHERE student_id=?", (student_id,)).fetchone()[0]
            wrong = [dict(r) for r in db.execute("""
                SELECT q.question_id, q.topic, q.session_id, w.error_type, w.reason, w.recommended_action
                FROM wrong_answers w JOIN question_attempts q USING(attempt_id)
                WHERE q.student_id=? ORDER BY q.attempt_id
            """, (student_id,))]
            used = [json.loads(r[0]) for r in db.execute("SELECT question_json FROM question_attempts WHERE student_id=? ORDER BY attempt_id", (student_id,))]
        return {
            "student_id": student_id, "mastery_score": mastery,
            "recent_accuracy": sum(r[0] for r in recent) / len(recent) if recent else baseline,
            "wrong_history": wrong, "used_questions": used,
        }

    def list_students(self) -> list[str]:
        with self.connection() as db:
            return [r[0] for r in db.execute("SELECT student_id FROM students ORDER BY student_id")]

    def start_session(self, student_id: str, session_id: str, initial: dict) -> None:
        with self.connection() as db:
            existing = db.execute("SELECT student_id FROM study_sessions WHERE session_id=?", (session_id,)).fetchone()
            if existing and existing[0] != student_id:
                raise ValueError("다른 학생의 세션 ID입니다.")
            db.execute("INSERT OR IGNORE INTO study_sessions(session_id, student_id, started_at, initial_json) VALUES (?, ?, ?, ?)",
                       (session_id, student_id, now(), json.dumps(initial, ensure_ascii=False)))

    def record_attempt(self, student_id: str, session_id: str, question: dict, grade: dict) -> dict:
        """Atomically update mastery and append an attempt; replay never applies a bonus twice."""
        topic = question["topic"]
        with self.connection() as db:
            db.execute("BEGIN IMMEDIATE")
            session = db.execute("SELECT student_id, completed_at FROM study_sessions WHERE session_id=?", (session_id,)).fetchone()
            if not session or session["student_id"] != student_id or session["completed_at"]:
                raise ValueError("학습 세션이 없거나 이미 종료되었습니다.")
            existing = db.execute("SELECT * FROM question_attempts WHERE session_id=? AND question_id=?", (session_id, question["id"])).fetchone()
            if existing:
                if existing["selected_index"] != grade["selected_index"]:
                    raise ValueError("이미 제출한 문제의 답안을 변경할 수 없습니다.")
                return {"mastery": existing["mastery_after"], "replayed": True}
            old = db.execute("SELECT mastery FROM topic_mastery WHERE student_id=? AND topic=?", (student_id, topic)).fetchone()[0]
            last = db.execute("SELECT correct FROM question_attempts WHERE student_id=? AND topic=? ORDER BY attempt_id DESC LIMIT 1", (student_id, topic)).fetchone()
            repeated = bool(last and not last[0] and not grade["correct"])
            updated = update_mastery(old, grade["correct"], repeated)
            cursor = db.execute("""INSERT INTO question_attempts
                (student_id, session_id, question_id, topic, correct, selected_index, mastery_after, question_json, created_at)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?)""",
                (student_id, session_id, question["id"], topic, int(grade["correct"]), grade["selected_index"], updated, json.dumps(question, ensure_ascii=False), now()))
            db.execute("UPDATE topic_mastery SET mastery=? WHERE student_id=? AND topic=?", (updated, student_id, topic))
            if not grade["correct"]:
                db.execute("INSERT INTO wrong_answers(attempt_id) VALUES (?)", (cursor.lastrowid,))
            return {"mastery": updated, "replayed": False, "repeated_wrong": repeated}

    def save_analysis(self, session_id: str, question_id: str, analysis: dict) -> None:
        with self.connection() as db:
            db.execute("""UPDATE wrong_answers SET error_type=?, reason=?, recommended_action=?
                WHERE attempt_id=(SELECT attempt_id FROM question_attempts WHERE session_id=? AND question_id=?)""",
                (analysis["error_type"], analysis["reason"], analysis["recommended_action"], session_id, question_id))

    def finish_session(self, student_id: str, session_id: str, report: dict) -> None:
        with self.connection() as db:
            db.execute("UPDATE study_sessions SET completed_at=?, report_json=? WHERE session_id=? AND student_id=?",
                       (now(), json.dumps(report, ensure_ascii=False), session_id, student_id))

    def get_report(self, session_id: str) -> dict | None:
        with self.connection() as db:
            row = db.execute("SELECT report_json FROM study_sessions WHERE session_id=?", (session_id,)).fetchone()
            return json.loads(row[0]) if row and row[0] else None
