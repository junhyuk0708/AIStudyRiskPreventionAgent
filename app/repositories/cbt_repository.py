"""Append-only pilot events and durable, retryable understanding submissions."""
from contextlib import contextmanager
from datetime import datetime, timezone
import json
from pathlib import Path
import sqlite3
import uuid


def now():
    return datetime.now(timezone.utc).isoformat()


def encode(value):
    return json.dumps(value, ensure_ascii=False)


class CBTRepository:
    def __init__(self, path: Path):
        self.path = path
        path.parent.mkdir(parents=True, exist_ok=True)
        with self.connect() as db:
            db.executescript("""
                CREATE TABLE IF NOT EXISTS cbt_sessions (
                    id TEXT PRIMARY KEY, student TEXT NOT NULL, created_at TEXT NOT NULL,
                    finished_at TEXT, bank TEXT NOT NULL, current_question TEXT NOT NULL
                );
                CREATE TABLE IF NOT EXISTS cbt_events (
                    seq INTEGER PRIMARY KEY AUTOINCREMENT, session_id TEXT NOT NULL,
                    event_key TEXT NOT NULL, kind TEXT NOT NULL, created_at TEXT NOT NULL,
                    payload TEXT NOT NULL, UNIQUE(session_id, event_key)
                );
                CREATE TABLE IF NOT EXISTS cbt_checks (
                    id TEXT PRIMARY KEY, session_id TEXT NOT NULL, created_at TEXT NOT NULL,
                    question_id TEXT NOT NULL, prompt TEXT NOT NULL, answer TEXT NOT NULL,
                    trigger TEXT NOT NULL, status TEXT NOT NULL, started_at TEXT,
                    result TEXT, error TEXT
                );
                CREATE INDEX IF NOT EXISTS cbt_events_session ON cbt_events(session_id, seq);
                CREATE INDEX IF NOT EXISTS cbt_checks_session ON cbt_checks(session_id, created_at);
            """)
            if "topic" not in {row["name"] for row in db.execute("PRAGMA table_info(cbt_checks)")}:
                db.execute("ALTER TABLE cbt_checks ADD COLUMN topic TEXT")

    @contextmanager
    def connect(self):
        db = sqlite3.connect(self.path, timeout=10)
        db.row_factory = sqlite3.Row
        try:
            with db:
                yield db
        finally:
            db.close()

    def start(self, student, bank):
        student = student.strip()
        if not student or len(student) > 64:
            raise ValueError("학습자 이름을 1~64자로 입력해 주세요.")
        if not bank.questions:
            raise ValueError("시작할 문제가 없습니다. 학습 범위를 확인해 주세요.")
        session_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("INSERT INTO cbt_sessions VALUES (?, ?, ?, NULL, ?, ?)",
                       (session_id, student, now(), encode(bank.snapshot()), bank.questions[0]["id"]))
        return session_id

    def sessions(self, student):
        with self.connect() as db:
            return [dict(row) for row in db.execute(
                "SELECT id, created_at, finished_at FROM cbt_sessions WHERE student=? ORDER BY created_at DESC", (student.strip(),))]

    def session(self, session_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM cbt_sessions WHERE id=?", (session_id,)).fetchone()
        if not row:
            raise ValueError("학습 기록을 찾을 수 없습니다.")
        return {**dict(row), "bank": json.loads(row["bank"])}

    def events(self, session_id, kind=None):
        with self.connect() as db:
            rows = db.execute("SELECT * FROM cbt_events WHERE session_id=? ORDER BY seq", (session_id,))
            return [{**dict(row), "payload": json.loads(row["payload"])} for row in rows if kind is None or row["kind"] == kind]

    def append(self, session_id, kind, payload, key=None):
        with self.connect() as db:
            db.execute("INSERT OR IGNORE INTO cbt_events (session_id,event_key,kind,created_at,payload) VALUES (?,?,?,?,?)",
                       (session_id, key or uuid.uuid4().hex, kind, now(), encode(payload)))

    def attempts(self, session_id):
        return [event["payload"] for event in self.events(session_id, "answer")]

    def learner_attempts(self, student, limit=300):
        with self.connect() as db:
            rows = list(db.execute("""SELECT e.session_id,e.created_at,e.payload FROM cbt_events e
                JOIN cbt_sessions s ON s.id=e.session_id WHERE s.student=? AND e.kind='answer'
                ORDER BY e.seq DESC LIMIT ?""", (student.strip(), limit)))
        return [{**json.loads(r["payload"]), "session_id": r["session_id"], "created_at": r["created_at"]} for r in reversed(rows)]

    def save_attempt(self, session_id, result, seconds):
        qid = result["question_id"]
        with self.connect() as db:
            cursor = db.execute("INSERT OR IGNORE INTO cbt_events (session_id,event_key,kind,created_at,payload) VALUES (?,?,?,?,?)",
                                (session_id, f"answer:{qid}", "answer", now(), encode(result)))
            if cursor.rowcount:
                events = [(f"timing:{qid}", "grading_timing", {"question_id": qid, "seconds": seconds, "api_calls": 0})]
                for row in db.execute("SELECT payload FROM cbt_events WHERE session_id=? AND kind='practice_selected'", (session_id,)):
                    practice = json.loads(row["payload"])
                    if practice["question_id"] == qid:
                        events.append((f"practice-result:{practice['check_id']}", "practice_result",
                                       {**practice, "correct": result["correct"], "previously_seen": result["previously_seen"]}))
                for key, kind, payload in events:
                    db.execute("INSERT OR IGNORE INTO cbt_events (session_id,event_key,kind,created_at,payload) VALUES (?,?,?,?,?)",
                               (session_id, key, kind, now(), encode(payload)))
            stored = db.execute("SELECT payload FROM cbt_events WHERE session_id=? AND event_key=?", (session_id, f"answer:{qid}")).fetchone()
        return json.loads(stored["payload"])

    def seen_before(self, session_id, group):
        student = self.session(session_id)["student"]
        return group in self.seen_groups(student, exclude_session=session_id)

    def seen_groups(self, student, exclude_session=None):
        with self.connect() as db:
            rows = db.execute("""SELECT e.payload FROM cbt_events e JOIN cbt_sessions s ON s.id=e.session_id
                WHERE s.student=? AND e.kind='answer' AND (? IS NULL OR s.id<>?)""",
                (student.strip(), exclude_session, exclude_session))
            return {json.loads(row["payload"])["group"] for row in rows}

    def move(self, session_id, question_id):
        with self.connect() as db:
            db.execute("UPDATE cbt_sessions SET current_question=? WHERE id=? AND finished_at IS NULL", (question_id, session_id))

    def finish(self, session_id):
        with self.connect() as db:
            db.execute("UPDATE cbt_sessions SET finished_at=COALESCE(finished_at, ?) WHERE id=?", (now(), session_id))

    def submit_check(self, session_id, question_id, prompt, answer, trigger, topic=None):
        answer = answer.strip()
        if not answer or len(answer) > 1500:
            raise ValueError("판단 근거를 1~1,500자로 입력해 주세요.")
        check_id = uuid.uuid4().hex
        with self.connect() as db:
            db.execute("""INSERT INTO cbt_checks
                (id,session_id,created_at,question_id,prompt,answer,trigger,status,topic)
                VALUES (?,?,?,?,?,?,?,'pending',?)""",
                       (check_id, session_id, now(), question_id, prompt, answer, trigger, topic))
        return check_id

    def accept_practice(self, session_id, check_id, question):
        with self.connect() as db:
            db.execute("BEGIN IMMEDIATE")
            if db.execute("SELECT 1 FROM cbt_events WHERE session_id=? AND event_key=?",
                          (session_id, f"practice:{check_id}")).fetchone():
                return
            session = db.execute("SELECT * FROM cbt_sessions WHERE id=?", (session_id,)).fetchone()
            check = db.execute("SELECT * FROM cbt_checks WHERE id=? AND session_id=?", (check_id, session_id)).fetchone()
            if (not session or session["finished_at"] or not check or check["status"] != "ok"
                    or session["current_question"] != check["question_id"]):
                raise ValueError("현재 문제의 피드백에서 추천 문제를 선택해 주세요.")
            result, bank = json.loads(check["result"]), json.loads(session["bank"])
            if result["action"] != "practice_question" or result["question_id"] != question["id"]:
                raise ValueError("피드백에서 추천한 문항이 아닙니다.")
            pool = bank["questions"] + bank.get("practice_questions", [])
            if not any(q == question for q in pool):
                raise ValueError("저장된 문제은행에서 추천 문항을 찾을 수 없습니다.")
            used = {json.loads(r["payload"])["group"] for r in db.execute("""SELECT e.payload FROM cbt_events e
                JOIN cbt_sessions s ON s.id=e.session_id WHERE s.student=? AND e.kind='answer'""", (session["student"],))}
            if question["group"] in used:
                raise ValueError("이미 푼 문항입니다. 다른 문제를 추천받아 주세요.")
            added = not any(q["id"] == question["id"] for q in bank["questions"])
            if added:
                bank["questions"].append(question)
            db.execute("UPDATE cbt_sessions SET bank=?,current_question=? WHERE id=?",
                       (encode(bank), question["id"], session_id))
            payload = {"check_id": check_id, "question_id": question["id"], "from_question_id": check["question_id"],
                       "topic": check["topic"] or question["topic"], "added_to_scope": added}
            db.execute("INSERT INTO cbt_events (session_id,event_key,kind,created_at,payload) VALUES (?,?,?,?,?)",
                       (session_id, f"practice:{check_id}", "practice_selected", now(), encode(payload)))

    @staticmethod
    def _check(row):
        return {**dict(row), "result": json.loads(row["result"]) if row["result"] else None,
                "error": json.loads(row["error"]) if row["error"] else None}

    def checks(self, session_id):
        with self.connect() as db:
            return [self._check(row) for row in db.execute("SELECT * FROM cbt_checks WHERE session_id=? ORDER BY created_at", (session_id,))]

    def check(self, check_id):
        with self.connect() as db:
            row = db.execute("SELECT * FROM cbt_checks WHERE id=?", (check_id,)).fetchone()
        if not row:
            raise ValueError("이해 확인 답변을 찾을 수 없습니다.")
        return self._check(row)

    def claim_check(self, check_id):
        # Avoid duplicate API calls after a UI rerun; expired claims can be retried after a process restart.
        with self.connect() as db:
            cursor = db.execute("""UPDATE cbt_checks SET status='running', started_at=?, error=NULL
                WHERE id=? AND (status IN ('pending','error') OR
                    (status='running' AND julianday(started_at)<julianday('now','-2 minutes')))""", (now(), check_id))
            return cursor.rowcount == 1

    def complete_check(self, check_id, result=None, error=None):
        with self.connect() as db:
            db.execute("UPDATE cbt_checks SET status=?, result=?, error=? WHERE id=?",
                       ("ok" if result is not None else "error", encode(result) if result is not None else None,
                        encode(error) if error else None, check_id))

    def export(self, session_id):
        return {"session": self.session(session_id), "events": self.events(session_id), "checks": self.checks(session_id)}
