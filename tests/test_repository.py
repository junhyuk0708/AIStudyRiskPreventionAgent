from app.repositories.student_repository import SQLiteStudentRepository


def test_attempt_is_atomic_and_idempotent(tmp_path):
    repo = SQLiteStudentRepository(tmp_path / "students.db")
    repo.load("alice")
    repo.start_session("alice", "session", {})
    q = {"id": "q1", "topic": "rlhf", "question": "Q?"}
    grade = {"correct": False, "selected_index": 0}
    assert repo.record_attempt("alice", "session", q, grade)["mastery"] == .38
    assert repo.record_attempt("alice", "session", q, grade)["replayed"]
    assert repo.load("alice")["mastery_score"]["rlhf"] == .38
    assert len(repo.load("alice")["wrong_history"]) == 1
    q["id"] = "q2"
    assert repo.record_attempt("alice", "session", q, grade)["mastery"] == .21
    assert repo.load("bob")["mastery_score"]["rlhf"] == .5


def test_history_survives_repository_restart(tmp_path):
    path = tmp_path / "students.db"
    repo = SQLiteStudentRepository(path)
    repo.load("alice")
    repo.start_session("alice", "session", {})
    repo.record_attempt("alice", "session", {"id": "q", "topic": "rlhf"}, {"correct": True, "selected_index": 0})
    repo.finish_session("alice", "session", {"session_completed": True})
    restarted = SQLiteStudentRepository(path)
    assert restarted.load("alice")["mastery_score"]["rlhf"] == .6
    assert restarted.get_report("session")["session_completed"]
