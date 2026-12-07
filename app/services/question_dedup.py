from difflib import SequenceMatcher
import hashlib
import re
import unicodedata


class DuplicateQuestionError(ValueError):
    pass


def normalize_question(text: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", text).casefold())


def fingerprint(question: dict) -> str:
    return hashlib.sha256(normalize_question(question["question"]).encode()).hexdigest()


def ensure_unique(question: dict, used: list[dict], excluded_ids: list[str] | None = None) -> None:
    if str(question["id"]) in set(excluded_ids or []):
        raise DuplicateQuestionError("이미 출제한 문제입니다.")
    normalized = normalize_question(question["question"])
    for previous in used:
        if question["id"] == previous["id"] or SequenceMatcher(None, normalized, normalize_question(previous["question"])).ratio() >= .9:
            raise DuplicateQuestionError("동일하거나 거의 같은 문제입니다.")
