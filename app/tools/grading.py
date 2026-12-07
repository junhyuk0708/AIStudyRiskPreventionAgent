import re
import unicodedata

from langchain_core.tools import tool


def parse_answer(answer: str) -> int:
    value = unicodedata.normalize("NFKC", str(answer)).strip().upper()
    if value in ("A", "B", "C", "D"):
        return ord(value) - ord("A")
    if re.fullmatch(r"[1-4](?:번)?", value):
        return int(value[0]) - 1
    raise ValueError("답안은 1~4 또는 A~D 중 하나로 입력하세요.")


@tool
def grade_answer_tool(question: dict, answer: str) -> dict:
    """4지선다 답안을 Python으로 채점한다. 입력 번호는 1부터 시작한다."""
    expected = question["answer_index"]
    if type(expected) is not int or not 0 <= expected < 4 or len(question["choices"]) != 4:
        raise ValueError("잘못된 문제 형식입니다.")
    selected = parse_answer(answer)
    return {
        "question_id": question["id"], "topic": question["topic"],
        "selected_index": selected, "answer_index": expected,
        "correct": selected == expected, "explanation": question["explanation"],
    }
