"""Deterministic grading for original CBT types; essays remain explicitly ungraded."""
import unicodedata


def validate_question(question):
    kind = question["type"]
    choices, answers = question["choices"], question["answer"]
    if not question["question"].strip() or not question["explanation"].strip():
        raise ValueError("질문 또는 해설이 비어 있습니다.")
    if not isinstance(choices, list) or not isinstance(answers, list) or not answers:
        raise ValueError("보기·정답 형식이 올바르지 않습니다.")
    if kind in {"single", "multi", "order"}:
        if not 2 <= len(choices) <= 10 or any(not isinstance(c, str) or not c.strip() for c in choices):
            raise ValueError("선택형 보기를 확인해 주세요.")
        if any(type(a) is not int or not 0 <= a < len(choices) for a in answers) or len(set(answers)) != len(answers):
            raise ValueError("선택형 정답을 확인해 주세요.")
        if kind == "single" and len(answers) != 1:
            raise ValueError("단일 선택형의 정답은 하나여야 합니다.")
        if kind == "order" and set(answers) != set(range(len(choices))):
            raise ValueError("순서 배열의 정답에는 각 보기가 한 번씩 있어야 합니다.")
    elif kind in {"short", "essay"}:
        if choices or any(not isinstance(a, str) or not a.strip() for a in answers):
            raise ValueError("서술·단답형의 정답을 확인해 주세요.")
    else:
        raise ValueError("지원하지 않는 문항 유형입니다.")


def normalized_answer(text):
    return "".join(unicodedata.normalize("NFKC", text).casefold().split())


def answer_text(question):
    kind = question.get("type", "single")
    answers = question.get("answer", [question.get("answer_index")])
    if kind in {"short", "essay"}:
        return " / ".join(answers)
    joiner = " → " if kind == "order" else ", "
    return joiner.join(f"{a + 1}번 · {question['choices'][a]}" for a in answers)


def grade_answer(question, selected):
    kind = question.get("type", "single")
    answers = question.get("answer", [question.get("answer_index")])
    choices = question["choices"]
    if kind == "single":
        if type(selected) is not int or not 0 <= selected < len(choices):
            raise ValueError("보기를 하나 선택해 주세요.")
        correct, text = selected == answers[0], choices[selected]
    elif kind in {"multi", "order"}:
        if (not isinstance(selected, list) or not selected or any(type(a) is not int or not 0 <= a < len(choices) for a in selected)
                or len(set(selected)) != len(selected)):
            raise ValueError("보기를 중복 없이 선택해 주세요.")
        if kind == "order" and set(selected) != set(range(len(choices))):
            raise ValueError("모든 보기의 순서를 한 번씩 지정해 주세요.")
        if kind == "multi":
            selected = sorted(selected)
            correct = set(selected) == set(answers)
        else:
            correct = selected == answers
        text = (" → " if kind == "order" else ", ").join(choices[a] for a in selected)
    elif kind in {"short", "essay"}:
        if not isinstance(selected, str) or not selected.strip() or len(selected) > 6000:
            raise ValueError("답안을 1~6,000자로 입력해 주세요.")
        selected = selected.strip()
        text = selected
        correct = None if kind == "essay" else normalized_answer(selected) in {normalized_answer(a) for a in answers}
    else:
        raise ValueError("지원하지 않는 문항 유형입니다.")
    return {"selected": selected, "selected_text": text, "correct": correct,
            "grading": "self_review" if kind == "essay" else "automatic"}
