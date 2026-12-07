import json

from langchain_core.tools import tool

from app.tools.grading import grade_answer_tool


def create_tools(repository, index, content) -> dict:
    @tool
    def search_learning_material_tool(query: str, topic: str | None = None) -> str:
        """강의자료를 검색하고 source/page가 포함된 JSON 근거를 반환한다."""
        return json.dumps(index.search(query, topic), ensure_ascii=False)

    @tool
    def get_student_history_tool(student_id: str) -> dict:
        """학습자의 mastery, 오답 이력, 이전 풀이를 조회한다."""
        return repository.load(student_id)

    @tool
    def generate_quiz_tool(topic: str, difficulty: str, retrieved_context: str,
                           exclude_question_ids: list[str] | None = None, used_questions: list[dict] | None = None,
                           learning_goal: str = "") -> dict:
        """검색 근거 JSON을 기반으로 중복 없는 4지선다 문제를 출제한다."""
        return content.quiz(topic, difficulty, json.loads(retrieved_context), used_questions or [], exclude_question_ids or [], learning_goal)

    @tool
    def analyze_wrong_answer_tool(question: dict, grade: dict, retrieved_docs: list[dict]) -> dict:
        """오답 원인을 허용된 범주로 구조화하고 다음 학습 행동을 추천한다."""
        return content.analyze_wrong(question, grade, retrieved_docs)

    @tool
    def update_mastery_tool(student_id: str, session_id: str, question: dict, grade: dict) -> dict:
        """Python mastery 공식을 적용하고 풀이 이력과 점수를 원자적으로 저장한다."""
        return repository.record_attempt(student_id, session_id, question, grade)

    return {t.name: t for t in [search_learning_material_tool, get_student_history_tool, generate_quiz_tool,
                                grade_answer_tool, analyze_wrong_answer_tool, update_mastery_tool]}
