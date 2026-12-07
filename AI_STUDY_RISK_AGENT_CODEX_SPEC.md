# AI 학습 리스크 진단 및 맞춤형 보충 학습 Agent — Codex 구현 명세

## 0. Codex에게 주는 최우선 지시

이 문서를 기준으로 현재 VS Code 워크스페이스에 **실제로 실행 가능한 프로젝트**를 구현한다.

기존 참고 코드가 있다면 우선 분석하고 재사용한다. 특히 현재 코드베이스/노트북에 구현되어 있는 다음 패턴을 교육 도메인으로 리팩터링한다.

- LangGraph `StateGraph`
- `MessagesState` / 사용자 상태 관리
- `@tool` 기반 Tool 호출
- ChromaDB + Embedding 기반 RAG
- `MemorySaver` 기반 대화 메모리
- 조건 분기와 반복 루프
- Tool 호출 로그 기반 Agent Evaluation
- 중요한 정책/조건을 LLM 프롬프트가 아니라 Python 코드로 강제하는 Guardrail

현재 참고 코드의 고객센터 예제(`정책 검색 → 주문 조회 → 쿠폰 발급`)를 단순 복사하지 말고, 아래의 **학습 리스크 진단 → 검색 → 설명 → 문제 → 채점 → 오답 분석 → 재학습** 도메인으로 완전히 교체한다.

작업 중 모호한 부분이 있어도 핵심 구현을 멈추지 말고, 합리적인 기본값으로 진행한 뒤 README에 결정 사항을 기록한다.

---

# 1. 프로젝트 목표

## 프로젝트명

**LangGraph 기반 AI 학습 리스크 진단 및 맞춤형 보충 학습 Agent**

영문 프로젝트명:

`AI Study Risk Prevention Agent`

권장 repository/package 이름:

`study-risk-agent`

## 한 줄 설명

강의자료와 문제은행을 RAG로 검색하고, 학습자의 오답 이력과 주제별 이해도를 분석하여 취약 영역을 탐지한 뒤 **설명 → 문제 출제 → 채점 → 오답 분석 → 재학습**을 반복하는 LangGraph 기반 개인화 학습 Agent를 구현한다.

## 프로젝트 배경

반 친구들의 AI 시험 대비를 도우며 반복적으로 수행했던 다음 작업을 시스템화하는 것이 목적이다.

1. 강의자료 정리
2. 시험 핵심 개념 추출
3. 문제 생성
4. 풀이 결과 확인
5. 오답 원인 분석
6. 부족한 개념 재설명
7. 변형 문제 재출제
8. 취약 영역 최종 리포트

즉, 단순 질의응답 챗봇이 아니라 **학습 상태를 추적하고 다음 행동을 결정하는 Agent**를 만든다.

---

# 2. 핵심 사용자 시나리오

최소한 아래 시나리오는 end-to-end로 동작해야 한다.

### 시나리오 A — 취약 개념 진단

사용자:

> 내 AI 시험 대비 상태를 진단해줘.

Agent:

1. 사용자 학습 이력 조회
2. 주제별 mastery 계산
3. risk score 계산
4. 가장 위험한 1~3개 주제 선정
5. 우선 학습 순서를 제안

### 시나리오 B — 개념 보충 학습

사용자:

> Top-K와 Top-P 차이를 잘 모르겠어.

Agent:

1. 강의자료 검색
2. 관련 근거 chunk 확보
3. 검색 근거 기반으로 짧게 설명
4. 핵심 비교표 제공
5. 해당 개념 문제 1개 출제

### 시나리오 C — 오답 후 자동 재학습

사용자가 문제를 틀리면:

1. 정답 여부 계산
2. 오답 유형 분석
3. 해당 topic mastery 감소/보정
4. 관련 자료 재검색
5. 더 쉬운 설명 또는 비교 설명 제공
6. 동일 문제를 그대로 반복하지 않고 변형 문제 생성
7. 다시 채점
8. 기준 mastery 도달 시 다음 주제로 이동

### 시나리오 D — 최종 리포트

학습 세션 종료 시:

- 전체 risk score
- 주제별 mastery
- 반복 오답 주제
- 오답 유형 분포
- 학습 전/후 변화
- 다음 복습 우선순위

을 반환한다.

---

# 3. 반드시 구현할 Agent 아키텍처

단순한 `create_agent()` 한 개로 모든 판단을 맡기지 않는다.

**명시적인 LangGraph StateGraph + 조건 분기**를 중심으로 구현한다.

권장 흐름:

```mermaid
flowchart TD
    A[START] --> B[load_student]
    B --> C[diagnose]
    C --> D{risk_router}

    D -->|취약 주제 있음| E[retrieve_material]
    D -->|취약 주제 없음| N[generate_report]

    E --> F[explain]
    F --> G[generate_quiz]
    G --> H[wait_for_answer]
    H --> I[grade]
    I --> J[update_mastery]
    J --> K{mastery_router}

    K -->|기준 미달| L[analyze_wrong]
    L --> E

    K -->|통과| M{remaining_topics}
    M -->|있음| E
    M -->|없음| N

    N --> O[END]
```

중요:

- LLM이 모든 흐름을 자유롭게 결정하게 하지 않는다.
- **점수, 통과/실패, 위험도, 반복 횟수 제한은 Python 코드로 결정**한다.
- LLM은 설명, 문제 생성, 오답 원인 해석 등 자연어 기반 작업에 집중한다.

---

# 4. StudyState 설계

기존 `MessagesState` 개념을 활용하되 학습 상태를 확장한다.

권장 구조:

```python
from typing import TypedDict
from langgraph.graph import MessagesState

class StudyState(MessagesState):
    student_id: str
    current_topic: str | None
    weak_topics: list[str]
    topic_queue: list[str]

    mastery_score: dict[str, float]
    risk_score: float

    correct_count: int
    wrong_count: int
    attempt_count: int

    current_question: dict | None
    last_answer: str | None
    last_grade: dict | None

    wrong_history: list[dict]
    retrieved_docs: list[dict]
    learning_log: list[dict]

    session_completed: bool
```

필요하다면 reducer 또는 별도 타입을 사용해 로그가 덮어써지지 않고 누적되게 한다.

---

# 5. RAG

## 목적

LLM 자체 지식만으로 시험 범위를 설명하지 않는다.

**프로젝트에 적재된 실제 강의자료 / 학습자료 / 문제은행을 우선 근거로 사용**한다.

## 데이터 디렉터리

다음 구조를 만든다.

```text
data/
├── materials/
│   ├── pdf/
│   └── markdown/
├── questions/
│   └── seed_questions.json
├── students/
│   └── sample_student.json
└── chroma/
```

## 지원 파일

최소:

- `.pdf`
- `.md`
- `.txt`

PDF loader는 `pypdf` 또는 LangChain의 호환 loader를 사용한다.

## chunk metadata

모든 chunk에 최소한 다음 metadata를 저장한다.

```python
{
    "source": "파일명",
    "page": 99,
    "topic": "prompt_engineering"
}
```

`topic`을 자동 추론하기 어렵다면 처음에는 `unknown`을 허용한다.

## 기본 설정

초기값:

```text
chunk_size = 700~1000
chunk_overlap = 100~150
retriever k = 4
embedding = text-embedding-3-small
```

현재 환경에서 OpenAI-compatible API가 이미 동작하면 기존 연결 방식을 재사용한다.

`.env`의 실제 키를 절대 코드나 README에 적지 않는다.

환경변수는 우선 다음을 지원한다.

```text
OPENAI_API_KEY=
OPENAI_BASE_URL=
```

게이트웨이 사용 시 기존 코드베이스의 OpenAI-compatible base URL 설정 방식을 우선 보존한다.

---

# 6. 필수 Tool

최소 다음 Tool을 구현한다.

## 6.1 `search_learning_material_tool`

```python
@tool
def search_learning_material_tool(query: str, topic: str | None = None) -> str:
    """강의자료에서 특정 개념과 관련된 근거를 검색한다."""
```

반환에는 가능하면 출처도 포함한다.

예:

```text
[Source: 2-2_텍스트 파운데이션 모델.pdf, page 75]
Top-P Sampling은 ...
```

## 6.2 `get_student_history_tool`

```python
@tool
def get_student_history_tool(student_id: str) -> dict:
    """학습자의 이전 풀이 결과, 오답, 주제별 mastery를 조회한다."""
```

## 6.3 `generate_quiz_tool`

```python
@tool
def generate_quiz_tool(
    topic: str,
    difficulty: str,
    retrieved_context: str,
    exclude_question_ids: list[str] | None = None,
) -> dict:
    """검색 근거를 기반으로 새로운 문제를 생성한다."""
```

최소 문제 형식:

- 객관식 4지선다
- 정답
- 간단한 해설
- source
- difficulty
- topic

## 6.4 `grade_answer_tool`

객관식은 LLM이 아니라 **Python deterministic logic**으로 채점한다.

```python
@tool
def grade_answer_tool(question: dict, answer: str) -> dict:
    """사용자 답안을 deterministic하게 채점한다."""
```

## 6.5 `analyze_wrong_answer_tool`

오답 유형을 아래 범주 중 하나 이상으로 구조화한다.

```text
concept_gap
concept_confusion
condition_missed
calculation_error
careless_mistake
unknown
```

출력 예:

```json
{
  "error_type": "concept_confusion",
  "reason": "Top-K와 Top-P의 후보 선택 기준을 반대로 이해함",
  "recommended_action": "두 개념 비교 설명 후 변형 문제 출제"
}
```

## 6.6 `update_mastery_tool`

mastery 계산은 **LLM에게 맡기지 않는다.**

Python 코드로만 처리한다.

---

# 7. Mastery / Risk Engine

이 프로젝트의 차별점이다.

## 7.1 Mastery

주제별 mastery는 `0.0 ~ 1.0` 범위로 관리한다.

MVP에서는 단순하고 설명 가능한 공식을 사용한다.

예시:

```python
new_mastery = clip(
    old_mastery
    + correct_bonus
    - wrong_penalty
    - repeated_wrong_penalty,
    0.0,
    1.0,
)
```

권장 기본값:

```text
correct_bonus = +0.10
wrong_penalty = -0.12
repeated_wrong_penalty = -0.05
```

초기 mastery가 없으면 `0.5`에서 시작한다.

설정값은 `config.py`로 분리한다.

## 7.2 Risk Score

다음과 같이 **설명 가능한 rule-based risk score**를 구현한다.

```python
risk_score = (
    0.50 * (1 - recent_accuracy)
    + 0.30 * weak_topic_ratio
    + 0.20 * repeated_error_ratio
)
```

모든 입력 값은 `0~1`로 정규화한다.

기본 threshold:

```text
risk < 0.30          : stable
0.30 <= risk < 0.60 : review
risk >= 0.60        : high_risk
```

이 수치들은 실험용 기본값임을 README에 명시하고, config에서 수정 가능하게 한다.

## 7.3 Mastery 통과 기준

```text
mastery >= 0.75
```

이면 해당 주제를 1차 통과로 본다.

단, 한 주제에서 무한 반복하지 않도록:

```text
MAX_TOPIC_ATTEMPTS = 4
```

를 강제한다.

초과하면 리포트에 `needs_manual_review`를 남기고 다음 주제로 이동한다.

---

# 8. 난이도 Adaptive Logic

다음 규칙을 Python 코드로 구현한다.

```text
mastery < 0.40       -> basic
0.40 <= mastery < .7 -> intermediate
mastery >= 0.70      -> advanced
```

오답 시:

- 같은 문제를 그대로 다시 내지 않는다.
- 같은 개념에서 더 쉬운 표현/비교 문제/변형 문제를 낸다.
- `exclude_question_ids` 또는 질문 fingerprint를 이용해 중복을 방지한다.

정답이 연속되면 난이도를 한 단계 높일 수 있다.

---

# 9. 설명 생성 규칙

`explain` 노드는 검색된 문서를 기반으로 답한다.

System prompt 핵심 규칙:

```text
- 검색된 강의자료를 우선 근거로 사용한다.
- 시험 범위라고 확인되지 않은 내용을 임의로 시험 범위라고 말하지 않는다.
- 근거가 부족하면 부족하다고 명시한다.
- 설명은 먼저 핵심을 3~6문장으로 짧게 제공한다.
- 필요하면 비교표/예시를 사용한다.
- 답변 끝에는 출처 파일명/페이지를 표시한다.
```

사용자에게 LLM의 숨겨진 chain-of-thought를 노출하지 않는다.

내부적으로 Tool 사용 로그는 남겨도 되지만 `Thought:` 형태의 비공개 추론 텍스트를 출력하지 않는다.

---

# 10. Memory / 학습 이력

두 종류를 구분한다.

## 10.1 대화 메모리

LangGraph `MemorySaver` 또는 현재 코드베이스와 호환되는 checkpointer를 사용한다.

`thread_id`는 기본적으로 `student_id + session_id` 조합으로 만든다.

## 10.2 장기 학습 상태

MVP에서는 JSON 또는 SQLite 중 하나를 사용한다.

권장: SQLite

최소 테이블 또는 모델:

```text
students
study_sessions
topic_mastery
question_attempts
wrong_answers
```

단, 구현 복잡도가 지나치게 커지면 1차 버전은 JSON repository로 시작해도 된다.

Repository interface를 분리해 나중에 SQLite로 바꿀 수 있게 한다.

---

# 11. Guardrail

기존 고객센터 코드의 핵심 철학인 **"안전/정책은 프롬프트가 아니라 코드로 강제"**를 유지한다.

학습 프로젝트에서는 다음을 코드로 강제한다.

1. 객관식 정답 판정
2. mastery 계산
3. risk score 계산
4. mastery threshold
5. 최대 반복 횟수
6. 동일 question id 재출제 금지
7. 검색 근거가 하나도 없는데 `source_grounded=True` 처리 금지
8. API key 로그 출력 금지

---

# 12. Agent Evaluation

기존 코드의 Tool trajectory 평가 아이디어를 반드시 살린다.

단순히 최종 답변만 평가하지 말고 **Agent가 올바른 과정을 거쳤는지** 검사한다.

## 12.1 로그 구조

각 node/tool 실행마다 구조화 로그를 남긴다.

예:

```json
{
  "timestamp": "...",
  "node": "retrieve_material",
  "tool": "search_learning_material_tool",
  "topic": "top_p_sampling",
  "input": "Top-P Sampling",
  "status": "success"
}
```

## 12.2 평가 항목

### A. Retrieval Grounding

개념 설명 또는 문제 생성 전에 자료 검색이 이루어졌는가?

```python
retrieval_grounding: bool
```

### B. Learning Flow Compliance

권장 순서:

```text
diagnose
-> retrieve
-> explain
-> generate_quiz
-> grade
-> update_mastery
```

순서 준수율을 `0.0~1.0`으로 계산한다.

### C. Adaptive Behavior

오답 후:

- analyze_wrong 수행 여부
- retrieve 재수행 여부
- 동일 question 반복 여부

를 검사한다.

### D. Risk Engine Correctness

동일 입력에 대해 deterministic risk score가 기대값과 일치하는지 unit test한다.

### E. Task Completion

세션 종료 시:

- 리포트 생성
- mastery 저장
- session_completed 기록

이 모두 충족되었는지 확인한다.

## 12.3 평가 결과 예시

```json
{
  "retrieval_grounding": true,
  "learning_flow_score": 1.0,
  "adaptive_behavior": true,
  "duplicate_question_rate": 0.0,
  "task_completion": true
}
```

---

# 13. 테스트

`pytest`를 사용한다.

## 반드시 작성할 unit test

```text
1. test_risk_score_low_risk
2. test_risk_score_high_risk
3. test_mastery_increases_on_correct
4. test_mastery_decreases_on_wrong
5. test_repeated_wrong_has_extra_penalty
6. test_quiz_answer_grading_is_deterministic
7. test_max_topic_attempts_guard
8. test_duplicate_question_guard
9. test_report_generation_without_llm
```

## Agent integration test

API key가 있을 때만 실행되는 integration test를 분리한다.

예:

```text
pytest -m integration
```

API가 없는 일반 unit test에서는 LLM 호출을 mock/fake 처리하여 테스트가 통과해야 한다.

---

# 14. 샘플 데이터

실제 학습자료가 workspace에 아직 없다면 프로젝트가 동작하도록 최소 샘플 데이터를 제공한다.

## 예시 topic

```text
prompt_engineering
transformer
rlhf
decoding
top_k_top_p
llm_evaluation
```

## sample student

```json
{
  "student_id": "demo",
  "mastery_score": {
    "prompt_engineering": 0.82,
    "transformer": 0.68,
    "rlhf": 0.38,
    "decoding": 0.55,
    "top_k_top_p": 0.42,
    "llm_evaluation": 0.35
  },
  "recent_accuracy": 0.58,
  "wrong_history": []
}
```

실제 자료가 추가되면 seed data를 자동/수동으로 교체할 수 있게 한다.

---

# 15. 권장 프로젝트 구조

```text
study-risk-agent/
├── app/
│   ├── __init__.py
│   ├── config.py
│   ├── state.py
│   ├── graph.py
│   ├── prompts.py
│   ├── cli.py
│   ├── streamlit_app.py
│   │
│   ├── nodes/
│   │   ├── diagnose.py
│   │   ├── retrieve.py
│   │   ├── explain.py
│   │   ├── quiz.py
│   │   ├── grade.py
│   │   ├── wrong_analysis.py
│   │   ├── mastery.py
│   │   └── report.py
│   │
│   ├── tools/
│   │   ├── retrieval.py
│   │   ├── student.py
│   │   ├── quiz.py
│   │   └── grading.py
│   │
│   ├── services/
│   │   ├── rag.py
│   │   ├── risk_engine.py
│   │   ├── mastery_engine.py
│   │   ├── question_dedup.py
│   │   └── evaluation.py
│   │
│   └── repositories/
│       └── student_repository.py
│
├── data/
│   ├── materials/
│   │   ├── pdf/
│   │   └── markdown/
│   ├── questions/
│   ├── students/
│   └── chroma/
│
├── skills/
│   ├── concept_explanation/
│   │   └── SKILL.md
│   ├── quiz_generation/
│   │   └── SKILL.md
│   ├── wrong_answer_analysis/
│   │   └── SKILL.md
│   └── exam_review/
│       └── SKILL.md
│
├── scripts/
│   ├── build_index.py
│   └── run_demo.py
│
├── tests/
│   ├── test_risk_engine.py
│   ├── test_mastery_engine.py
│   ├── test_grading.py
│   ├── test_guards.py
│   ├── test_evaluation.py
│   └── test_agent_integration.py
│
├── .env.example
├── .gitignore
├── requirements.txt
├── README.md
└── pyproject.toml
```

현재 repository 구조가 이미 있다면 무리하게 전부 갈아엎지 말고, 이 구조를 기준으로 자연스럽게 통합한다.

---

# 16. Agent Skills

재사용 가능한 학습 전략은 `SKILL.md`로 분리한다.

## `skills/concept_explanation/SKILL.md`

규칙:

```text
- 검색된 강의자료를 근거로 설명
- 핵심 정의 -> 차이점 -> 예시 순서
- 3~6문장 우선
- 사용자가 이해하지 못하면 더 쉬운 버전으로 재설명
```

## `skills/quiz_generation/SKILL.md`

```text
- 검색된 자료 범위에서 문제 생성
- 4지선다
- 정답 1개
- 그럴듯한 오답 3개
- 동일/거의 동일 문제 재생성 금지
- topic / difficulty / source 포함
```

## `skills/wrong_answer_analysis/SKILL.md`

```text
- 오답을 concept_gap / concept_confusion / condition_missed /
  calculation_error / careless_mistake / unknown 중 하나로 분류
- 비난하거나 장황하게 설명하지 않음
- 다음 학습 행동을 1개 추천
```

## `skills/exam_review/SKILL.md`

```text
- risk가 높은 topic부터 처리
- mastery 0.75 이상은 우선순위를 낮춤
- 동일 topic 최대 4회
- 종료 시 다음 복습 우선순위 출력
```

Skill 파일은 문서로만 존재하지 말고, 프롬프트/노드에서 읽어 재사용할 수 있게 간단한 loader를 구현한다.

---

# 17. UI

핵심 Agent가 먼저 완성된 뒤 간단한 Streamlit UI를 추가한다.

MVP 화면:

## 좌측

- student 선택
- 현재 risk score
- topic별 mastery progress bar

## 중앙

- Agent 설명
- 현재 문제
- 답안 선택 버튼
- 제출

## 하단

- 오답 분석
- 근거 출처
- session report

UI가 Agent 핵심 로직과 강하게 결합되지 않게 한다.

---

# 18. CLI

UI와 별개로 반드시 CLI에서도 실행 가능해야 한다.

예:

```bash
python -m app.cli --student demo
```

또는:

```bash
python scripts/run_demo.py
```

CLI demo는 최소 다음 흐름을 보여준다.

```text
1. student 로드
2. risk 진단
3. 취약 주제 선택
4. 관련 자료 검색
5. 문제 출제
6. 사용자가 답 입력
7. 채점
8. mastery 업데이트
9. 오답이면 재학습
10. 최종 리포트
```

---

# 19. README에 반드시 포함할 내용

README는 포트폴리오 공개를 전제로 작성한다.

## 섹션

```text
1. 프로젝트 소개
2. 문제 정의
3. 왜 Agent가 필요한가
4. Architecture
5. LangGraph Workflow
6. RAG
7. Risk / Mastery Engine
8. Adaptive Learning Loop
9. Agent Evaluation
10. Demo
11. 실행 방법
12. 테스트
13. 프로젝트 구조
14. 향후 개선
```

README 핵심 문장 예시:

> 단순한 학습 챗봇이 아니라 학습자의 상태를 State로 관리하고, 오답 결과에 따라 다음 학습 행동을 조건부로 결정하는 LangGraph 기반 학습 Agent입니다.

> LLM은 설명·문제 생성·오답 해석에 사용하고, 점수·위험도·통과 기준·반복 제한은 Python 코드로 분리해 재현성과 제어 가능성을 확보했습니다.

> 최종 답변뿐 아니라 Tool/Node trajectory를 기록해 Retrieval 수행 여부, 학습 순서 준수, Adaptive Loop 동작 여부를 평가합니다.

### 성과 관련 주의

실제 사용 데이터/로그가 없는 수치는 임의로 만들지 않는다.

프로젝트의 기술적 평가 수치와 과거 학습지원 성과를 혼합해서 인과관계처럼 표현하지 않는다.

---

# 20. 의존성

필요 최소 패키지 예시:

```text
langgraph
langchain-core
langchain-openai
langchain-chroma
langchain-text-splitters
chromadb
pypdf
python-dotenv
pydantic
streamlit
pytest
```

현재 코드베이스의 설치 버전과 충돌하지 않도록 먼저 현재 환경/requirements를 확인한 후 호환 버전을 확정한다.

기존 프로젝트에 이미 동작하는 패키지 버전이 있으면 그것을 우선한다.

---

# 21. 설정 파일

`app/config.py`에 magic number를 모은다.

예:

```python
DEFAULT_MASTERY = 0.50
MASTERY_PASS_THRESHOLD = 0.75
CORRECT_BONUS = 0.10
WRONG_PENALTY = 0.12
REPEATED_WRONG_PENALTY = 0.05
MAX_TOPIC_ATTEMPTS = 4

RISK_STABLE_THRESHOLD = 0.30
RISK_HIGH_THRESHOLD = 0.60

RETRIEVER_K = 4
CHUNK_SIZE = 800
CHUNK_OVERLAP = 120
```

---

# 22. 구현 우선순위

한 번에 UI부터 만들지 않는다.

## Phase 1 — Core

1. repository 구조 확인
2. config / state
3. risk engine
4. mastery engine
5. deterministic grading
6. unit test

## Phase 2 — RAG

1. loader
2. chunking
3. Chroma index
4. retrieval tool
5. source metadata

## Phase 3 — LangGraph

1. nodes 구현
2. router 구현
3. 재학습 loop
4. Memory/checkpointer
5. max attempts guard

## Phase 4 — Evaluation

1. execution log
2. trajectory 평가
3. integration test

## Phase 5 — Demo

1. CLI
2. Streamlit
3. README
4. Mermaid diagram

각 Phase가 끝날 때마다 테스트를 실행한다.

---

# 23. 완료 조건 (Definition of Done)

아래가 전부 만족되어야 완료로 본다.

- [ ] 프로젝트가 clean environment에서 실행 가능하다.
- [ ] `.env.example`이 있고 실제 secret은 repository에 없다.
- [ ] PDF/MD 자료를 Chroma에 index할 수 있다.
- [ ] 자료 검색 결과에 source/page metadata가 포함된다.
- [ ] `StudyState`가 학생별 mastery와 wrong history를 유지한다.
- [ ] risk score가 deterministic하게 계산된다.
- [ ] objective answer grading이 deterministic하다.
- [ ] 취약 topic을 자동 선택한다.
- [ ] 설명 전에 retrieval을 수행한다.
- [ ] 문제 생성 후 답을 채점한다.
- [ ] 오답이면 wrong analysis 후 재학습 loop로 진입한다.
- [ ] 동일 문제 반복 방지 로직이 있다.
- [ ] topic별 최대 반복 횟수가 강제된다.
- [ ] mastery 통과 시 다음 topic으로 이동한다.
- [ ] 최종 report를 생성한다.
- [ ] execution/tool logs가 남는다.
- [ ] trajectory evaluation 결과를 생성할 수 있다.
- [ ] unit test가 통과한다.
- [ ] API key 없이도 핵심 rule/unit test는 실행된다.
- [ ] CLI demo가 동작한다.
- [ ] Streamlit demo가 동작한다.
- [ ] README에 architecture와 실행법이 정리되어 있다.

---

# 24. Codex 작업 방식

다음 순서로 진행한다.

1. **먼저 현재 repository와 참고 notebook/code를 읽고 구조를 요약한다.**
2. 기존에서 재사용할 코드와 버릴 코드를 구분한다.
3. 구현 계획을 짧게 제시한다.
4. 바로 Phase 1부터 코드 작성에 들어간다.
5. 각 Phase마다 테스트를 실행한다.
6. 오류가 나면 원인을 수정한 후 다시 테스트한다.
7. 테스트가 통과한 뒤 다음 Phase로 이동한다.
8. 사용자의 추가 확인을 기다리느라 구현을 중단하지 않는다.
9. 기존 동작을 불필요하게 깨뜨리지 않는다.
10. 마지막에 변경 파일, 실행법, 테스트 결과, 남은 개선사항을 요약한다.

---

# 25. 최종 산출물

Codex는 최종적으로 다음을 남긴다.

```text
1. 실행 가능한 LangGraph Study Agent
2. RAG index pipeline
3. Risk/Mastery Engine
4. Adaptive quiz loop
5. Student memory/history
6. Agent trajectory evaluation
7. CLI demo
8. Streamlit demo
9. pytest test suite
10. README + Mermaid architecture
11. 4개의 SKILL.md
12. .env.example / requirements / gitignore
```

---

# 26. 최종 확인용 데모 시나리오

구현 완료 후 `demo` student로 아래 상황을 재현한다.

초기 상태 예시:

```text
prompt_engineering : 0.82
transformer        : 0.68
rlhf               : 0.38
sampling           : 0.42
llm_evaluation     : 0.35
```

기대 동작:

```text
1. Agent가 high-risk topic으로 llm_evaluation 또는 rlhf를 선택
2. 관련 강의자료 RAG 검색
3. 검색 근거 기반 설명
4. basic/intermediate 문제 출제
5. 일부러 오답 입력
6. 오답 유형 분석
7. mastery 하향 또는 유지
8. 관련 자료 재검색
9. 더 쉬운/변형 문제 출제
10. 정답 입력
11. mastery 상승
12. 다음 취약 topic 이동 또는 최종 report 생성
```

마지막으로 execution log와 evaluation 결과를 함께 출력한다.

예:

```json
{
  "retrieval_grounding": true,
  "learning_flow_score": 1.0,
  "adaptive_behavior": true,
  "duplicate_question_rate": 0.0,
  "task_completion": true
}
```

이 데모가 재현되면 1차 버전 완료다.
