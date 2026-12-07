# AI Study Risk Prevention Agent

기존 학습자료와 문제은행으로 빠르게 문제를 풀고, 학습자가 요청하면 **판단 근거를 해석해 추가 질문·보충자료·다른 문제를 선택하는 LangGraph 학습 Agent**입니다. Streamlit의 기본 화면은 `CBT · 이해 확인`이며, 기존 생성형 학습 흐름은 `기존 Agent 실험` 메뉴와 CLI에서 사용할 수 있습니다.

## 교재 검색 실험

같은 문항에서 벡터 검색과 BM25가 찾아온 교재 구절을 확인하고, 두 순위를 RRF로 합쳤을 때 어느 근거가 상위 5개에 새로 들어오거나 빠지는지 비교합니다. 기존 CBT 10문항과 교재에서 별도로 작성한 100문항의 실측 결과는 Streamlit의 **교재 검색 실험**에서 볼 수 있습니다. [측정 조건, 문항 사례와 재현 명령](docs/retrieval-evaluation.md)

## 공개 범위

교육과정 강의자료(PDF·OCR 캐시), 원본 문제은행, 학습노트, 교재 문구를 인용한 검색 평가 정답셋은 저작권 때문에 이 저장소에 포함하지 않았습니다. 공개본은 직접 작성한 데모 문항 24개·보충자료 6개·샘플 학생 데이터로 바로 실행되며, 원본 자료가 필요한 기능은 샘플로 대체하거나 안내 메시지를 표시합니다. 아래 수치는 원본 자료가 있는 로컬 환경에서 측정한 결과입니다.

## CBT 문제은행 · 이해 확인

`ChatGPT_result`의 원본684 CBT HTML에서 **684문항 전체**를 읽습니다. 단일 선택 647개, 복수 선택 4개, 순서 배열 1개, 단답 6개, 서술 26개를 지원합니다. HTML의 JavaScript는 실행하지 않습니다. 원본 자료가 없는 체크아웃에서는 구분해서 표시한 샘플 4문항을 사용합니다.

**AI 이해 확인을 기존 개념 카드가 연결된 201문항·57개 토픽으로 확장했습니다.** 제공된 HTML의 문항–토픽 연결표와 개념 카드를 사용하며, 토픽을 임의로 추정하지 않습니다. 나머지 483문항은 기본 풀이·채점·해설을 제공합니다. 서술형도 연결 자료가 있으면 풀이 근거 피드백을 요청할 수 있지만, 자동 정오 판정이나 정답 수에는 포함하지 않습니다. 연결 범위와 피드백 품질 검증 범위는 다릅니다.

Git Bash에서 실행합니다.

```bash
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

브라우저에서 **http://localhost:8501** → `CBT · 이해 확인` → 학습자 이름 → 단원·세부 토픽·문항 수 → `CBT 학습 시작`을 선택합니다. 설치부터 필요하면 아래 [실행 방법](#11-실행-방법)을 참고하세요. 이 워크스페이스에서 8502 포트로 실행하려면 위 명령 끝에 `--server.port 8502`를 붙입니다.

- 기본으로 `AI 이해 확인 가능한 문제만`이 켜져 있어 첫 학습부터 AI 도움을 받을 수 있습니다. 해제하면 684문항 전체에서 고릅니다. 기본값은 한 번에 20문항이며 선택 가능한 범위 안에서 늘릴 수 있습니다.
- `풀이 옵션`에서 문항 유형, 이미 푼 문제 제외, 문제 순서 섞기를 설정합니다. 이미 푼 문제 제외는 기본으로 켜져 있습니다.
- 기존 세부 토픽 연결은 201문항에 있습니다. 문항이 연결된 토픽은 57개이며, 나머지 483문항도 전체·단원별 풀이에 포함됩니다. 60개 개념 카드 중 현재 문항의 토픽과 연결된 카드를 해설 뒤에서 볼 수 있습니다.
- 같은 풀이로 확인한 127/508, 499/544를 묶어 새 세션에는 각각 한 번만 넣습니다. 원본 684개를 보존하며, 현재 중복 그룹을 제외한 최대 풀이 수는 682개입니다.
- 이전 4문항 세션은 당시 범위와 기록을 유지합니다. `현재 기록을 저장하고 새 범위 고르기`로 전체 문제은행에서 새 학습을 시작할 수 있습니다. 코드 갱신 후 이전 화면이 남으면 서버를 종료하고 다시 실행해 주세요.

1. 준비된 문제를 풀면 즉시 채점과 기본 해설을 확인합니다. 이 경로에서는 채팅·임베딩 API를 호출하지 않습니다.
2. 지원 문항에서는 정답 여부와 관계없이 `이해 확인하기`를 눌러 판단 근거를 한두 문장으로 적습니다. 여러 개념이 연결된 문제는 `확인할 개념`을 고릅니다. 현재 문항이 오답이고 같은 토픽의 최근 5개 풀이 중 서로 다른 문항 그룹의 오답이 2회 이상이면 **확인 질문과 입력창을 자동으로 엽니다.** 기본 해설은 접고 확인 질문을 다음 문제 버튼보다 먼저 표시합니다. 창을 닫거나 계속 풀 수 있고, 닫은 창을 새로고침 때 다시 강제로 열지 않습니다. 같은 이름의 이전 세션도 참고하며, 이력 조회는 최근 300개 풀이 이내입니다. 자동 개입 자체는 API를 호출하지 않으며 학생이 풀이 근거를 제출하면 AI 피드백을 실행합니다.
3. AI가 현재 설명, 같은 개념의 풀이 기록과 이번 세션의 이전 피드백을 읽고 추가 질문, 연결된 자료, 다른 문제, CBT 복귀 중 하나를 선택합니다. 반복 오답만으로 오답 원인이나 숙련도를 확정하지 않습니다. 관련 토픽의 자료만 전달하며, 기존 개념 카드를 PDF 검색 결과로 표시하지 않습니다.
4. 추천은 같은 토픽의 미풀이 문제에서 최대 8개 후보를 전달해 선택합니다. 다른 세션에서 이미 푼 문제와 서술형은 재확인 후보에서 제외합니다. `추천 문제 풀기`를 수락할 때만 이동하며, 선택 범위 밖이면 저장된 후보에서 1문항을 추가합니다. 최초 범위 선택과 추천 후보 모두 세션에 복사해 둡니다.
5. `피드백 뒤 다른 문제로 확인` 기록에서 처음 문항·추천 문항·후속 정오 결과를 함께 봅니다. 추천 문제에서 다시 설명을 요청하면 앞선 피드백과 새 풀이 결과가 이어집니다. 한 문항의 정답을 장기적인 이해 완료로 표시하지 않습니다. 기록은 JSON으로 저장하거나 같은 학습자 이름의 세션에서 다시 열 수 있습니다.

기본 풀이는 키 없이 사용할 수 있습니다. AI 이해 확인에는 기존 `.env`의 `STUDY_MODE=api`와 `OPENAI_API_KEY`를 사용합니다. 기본 채팅 모델은 `gpt-6.2-sol`이며, 공식 OpenAI 연결에서는 학생이 답변을 제출할 때 Responses API를 한 번 호출합니다. 이 기능은 임베딩이나 새 문제 생성을 사용하지 않습니다. 요청 시간 제한은 45초이며 자동 API 재시도는 하지 않습니다. 실패하면 작성한 설명을 유지하고 학생이 재시도하거나 기본 풀이를 계속할 수 있습니다.

### 구현과 기록

```mermaid
flowchart LR
    A[기존 문항 풀이] --> B[즉시 채점·해설·이력 저장]
    B --> C{학생이 이해 확인 요청}
    C -->|계속 풀기| A
    C -->|설명 제출| D[이력 조회·AI 답변 검토]
    D --> E{다음 행동 선택}
    E --> F[추가 확인 질문]
    E --> G[기존 보충자료]
    E --> H[미풀이 문항]
    E --> A
    F -->|수정 설명| D
    G -->|수정 설명| D
    H --> B
```

- `app/services/cbt_materials.py`: 토픽 연결, 원본 데이터 읽기, 자료 버전, 중복 문항 그룹.
- `app/services/cbt_grading.py`: 단일·복수·순서·단답 채점과 서술형 답안 저장을 위한 입력 검증.
- `app/services/cbt.py`, `app/repositories/cbt_repository.py`: 채점, 풀이·해설 확인·개입 이력, 제출 설명 저장, 재시도 및 세션 복원.
- `app/services/understanding_agent.py`: LangGraph 분기와 AI 판단. 선택 문항·자료 ID와 학생 답변·자료의 인용 근거를 검증한 뒤 표시합니다.
- `app/cbt_ui.py`: 기존 디자인을 사용한 CBT·이해 확인·학습 기록 화면.

기록은 `data/students/cbt.sqlite3`에 저장합니다. 기존 Agent의 `study.sqlite3`와 별개입니다. 세션에는 선택한 범위의 문항·자료 복사본과 원본 해시를 저장해 파일이 수정되어도 과거 기록을 해석할 수 있게 했습니다. 같은 문항의 중복 제출은 한 번만 채점합니다. 이전에 본 문항인지도 함께 기록하며, 임의의 숙련도 점수나 장기적인 이해 완료로 표시하지 않습니다. 기본 정답·해설은 원본684 HTML 판본이며, 별도 v18 HTML의 수정 답안은 자동 병합하지 않습니다.

### 개발용 실험 재현

```bash
# 최초 4문항 실험의 자료 로딩·기본 채점 기록 (현재 UI의 전체 문제은행과 별개)
./.venv/Scripts/python.exe scripts/run_cbt_pilot.py

# 개발자가 만든 7개 답변으로 실제 피드백 검사: API 사용량 발생
./.venv/Scripts/python.exe scripts/run_cbt_pilot.py --api --output artifacts/cbt_pilot_live_report.json

# 실패 사례만 다시 확인할 때
./.venv/Scripts/python.exe scripts/run_cbt_pilot.py --api --cases memorized_formula wrong_denominator --output artifacts/cbt_pilot_retry.json

# 확장 코치: 비지도학습·원핫·RAG의 개발용 답변 4개 (API 사용량 발생)
./.venv/Scripts/python.exe scripts/run_cbt_coach.py --api

./.venv/Scripts/python.exe -m pytest -q
```

실험은 별도 `artifacts/cbt_pilot_runs/<id>` DB를 사용합니다. 검사 대상은 공식 암기, 분모 혼동, 수정 답변, 일상적인 표현, 모른다는 답변, 계산 오류, 정밀도 설명입니다. 보고서의 합격 표시는 사전에 정한 분기 조건과 인용·ID 검사를 통과했다는 뜻입니다. 피드백의 모든 문장이 타당하거나 실제 학습 효과가 입증됐다는 의미는 아닙니다. 로컬 처리 시간은 브라우저 렌더링 시간을 포함하지 않습니다.

AI 응답 형식과 실제 내용의 정확성을 구분하여 검사합니다. 구조화된 출력도 내용 오류를 포함할 수 있다는 [official OpenAI documentation](https://developers.openai.com/api/docs/guides/structured-outputs#handling-mistakes)을 참고했습니다.

전체 문제은행 연결과 코치 흐름에서 다섯 문항 유형의 Streamlit 입력·채점·리포트, 토픽 필터, 중복 그룹, 이전 풀이 제외, 선택 범위 복원, 미지원 토픽 차단을 검사합니다. 코치 확장에서는 이전 세션의 반복 오답, 여러 토픽 중 확인 대상 선택, 관련 자료만 전달, 추천 수락과 범위 추가, 후속 결과 저장, 기존 DB 복원도 검사합니다. 원본 정답 전수 검증이나 학습 효과 측정은 아닙니다. [코치 확장 검증 기록](docs/cbt-coach-validation.md)과 [최초 4문항 실험 기록](docs/cbt-pilot-validation.md)을 참고하세요.

## 1. 프로젝트 소개

아래 1~10절은 `기존 Agent 실험` 메뉴의 구현 설명입니다.

단순한 학습 챗봇이 아니라 학습자의 상태를 `StudyState`로 관리하고, 오답 결과에 따라 다음 학습 행동을 조건부로 결정합니다. LLM은 설명·문제 생성·오답 해석에 사용하고, 점수·위험도·통과 기준·반복 제한은 Python 코드로 분리했습니다.

**API 키 없이 바로 실행할 수 있습니다.** 기본 `offline` 모드는 로컬 Chroma 검색, 자료 발췌, 준비된 문제은행을 사용합니다. `api` 모드는 OpenAI 또는 OpenAI-compatible 게이트웨이를 사용해 설명과 새 문제를 생성합니다. 로컬 데모의 텍스트를 LLM 생성 결과로 표시하지 않습니다.

## 2. 문제 정의

시험 준비에서는 자료를 읽는 것만큼 무엇을 반복해서 틀리는지 확인하는 과정이 필요합니다. 이 프로젝트는 주제별 풀이 기록을 저장하고, 낮은 이해도 주제부터 학습 순서를 제안하며, 제한된 문제 풀이 후 다음 복습 계획을 남깁니다.

MVP 범위는 프롬프트 엔지니어링, Transformer, RLHF, 디코딩, Top-K/Top-P, LLM 평가의 6개 주제입니다. 점수와 주제 분류는 실험용 기준이며 실제 시험 합격 확률을 뜻하지 않습니다.

## 3. 왜 Agent가 필요한가

동일한 질문에도 이전 정답·오답에 따라 다음 행동이 달라집니다. 검색과 설명을 거쳐 문제를 내고, 답안을 기다렸다가 채점·상태 저장을 수행합니다. 오답이면 다시 자료를 찾으며, 기준을 통과하거나 반복 제한에 도달하면 다음 주제로 넘어갑니다. 이 흐름을 명시적인 노드와 조건 분기로 제어합니다.

## 4. Architecture

| 계층 | 역할 |
|---|---|
| CLI / Streamlit | 답안 입력, 근거와 피드백 표시, 리포트 다운로드 |
| `StudyAgent` | 세션 생성, 답안 검증, 중복 제출 방지, 그래프 재개 |
| `StateGraph` | 검색·설명·출제·채점·재학습 순서 결정 |
| 6개 `@tool` | 자료 검색, 학습 이력, 출제, 채점, 오답 분석, mastery 저장 |
| Services | RAG, 콘텐츠 생성, 점수 엔진, 문제 중복 판정, 실행 경로 평가 |
| SQLite | 학생, 세션, 주제 mastery, 풀이, 오답의 장기 저장 |
| Chroma / MemorySaver | 문서 벡터 검색 / 실행 중 대화·학습 상태 체크포인트 |

수업 실습 노트북의 `StateGraph`, `MessagesState`, `@tool`, Chroma, `MemorySaver`, 도구 호출 순서 평가 패턴을 참고했고, 고객센터 주문·쿠폰 로직을 학습 도메인으로 교체했습니다. 원본 강의자료와 문제은행은 수정하지 않습니다.

## 5. LangGraph Workflow

```mermaid
flowchart TD
    A[START] --> B[load_student]
    B --> C[diagnose]
    C -->|학습 주제 있음| D[retrieve_material]
    C -->|없음| R[generate_report]
    D --> E[explain]
    E --> F[generate_quiz]
    F -->|문제 있음| G[wait_for_answer · interrupt]
    F -->|근거/새 문항 부족| N[advance_topic]
    G -->|답안 제출| H[grade]
    G -->|사용자 종료| R
    H --> I[update_mastery · SQLite transaction]
    I -->|오답| J[analyze_wrong]
    I -->|정답| K{mastery / attempts}
    J --> K
    K -->|기준 미달 · 횟수 남음| D
    K -->|통과 또는 반복 제한| N
    N -->|다음 주제| D
    N -->|완료| R
    R --> Z[END]
```

답안 대기는 [`interrupt()`와 `Command(resume=...)`](https://docs.langchain.com/oss/python/langgraph/interrupts)를 사용합니다. `thread_id`는 `student_id:session_id`입니다. 대기 노드는 재실행되어도 부작용이 없으며, 유효하지 않은 답안은 그래프를 재개하지 않습니다. 마지막 4번째 오답도 분석·저장한 뒤 주제를 종료합니다.

`MemorySaver`는 프로세스 안에서만 유지됩니다. 서버 재시작이나 브라우저 세션 초기화 후 진행 중인 대화는 복구하지 않지만, SQLite의 mastery·풀이·완료 리포트는 유지됩니다. 새 학습 세션은 해당 이력을 이어서 사용합니다.

## 6. RAG

- 입력: PDF, Markdown, TXT, 변환된 문제은행 JSON.
- 분할: 800자, 겹침 120자. 기본 검색 결과 4개.
- 메타데이터: `source`, `page`, `topic`, `source_kind`, `extraction`.
- PDF 페이지는 **1부터** 시작합니다. Markdown/TXT/문제은행의 `page=0`은 페이지가 없다는 뜻입니다.
- 강의자료를 우선 반환하며, 관련 보충자료가 있으면 결과 중 1개를 보충자료에 배정합니다. 정답이 확인되지 않은 PDF 확인문제 페이지는 설명 근거에서 제외합니다.
- 사용자의 구체적인 질문과 직전 오답의 개념을 검색어에 반영합니다. 벡터 검색 순위와 어휘 일치 순위를 결합하고, 지문 유사도 0.90 이상인 청크를 제거해 거의 같은 내용이 결과를 채우는 것을 줄입니다.
- 주제는 키워드로 추론합니다. `unknown`을 허용하며, 세밀한 분류는 검토가 필요합니다.
- [`Chroma`](https://docs.langchain.com/oss/python/integrations/vectorstores/chroma)에 색인을 영구 저장합니다. 동일 내용 재색인은 중복을 만들지 않고, 전체 입력 목록에서 사라진 파생 청크는 새 청크 저장 성공 후 제거합니다.
- `offline`: 한국어 2글자 조각과 단어를 해싱한 512차원 벡터 + 어휘 일치 순위. 의미 기반 임베딩 모델이 아니므로 동의어나 복잡한 질문에 한계가 있습니다.
- `api`: [`text-embedding-3-small`](https://developers.openai.com/api/docs/models/text-embedding-3-small). 모델/엔드포인트별 디렉터리를 사용해 로컬 벡터와 혼합하지 않습니다.

빈 검색 결과는 `source_grounded=True`로 표시하지 않습니다. API 설명은 3~6개 핵심 문장으로 받고, **각 문장의** 인용문이 지정한 검색 청크에 존재하는지 확인합니다. 한 문장이라도 확인되지 않으면 수정 요청을 1회 보내고, 다시 실패하면 해당 설명을 표시하지 않습니다. 화면의 ‘문장별 인용 근거’에서 원문을 확인할 수 있습니다. 이 검사는 인용문의 존재를 확인하는 것으로, 설명과 정답의 의미적 타당성 전체를 보장하지는 않습니다. 문제은행 문항도 현재 검색 결과에서 인용 근거가 확인된 경우에만 grounded로 표시합니다.

### 현재 워크스페이스 자료

`questions.js`의 684문항을 JavaScript 실행 없이 JSON5로 읽습니다. 이 중 4지선다 단일정답이며 MVP 주제에 속하는 68문항을 가져왔습니다. 92문항은 형식이 다르고, 524문항은 현재 주제 범위 밖이므로 원본에 남습니다. 가져온 문항의 난이도는 `intermediate`로 가정했고, 주제·난이도는 교사 검토가 필요합니다.

별도로 작성한 데모 문항 24개와 보충자료 6개가 포함되어 있어 원본 강의자료 없이도 실행됩니다. 데모 자료는 공식 시험 범위를 확정하는 자료가 아닙니다.

로컬에서 사용한 강의 PDF는 180쪽 전부 이미지 PDF입니다. Windows 한국어 OCR로 페이지별 캐시를 만들었으며, 현재 로컬 색인은 총 **357개 청크**입니다(강의 251, 확인문제 8, 보충자료 6, 문제은행 92). 확인문제는 색인에 보관하되 설명 검색에서는 제외합니다. 실제 검색에서 RLHF의 PDF 48·50·51쪽과 Top-K/Top-P의 75·76·77쪽 등을 반환하는 것을 확인했습니다.

OCR은 수식·표·영문 표기에 오류가 있을 수 있습니다. 원본 PDF를 정답 확인의 기준으로 사용하세요. 캐시는 PDF 파일 해시가 일치할 때만 사용합니다. 로컬 원본과 파생 OCR/문제은행 파일은 `.gitignore`로 공개 대상에서 제외했습니다.

## 7. Risk / Mastery Engine

설정은 [`app/config.py`](app/config.py)에 모았습니다.

```text
초기 mastery = 0.50
정답: +0.10
오답: -0.12
같은 주제의 직전 풀이도 오답이면 추가: -0.05
mastery 범위: [0, 1]
1차 통과: mastery >= 0.75
주제당 최대 풀이: 4회
자동 선택 주제: mastery가 낮은 순서로 최대 3개
```

```text
risk = 0.50 × (1 - recent_accuracy)
     + 0.30 × weak_topic_ratio
     + 0.20 × repeated_error_ratio
```

`recent_accuracy`는 최근 최대 20문항의 정답률입니다. 풀이가 없으면 샘플 학생의 초기 정답률(0.58), 새 학생은 0.50을 사용합니다. `weak_topic_ratio`는 mastery 0.75 미만인 주제 비율입니다. `repeated_error_ratio`는 전체 오답 이력에서 각 주제의 첫 오답을 제외한 오답 수 / 전체 오답 수입니다. 오답이 없으면 0입니다. 모든 입력은 0~1로 제한하고 NaN/무한대를 거부합니다.

`risk < 0.30`: stable, `0.30 <= risk < 0.60`: review, `risk >= 0.60`: high_risk. 이 수치와 가중치는 **검증된 교육 예측 모델이 아닌 실험용 기본값**입니다. 새 풀이가 1개뿐이면 초기 정답률을 대체하므로 위험도 변동이 클 수 있습니다. 표본 수와 함께 해석해야 합니다.

## 8. Adaptive Learning Loop

mastery < 0.40은 기초, 0.40~0.70 미만은 응용, 0.70 이상은 심화입니다. 오답 직후 요청 난이도는 한 단계 낮춥니다. 특정 질문이나 직전 오답이 있으면 관련 문항을 우선하고, 그 안에서 가까운 난이도를 사용합니다. 예를 들어 BLEU의 길이 패널티를 질문하면 다른 평가 지표 대신 BLEU 문항을 우선합니다. 실제 난이도와 요청 난이도는 구분해 표시합니다.

ID, 정규화한 질문 지문, 지문 유사도 0.90 이상 여부로 중복·준중복을 막습니다. 보기 순서만 바꾼 문항도 같은 지문으로 판단합니다. 현재 세션에 출제한 문제와 과거에 풀이한 문제를 제외합니다. 새 문항이 부족하면 재출제를 강행하지 않고 `needs_manual_review`로 남깁니다.

API 모드는 근거와 이전 오답을 이용해 새 문제를 최대 3번 시도합니다. 로컬 모드는 오답의 핵심 기준을 강조하고 다른 준비 문항을 사용합니다. 오답 분류는 추정이며, 선택한 보기만으로 주의력이나 학습 태도를 단정하지 않습니다.

API 출제에는 직전 문제와 학습 목표를 함께 전달합니다. 오답 뒤에도 같은 세부 개념을 다루되, 정의 비교를 이미 물었다면 다음에는 사용 사례에 적용하도록 지시합니다. 보기에는 해설이나 오답 표시를 넣지 않도록 하고, 오답 분석에는 0부터 시작하는 내부 번호 대신 실제 선택·정답 문구를 전달합니다.

풀이 기록, mastery 갱신, 오답 기록은 SQLite 트랜잭션 안에서 처리합니다. 동일 세션/문제 재전송은 점수를 다시 반영하지 않습니다. UI는 정답 인덱스와 해설을 답안 제출 전에 문제 데이터로 표시하지 않습니다.

## 9. Agent Evaluation

각 노드와 도구의 timestamp, 이름, 주제, 성공/실패, 문제 ID, grounded 여부 등을 기록합니다. API 키, 설정 객체, 원시 API 예외는 기록하지 않습니다.

| 지표 | 검사 내용 |
|---|---|
| `retrieval_grounding` | 설명/출제 전에 같은 주제를 검색하고 실제 근거를 확보했는가 |
| `learning_flow_score` | 검색→설명→출제→채점→mastery 순서와 주제/문제 ID가 일치하는가 |
| `adaptive_behavior` | 오답 분석 뒤 재검색·새 문제 또는 제한에 따른 주제 종료가 있었는가 |
| `duplicate_question_rate` | 이번 세션에서 같은 지문 fingerprint가 다시 출제된 비율 |
| `task_completion` | 리포트 생성, mastery 저장, session_completed가 확인되는가 |

검사 횟수(`grounding_checks`, `adaptive_checks`)와 오류 수(`failed_events`)도 함께 제공합니다. 검사 대상이 없는 경우의 true를 실험 성과로 해석하지 않습니다. 리포트와 전체 실행 로그는 SQLite에 저장되고 JSON으로 내보낼 수 있습니다.

## 10. Demo

```powershell
.\.venv\Scripts\python.exe scripts/run_demo.py
```

별도 `artifacts/demo_sessions/<id>` 디렉터리에서 샘플 자료·샘플 학생으로 실행하므로 실제 학습 이력을 초기화하지 않습니다. 첫 문제에 의도적으로 오답을 입력하고 이후에는 정답을 입력합니다. 이 스크립트만 검증을 위해 정답 필드를 읽습니다.

실제 강의 OCR 색인으로 같은 흐름을 검증하려면 `scripts/run_demo.py --workspace-materials --output artifacts/materials_demo_report.json`을 실행합니다. 먼저 기본 워크스페이스 색인을 만들어야 하며, 이 경우에도 학생 이력은 별도로 저장합니다.

검증된 데모 결과: 총 12문항, 정답 11개, 오답 1개. `llm_evaluation` mastery는 0.35 → 0.23 → 0.53으로 변하고 4회 제한으로 추가 복습을 남깁니다. RLHF는 0.38 → 0.78, Top-K/Top-P는 0.42 → 0.82로 1차 통과합니다. 위험도는 0.46 → 0.1917입니다.

```json
{
  "retrieval_grounding": true,
  "grounding_checks": 24,
  "learning_flow_score": 1.0,
  "adaptive_behavior": true,
  "adaptive_checks": 1,
  "duplicate_question_rate": 0.0,
  "task_completion": true,
  "failed_events": 0
}
```

이는 정해진 입력으로 확인한 소프트웨어 동작 결과입니다. 실제 학습자의 성적 향상이나 서비스 효과를 측정한 결과가 아닙니다. 결과 파일: `artifacts/demo_report.json`.

## 11. 실행 방법

Python 3.11 이상이 필요하며, 현재 검증 환경은 Windows / Python 3.12입니다. 명령은 이 README가 있는 폴더에서 실행합니다.

### 설치

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements-lock.txt
```

`requirements-lock.txt`는 실제 검증한 버전을 고정합니다. 의존성을 새로 해결하려면 `requirements.txt`를 사용합니다. 두 파일 모두 소스 체크아웃을 editable로 설치하므로 `app`, `data`, `skills` 디렉터리를 함께 유지하세요. 다른 OS에서는 `.venv/bin/python`을 사용합니다.

### Git Bash에서 실행

설치를 마쳤다면 프로젝트 폴더의 Git Bash에서 아래 명령을 실행합니다. 가상환경을 따로 활성화할 필요는 없습니다.

```bash
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py
```

브라우저에서 **http://localhost:8501**에 접속합니다. 서버 종료는 실행한 터미널에서 `Ctrl+C`입니다.

8501 포트가 이미 사용 중이면 다른 포트로 실행하고 **http://localhost:8502**에 접속합니다.

```bash
./.venv/Scripts/python.exe -m streamlit run app/streamlit_app.py --server.port 8502
```

웹 화면 대신 터미널에서 문제를 풀려면 다음 명령을 사용합니다.

```bash
./.venv/Scripts/python.exe -m app.cli --student demo
```

새로 받은 프로젝트라 `.venv`가 없다면 프로젝트 폴더에서 먼저 설치합니다.

```bash
python -m venv .venv
./.venv/Scripts/python.exe -m pip install -r requirements-lock.txt
```

### API 없이 사용 (PowerShell)

```powershell
# 대화형 CLI
.\.venv\Scripts\python.exe -m app.cli --student demo

# 특정 주제 / 자연어 요청
.\.venv\Scripts\python.exe -m app.cli --student demo --topic top_k_top_p
.\.venv\Scripts\python.exe -m app.cli --student demo --request "Top-K와 Top-P 차이를 모르겠어"

# 웹 화면: http://127.0.0.1:8501
.\.venv\Scripts\python.exe -m streamlit run app/streamlit_app.py
```

CLI 답안은 1~4 또는 A~D이고 `q`를 입력하면 현재까지의 리포트를 저장합니다. `--output artifacts/my-report.json`으로 실행 로그까지 내보냅니다. 로컬 UI는 이 PC의 loopback 주소에만 바인딩합니다. 인증을 제공하는 공개 서비스는 아닙니다.

### OpenAI / OpenAI-compatible API

```powershell
Copy-Item .env.example .env
```

`.env`에 `STUDY_MODE=api`와 `OPENAI_API_KEY`를 설정합니다. 기본 채팅 모델은 `gpt-6.2-sol`, 임베딩은 `text-embedding-3-small`입니다. 사용 가능한 모델은 계정/게이트웨이에 따라 달라질 수 있으며 `OPENAI_MODEL`, `EMBEDDING_MODEL`로 변경합니다.

```dotenv
STUDY_MODE=api
OPENAI_API_KEY='발급받은 키'
OPENAI_MODEL=gpt-6.2-sol
```

등호 앞뒤 공백과 값을 감싼 따옴표는 허용됩니다. 기존 `.env`가 있다면 필요한 항목만 수정하세요.

설정 후 전체 강의자료를 색인하기 전에 Git Bash에서 짧은 연결 점검을 실행할 수 있습니다.

```bash
./.venv/Scripts/python.exe scripts/check_api.py
```

이 명령은 짧은 점검 문장으로 임베딩과 구조화된 채팅 응답을 각각 확인합니다. 강의자료나 학생 이력은 보내지 않습니다. 실제 API 호출이므로 소량의 사용량이 발생할 수 있습니다. 두 검사 결과를 별도로 표시하고, 인증·권한·사용량 제한·모델/출력 방식 오류를 구분합니다. 키와 원시 오류 응답은 출력하지 않습니다. 종료 코드는 성공 0, 연결 검사 실패 1, 설정 부족 2입니다.

구조화 출력의 기본값은 게이트웨이 호환을 위한 `STRUCTURED_OUTPUT_METHOD=function_calling`입니다. 서비스가 지원한다면 `json_schema`로 변경할 수 있습니다. [LangChain ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)와 [OpenAI 구조화 출력 문서](https://developers.openai.com/api/docs/guides/structured-outputs)의 두 방식을 명시적으로 선택합니다. `.env` 변경 후 실행 중인 Streamlit 서버를 재시작하세요. 설정을 다시 읽을 때 이전 키를 프로세스 환경변수에 남기지 않습니다.

`OPENAI_BASE_URL`을 비워 두면 공식 OpenAI 엔드포인트를, 지정하면 해당 OpenAI-compatible 게이트웨이를 사용합니다. 실제 키를 코드·README·커밋에 넣지 마세요.

```powershell
.\.venv\Scripts\python.exe scripts/build_index.py --mode api
.\.venv\Scripts\python.exe -m app.cli --student demo --mode api
```

API 모드에서 색인 시 자료 텍스트가 임베딩 API로, 설명/출제 시 검색 청크가 채팅 API로 전송됩니다. 로컬 모드는 API에 자료를 보내지 않습니다. OpenAI-compatible 게이트웨이 연결에서 `text-embedding-3-small`의 1,536차원 벡터와 `gpt-5-mini`의 `function_calling` 응답을 확인했고, 강의자료 357개 청크의 API 색인을 완료했습니다.

실제 자료로 오답 → 재학습 → 정답 흐름을 짧게 재현하려면 Git Bash에서 다음 명령을 실행합니다. 학생 이력은 별도 데모 디렉터리에 저장하며 API 사용량이 발생합니다.

```bash
./.venv/Scripts/python.exe scripts/run_demo.py --mode api --workspace-materials --max-topic-attempts 2 --max-session-topics 1 --output artifacts/live_materials_demo_report.json
```

`run_demo.py`의 기본 모드는 `offline`이며, 횟수 제한을 지정하지 않으면 주제당 4문제·최대 3개 주제를 학습합니다.

특정 질문을 검증하려면 `--request "GPT-4로 하는 평가와 ROUGE 평가 지표는 어떻게 다른가요?"`를 추가합니다. 이 질문의 실제 API 실행에서 PDF 122쪽 및 보충자료의 인용을 확인했고, 2문항의 오답 → 재학습 → 정답 → 리포트 흐름을 완료했습니다. 실행 오류는 0건이었습니다. 결과 JSON의 `study_steps`에는 설명, 문장별 인용, 정답을 포함한 생성 문항을 저장하므로 내용 검토에 사용할 수 있습니다. 자동 평가의 중복률은 텍스트 유사도 기준이므로 의미가 같은 문제인지도 함께 검토해야 합니다.

후속 출제 지시를 보강한 뒤에는 같은 차이를 ‘교사가 요약문의 품질을 평가하는 상황’에 적용하는 문항을 실제 API로 확인했습니다(PDF 124쪽 인용). 해당 결과에서는 보기의 해설성 힌트가 사라지고, 오답 분석도 실제 선택 문구를 인용했습니다.

### 자료 추가와 OCR

`data/materials/pdf`, `data/materials/markdown`에 자료를 넣습니다. 프로젝트 바로 아래 PDF도 기본 입력으로 읽습니다.

```powershell
# 제공된 JS 문제은행을 다시 가져오기 (원본 수정 없음)
.\.venv\Scripts\python.exe scripts/import_questions.py

# 이미지 PDF: Windows 한국어 OCR로 페이지별 캐시 생성
.\.venv\Scripts\python.exe scripts/ocr_pdf.py "<강의자료>.pdf"

# 모든 기본 자료로 색인 갱신
.\.venv\Scripts\python.exe scripts/build_index.py --mode offline
```

OCR 도우미는 Windows에 한국어 OCR 언어팩이 있고 각 PDF 페이지에 전체 페이지 이미지가 하나 있는 경우를 지원합니다. OCR 이미지는 `artifacts/ocr-pages`, 텍스트 캐시는 원본 PDF와 같은 이름의 `.ocr.json`에 저장합니다. 기존 캐시를 사용하므로 이후 실행에서 OCR을 반복할 필요가 없습니다. 일반 텍스트 PDF는 OCR 없이 읽습니다. 다른 레이아웃의 스캔 PDF는 별도 렌더링/OCR이 필요합니다.

`--materials <경로1> <경로2>` 옵션은 입력 목록 전체를 교체해 색인합니다. 자료를 수정·추가했다면 build_index를 다시 실행하세요. 빈 색인은 앱 최초 실행 시 자동 구축하지만, 기존 색인은 매 실행마다 자동 재구축하지 않습니다.

## 12. 테스트

```powershell
.\.venv\Scripts\python.exe -m pytest -q
.\.venv\Scripts\python.exe -m pip check

# 실 API 테스트: 명시적으로 활성화하고 키를 설정했을 때만 호출
$env:RUN_API_TESTS = "1"
.\.venv\Scripts\python.exe -m pytest -m integration -q
```

기본 테스트는 네트워크와 API 키가 필요하지 않습니다. 공개본 기준 **105개 통과, 2개 skip**(비공개 검색 평가 정답셋이 있어야 실행)이며, 실 API 테스트 1개는 기본 실행에서 제외됩니다. API 키를 설정한 별도 실행에서도 **실 API 테스트 1개 통과**를 확인했습니다. `pytest -m integration`은 활성화 플래그가 없으면 skip합니다. 활성화하면 짧은 자료의 임베딩부터 설명·출제·오답 채점·리포트까지 확인합니다.

검증 범위: risk/mastery 정확성, 결정적 채점, 입력 오류, 중복 답안, 4회 제한, 통과 분기, 모든 오답의 분석, 문항 소진, 무근거 출제 차단, 학생·세션 분리, SQLite 재시작 후 이력, 실제 Chroma 저장/재검색, PDF 페이지 번호, API 응답 스키마/인용 검증을 위한 fake, 잘못된 실행 순서를 감지하는 평가, Streamlit 답안 제출·종료·리포트 동작.

개선 브랜치에서는 문장별 인용과 수정 요청, 질문·오답을 반영한 검색 및 출제, 거의 같은 청크 제거, 설정 재로딩, 연결 점검의 부분 실패와 민감한 오류 내용 제외를 추가 검증합니다. 외부 API 없이 사용하는 fake 테스트는 실서비스 연결 성공을 의미하지 않습니다.

## 13. 프로젝트 구조

```text
app/
  config.py, state.py, graph.py, prompts.py
  cli.py, streamlit_app.py
  nodes/workflow.py              # 명시적 노드와 mastery router
  tools/bindings.py, grading.py  # 6개 도구와 결정적 채점
  services/                     # RAG, 생성, 점수, 중복, 평가
  repositories/                 # Protocol + SQLite 구현
data/
  materials/{pdf,markdown}/
  questions/seed_questions.json
  students/sample_student.json
  chroma/                       # 파생 색인; git 제외
skills/
  concept-explanation/SKILL.md
  quiz-generation/SKILL.md
  wrong-answer-analysis/SKILL.md
  exam-review/SKILL.md
scripts/
  build_index.py, import_questions.py, make_seed_data.py
  ocr_pdf.py, windows_ocr.ps1, run_demo.py, check_api.py
tests/
artifacts/                      # 데모 리포트·실행 데이터·OCR 중간 파일
```

4개 학습 전략은 `app/prompts.py`가 실제로 읽습니다. API 프롬프트에 포함하고 해당 로컬 학습 단계에서도 로드합니다. 점수와 제한은 스킬 문서의 자연어 지시와 별도로 Python에서 강제합니다.

## 14. 향후 개선

- 실제 강의/문제에 교사 검토를 거친 주제·난이도·정답 근거 메타데이터 부여.
- OCR 수식·표 정확도와 한국어 의미 검색 품질 평가.
- 실제 학습 데이터로 mastery/risk 가중치와 임계값 검증.
- 지속 가능한 그래프 checkpointer와 진행 중 세션 복구.
- 더 많은 변형 문제, 장기 복습 간격, 문항 난이도 모델.
- API 실환경의 주제별 반복 평가와 응답 지연·비용 측정.
- 공개 서비스로 확장할 경우 인증, 학생별 접근 제어, 보관·삭제 정책 추가.
