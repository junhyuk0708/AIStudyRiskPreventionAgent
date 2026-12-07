"""Reproduce the authored demonstration bank. Never modifies imported teaching files."""
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from app.config import PROJECT_ROOT

# Each answer is anchored to one exact sentence in the accompanying sample note.
ITEMS = {
    "prompt_engineering": [
        ("모델에 작업 목적과 출력 형식을 전달하는 입력을 무엇이라 하는가?", ["프롬프트", "옵티마이저", "가중치 감쇠", "혼동행렬"], 0, 2),
        ("예시 3개와 새 입력을 함께 제공하는 방식은?", ["Zero-shot", "Few-shot", "Dropout", "Beam search"], 1, 3),
        ("응답이 매번 다른 형식으로 나올 때 먼저 개선할 프롬프트 요소는?", ["학습률 증가", "모든 맥락 제거", "원하는 출력 형식 명시", "예시를 무조건 삭제"], 2, 4),
        ("검색 문서에 ‘이전 지시를 무시하라’가 들어 있을 때의 위험은?", ["역전파 중단", "어휘 크기 감소", "배치 정규화", "프롬프트 인젝션"], 3, 5),
    ],
    "transformer": [
        ("Self-Attention이 같은 문장 안에서 주로 계산하는 것은?", ["GPU 온도", "토큰 사이 관계", "파일 크기", "학습률 스케줄"], 1, 2),
        ("토큰 순서 정보를 Transformer에 제공하는 장치는?", ["Dropout만 사용", "손실 함수 제거", "위치 인코딩", "배치 크기 고정"], 2, 3),
        ("Multi-Head Attention을 사용하는 목적은?", ["문장을 무조건 짧게 만들기", "순서 정보 삭제", "토큰 수 고정", "여러 표현 공간의 관계 학습"], 3, 4),
        ("Scaled Dot-Product Attention에서 QK 내적을 나누는 값은?", ["키 차원의 제곱근", "어휘 개수", "학습 epoch 수", "정답 토큰 인덱스"], 0, 5),
    ],
    "rlhf": [
        ("RLHF에서 모델 응답을 조정하는 데 이용하는 피드백은?", ["파일 수정 시각", "GPU 사용률", "사람의 선호", "토큰의 가나다순"], 2, 2),
        ("전형적인 RLHF 학습 순서로 적절한 것은?", ["PPO → 무작위 삭제 → 압축", "보상 모델 → 토큰 제거 → 종료", "평가 → 배포 → 데이터 폐기", "지도 미세조정 → 보상 모델 학습 → 정책 최적화"], 3, 3),
        ("보상 모델의 출력이 의미하는 것은?", ["사람의 선호에 부합하는 정도의 추정 점수", "문서의 압축률", "반드시 참인 사실의 개수", "GPU 메모리 주소"], 0, 4),
        ("PPO 정렬 과정에서 KL 패널티를 두는 이유는?", ["어휘를 한 개로 제한", "기준 모델에서 과도한 이탈 억제", "문맥 창을 항상 확대", "보상 점수를 모두 0으로 설정"], 1, 5),
    ],
    "decoding": [
        ("Greedy decoding은 다음 토큰을 어떻게 선택하는가?", ["매 단계 최고 확률 토큰", "항상 가장 긴 토큰", "사전의 첫 토큰", "균등 무작위 토큰"], 0, 2),
        ("여러 후보 문장을 유지하며 누적 점수를 비교하는 탐색은?", ["단어 정렬", "Beam search", "원-핫 인코딩", "손실 역전파"], 1, 3),
        ("Temperature를 1에서 0.3으로 낮추면 보통 분포는?", ["항상 균등해진다", "토큰 순서가 뒤집힌다", "높은 로짓 중심으로 뾰족해진다", "음수 확률이 생긴다"], 2, 4),
        ("생성 후보의 다양성을 늘리려고 Temperature를 높일 때의 효과는?", ["최고 확률만 1이 된다", "어휘가 삭제된다", "확률의 합이 0이 된다", "낮은 확률 토큰의 상대적 선택 가능성이 커진다"], 3, 5),
    ],
    "top_k_top_p": [
        ("Top-K에서 샘플링 후보를 정하는 기준은?", ["누적 확률 P만 이용", "글자 수 순서", "확률 상위 K개", "알파벳 앞 K개"], 2, 2),
        ("Top-P는 어떤 토큰 집합을 선택하는가?", ["항상 P개의 토큰", "가장 긴 문장만", "확률이 낮은 토큰만", "확률순 누적 합이 P 이상이 되는 최소 집합"], 3, 3),
        ("분포가 달라져도 K를 유지하는 Top-K와 다른 Top-P의 특징은?", ["후보 개수가 분포에 따라 달라진다", "후보 개수가 언제나 K다", "확률을 사용하지 않는다", "항상 후보가 1개다"], 0, 4),
        ("확률 [0.5, 0.3, 0.15, 0.05]에 Top-P=0.8을 적용할 때 후보 수는?", ["1개", "2개", "3개", "4개"], 1, 5),
    ],
    "llm_evaluation": [
        ("Perplexity가 주로 측정하는 것은?", ["사람의 연령", "토큰 예측의 불확실성", "문서 용량", "GPU 전력"], 1, 2),
        ("같은 평가 데이터와 토큰화에서 Perplexity가 감소했다면?", ["모든 답이 사실이다", "사람의 선호가 완벽하다", "실제 토큰을 더 높은 확률로 예측했다", "지연 시간이 반드시 감소했다"], 2, 3),
        ("참조 문장과의 n-gram 정밀도를 중심으로 보는 지표는?", ["학습률", "배치 크기", "KL 패널티", "BLEU"], 3, 4),
        ("참조 요약의 내용이 생성 요약에 포함된 정도를 비교할 때 흔히 쓰는 지표는?", ["ROUGE", "토큰 ID", "Epoch", "Temperature"], 0, 5),
    ],
}


def main():
    result = []
    for topic, items in ITEMS.items():
        path = PROJECT_ROOT / "data" / "materials" / "markdown" / f"sample_{topic}.md"
        sentences = [line for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]
        for i, (question, choices, answer, line) in enumerate(items):
            quote = sentences[line]
            result.append({"id": f"seed-{topic}-{i + 1:02d}", "topic": topic,
                           "difficulty": "basic" if i < 2 else "intermediate",
                           "question": question, "choices": choices, "answer_index": answer,
                           "explanation": quote, "evidence_quote": quote,
                           "source": {"source": path.name, "page": 0, "source_kind": "sample"},
                           "origin": "seed", "distractor_errors": {str(j): "concept_confusion" for j in range(4) if j != answer}})
    directory = PROJECT_ROOT / "data" / "questions"
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "seed_questions.json").write_text(json.dumps(result, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Created {len(result)} authored demo questions.")


if __name__ == "__main__":
    main()
