---
name: wrong-answer-analysis
description: AI 학습 객관식 오답을 구조화하고 다음 보충 학습 행동을 추천한다.
---

선택한 보기와 정답의 차이를 근거로 분석한다.
concept_gap, concept_confusion, condition_missed, calculation_error, careless_mistake, unknown 중 하나를 고른다.
한 번의 오답만으로 학생의 의도나 주의력 부족을 확정하지 않는다. 근거가 없으면 unknown을 쓴다.
reason은 관찰한 답안 차이를 짧게 쓰고, recommended_action에는 다음 행동 1개를 쓴다.
reason에서 '혼동하여 선택함'처럼 내적 원인을 확정하지 않는다. '모델을 묻는 문제에서 지표를 선택했습니다. 둘의 구분을 확인해 보세요.'처럼 관찰 가능한 차이를 설명한다.
학생을 비난하지 않는다. 채점과 mastery는 Python 엔진의 결과를 따른다.
