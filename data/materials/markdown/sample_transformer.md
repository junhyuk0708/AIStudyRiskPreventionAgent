# Transformer — 데모 보충자료

이 문서는 실행 검증용 보충자료이며 공식 시험 범위를 확정하는 자료가 아닙니다.
Self-Attention은 같은 입력 시퀀스의 토큰 사이 관계를 계산해 문맥을 반영한다.
위치 인코딩은 순서 정보가 없는 attention 연산에 토큰의 위치 정보를 제공한다.
Multi-Head Attention은 여러 표현 공간에서 토큰 관계를 병렬로 학습한다.
Scaled Dot-Product Attention은 Q와 K의 내적을 키 차원의 제곱근으로 나눈 후 softmax를 적용하고 V를 가중 합산한다.
인과적 마스크는 다음 토큰 예측에서 현재 위치가 미래 토큰을 참조하지 못하게 한다.
