# PRD: Week 3 Neural Network Fundamentals — PySide6 Interactive Visualizer

## 1. 프로젝트 개요

**목적**: AI and ML 수업 Week 3의 신경망 기초 5개 Lab을 하나의 PySide6 GUI 애플리케이션으로 통합 구현한다. 각 Lab의 핵심 개념을 인터랙티브하게 시각화하여 학습 효과를 높인다.

**배경**: 원본 Lab들은 matplotlib 기반 스크립트로, 실행하면 정적 그래프만 출력된다. 이를 사용자가 파라미터를 조절하며 실시간으로 결과를 확인할 수 있는 GUI 앱으로 업그레이드한다.

**대상 사용자**: 물리학과 2학년, 신경망을 처음 배우는 학생

---

## 2. 기능 요구사항

### 2.1 앱 구조

- **탭 기반 UI**: 5개 Lab을 각각 독립 탭으로 구성
- 탭 순서: `Perceptron` → `Activation Functions` → `Forward Propagation` → `MLP (XOR)` → `Universal Approximation`
- 각 탭은 좌측에 컨트롤 패널, 우측(또는 중앙)에 시각화 영역

### 2.2 Tab 1: Perceptron

**기능**:
- AND, OR, XOR 게이트 중 선택 (라디오 버튼 또는 콤보박스)
- "Train" 버튼 클릭 시 퍼셉트론 학습 실행
- 학습률(η) 슬라이더: 0.01 ~ 1.0
- Epoch 수 슬라이더: 10 ~ 200

**시각화 (matplotlib embed)**:
- 2D 산점도에 데이터 포인트 표시 (클래스별 색상 구분)
- 결정 경계(decision boundary) 직선 표시
- XOR 선택 시 → 학습 실패를 시각적으로 보여줌 (경계선이 제대로 분리 못함)
- 학습 진행에 따른 Loss 곡선 (서브플롯 또는 별도 영역)

**표시 정보**:
- 학습된 가중치(w1, w2)와 편향(b) 값
- 최종 정확도
- 각 입력에 대한 예측 결과 테이블

### 2.3 Tab 2: Activation Functions

**기능**:
- 체크박스로 표시할 함수 선택: Sigmoid, Tanh, ReLU, Leaky ReLU
- Leaky ReLU의 α 값 슬라이더: 0.001 ~ 0.3

**시각화 (matplotlib embed)**:
- 선택된 활성화 함수들의 그래프 (x 범위: -6 ~ 6)
- 각 함수의 도함수(gradient) 그래프
- 함수와 도함수를 상하 2행으로 배치

**표시 정보**:
- 각 함수의 수식
- 출력 범위
- 주요 특성 (Vanishing Gradient 여부 등)을 간단 텍스트로

### 2.4 Tab 3: Forward Propagation

**기능**:
- 입력값 x1, x2를 슬라이더 또는 스핀박스로 조절 (범위: -2.0 ~ 2.0)
- "Forward Pass" 버튼 클릭 시 계산 실행
- 네트워크 구조: Input(2) → Hidden(3, ReLU) → Output(1, Sigmoid)
- 가중치는 랜덤 초기화, "Reset Weights" 버튼으로 재초기화 가능

**시각화 (matplotlib embed)**:
- 네트워크 다이어그램: 노드와 엣지로 구조 표현
- 각 노드 위에 해당 뉴런의 값(z, a) 표시
- 엣지 굵기 = 가중치 크기에 비례
- 레이어별 값 변화를 바 차트로 표시 (z → a 변환 과정)

**표시 정보**:
- 각 레이어의 z (pre-activation)와 a (post-activation) 수치
- 행렬 연산 과정을 텍스트로 단계별 표시

### 2.5 Tab 4: MLP — XOR 문제 해결

**기능**:
- "Train" 버튼으로 학습 시작
- 학습률 슬라이더: 0.01 ~ 2.0
- 은닉층 뉴런 수 선택: 2, 4, 8, 16 (콤보박스)
- Epoch 수: 1000 ~ 20000 (슬라이더)
- 학습 중 실시간 업데이트 (QTimer 또는 별도 스레드로 주기적 갱신)

**시각화 (matplotlib embed)**:
- Loss 곡선 (epoch vs loss)
- 결정 경계 컨투어 플롯 (2D 영역을 색상으로 표현)
- XOR 데이터 포인트 오버레이

**표시 정보**:
- 현재 Epoch, Loss 값
- 각 입력에 대한 예측값과 정답 비교 테이블
- 최종 정확도

### 2.6 Tab 5: Universal Approximation

**기능**:
- 근사할 목표 함수 선택 (콤보박스): Sine Wave, Step Function, Complex Function
- 은닉층 뉴런 수 슬라이더: 1 ~ 100
- "Train" 버튼으로 학습 시작
- Epoch 수 슬라이더: 100 ~ 5000

**시각화 (matplotlib embed)**:
- 목표 함수 (점선)와 신경망 근사 결과 (실선) 오버레이
- 뉴런 수를 바꿀 때마다 재학습하여 비교 가능

**표시 정보**:
- MSE (Mean Squared Error) 값
- 사용 중인 뉴런 수

---

## 3. 비기능 요구사항

- **단일 파일**: 하나의 `.py` 파일로 완성 (의존성 관리 편의)
- **의존성**: PySide6, numpy, matplotlib (matplotlib의 PySide6 백엔드 사용)
- **실행 환경**: Windows 10/11, Python 3.12, uv로 패키지 관리
- **한글 지원**: matplotlib 폰트를 Malgun Gothic으로 설정 (Windows 기준)
- **반응성**: 학습 중에도 UI가 멈추지 않아야 함 (긴 학습은 QThread 또는 QTimer 사용)
- **창 크기**: 최소 1200×800, 리사이즈 가능

---

## 4. 범위 외 (Out of Scope)

- TensorFlow/PyTorch 사용 (순수 numpy로 구현)
- GPU 가속
- 모델 저장/불러오기
- 데이터 파일 입출력
