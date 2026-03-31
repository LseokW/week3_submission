# TRD: Week 3 Neural Network Fundamentals — PySide6 Interactive Visualizer

## 1. 기술 스택

| 항목 | 선택 | 비고 |
|------|------|------|
| Python | 3.12 | TensorFlow 호환 (uv 환경) |
| GUI | PySide6 | Qt6 바인딩 |
| 시각화 | matplotlib + FigureCanvasQTAgg | PySide6 임베딩 |
| 수치 연산 | numpy | 순수 numpy로 신경망 구현 |
| 패키지 관리 | uv | `uv add PySide6 matplotlib numpy` |

---

## 2. 프로젝트 구조

```
AIandMLcourse/week3/
├── week3_gui.py          ← 단일 파일, 메인 애플리케이션
├── pyproject.toml         ← uv 프로젝트 설정 (기존 파일에 의존성 추가)
└── (기존 01~05 스크립트들)
```

단일 파일 `week3_gui.py` 안에 모든 클래스를 정의한다.

---

## 3. 아키텍처

### 3.1 클래스 구조

```
QMainWindow (MainWindow)
└── QTabWidget
    ├── Tab1_Perceptron(QWidget)
    ├── Tab2_ActivationFunctions(QWidget)
    ├── Tab3_ForwardPropagation(QWidget)
    ├── Tab4_MLP(QWidget)
    └── Tab5_UniversalApproximation(QWidget)

# 신경망 로직 클래스 (UI와 분리)
├── Perceptron              — 단일 퍼셉트론
├── SimpleNetwork           — 2-layer forward pass용
├── MLPNumpy                — Backpropagation 포함 MLP
└── UniversalApproxNetwork  — 1-hidden-layer, 가변 뉴런 수
```

### 3.2 각 탭의 레이아웃 패턴

모든 탭은 동일한 레이아웃 패턴을 따른다:

```
QHBoxLayout (메인)
├── QVBoxLayout (좌측 컨트롤 패널, 고정 폭 ~300px)
│   ├── QGroupBox("Parameters")
│   │   ├── 슬라이더/콤보박스/스핀박스들
│   │   └── ...
│   ├── QPushButton("Train" 또는 "Run")
│   ├── QGroupBox("Results")
│   │   └── QLabel 또는 QTableWidget
│   └── QStretch
└── FigureCanvasQTAgg (우측 시각화 영역, 확장)
```

---

## 4. 각 탭 상세 구현

### 4.1 Tab 1: Perceptron

**로직 클래스: `Perceptron`**
```python
class Perceptron:
    def __init__(self, input_size: int, lr: float = 0.1):
        self.weights = np.random.randn(input_size)
        self.bias = np.random.randn()
        self.lr = lr

    def activation(self, x: float) -> int:
        return 1 if x >= 0 else 0

    def predict(self, inputs: np.ndarray) -> int:
        return self.activation(np.dot(inputs, self.weights) + self.bias)

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int) -> list[float]:
        """반환: epoch별 loss 리스트"""
        losses = []
        for epoch in range(epochs):
            total_error = 0
            for xi, yi in zip(X, y):
                pred = self.predict(xi)
                error = yi - pred
                self.weights += self.lr * error * xi
                self.bias += self.lr * error
                total_error += abs(error)
            losses.append(total_error / len(X))
        return losses
```

**데이터셋 정의:**
```python
GATES = {
    "AND": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,0,0,1])),
    "OR":  (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,1,1,1])),
    "XOR": (np.array([[0,0],[0,1],[1,0],[1,1]]), np.array([0,1,1,0])),
}
```

**시각화 구현:**
- `matplotlib Figure`에 `subplot(1, 2, 1)`: 산점도 + 결정 경계
- `subplot(1, 2, 2)`: Loss 곡선
- 결정 경계: `w1*x1 + w2*x2 + b = 0` → `x2 = -(w1*x1 + b) / w2`
- `meshgrid`로 배경 색상 영역 표현

**UI 컨트롤:**
- `QComboBox`: AND / OR / XOR 선택
- `QSlider` + `QLabel`: 학습률 (0.01~1.0, step 0.01)
- `QSlider` + `QLabel`: Epoch (10~200)
- `QPushButton("Train")`: 클릭 시 학습 + 시각화 갱신
- `QTableWidget`: 4행 3열 (Input, Target, Predicted)

### 4.2 Tab 2: Activation Functions

**로직: 함수 정의 (모듈 레벨)**
```python
def sigmoid(x):     return 1 / (1 + np.exp(-np.clip(x, -500, 500)))
def sigmoid_d(x):   s = sigmoid(x); return s * (1 - s)
def tanh_(x):       return np.tanh(x)
def tanh_d(x):      return 1 - np.tanh(x)**2
def relu(x):        return np.maximum(0, x)
def relu_d(x):      return (x > 0).astype(float)
def leaky_relu(x, a=0.01):   return np.where(x > 0, x, a * x)
def leaky_relu_d(x, a=0.01): return np.where(x > 0, 1.0, a)
```

**시각화:**
- `Figure`에 `subplot(2, 1, 1)`: 함수 그래프, `subplot(2, 1, 2)`: 도함수 그래프
- x 범위: `np.linspace(-6, 6, 500)`
- 선택된 함수만 그리기 (체크박스 상태에 따라)
- 각 함수별 고유 색상 + 범례

**UI 컨트롤:**
- `QCheckBox` × 4: Sigmoid, Tanh, ReLU, Leaky ReLU
- `QSlider`: Leaky ReLU α 값 (0.001~0.3)
- 체크박스 `stateChanged` 시그널로 즉시 갱신 (별도 버튼 불필요)

### 4.3 Tab 3: Forward Propagation

**로직 클래스: `SimpleNetwork`**
```python
class SimpleNetwork:
    def __init__(self):
        self.reset_weights()

    def reset_weights(self):
        np.random.seed(None)  # 매번 다른 랜덤
        self.W1 = np.random.randn(2, 3) * 0.5
        self.b1 = np.zeros(3)
        self.W2 = np.random.randn(3, 1) * 0.5
        self.b2 = np.zeros(1)

    def forward(self, x: np.ndarray) -> dict:
        """단일 입력에 대한 forward pass, 중간값 전부 반환"""
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0, z1)   # ReLU
        z2 = a1 @ self.W2 + self.b2
        a2 = 1 / (1 + np.exp(-z2))  # Sigmoid
        return {"x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2,
                "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2}
```

**시각화:**
- 네트워크 다이어그램: `matplotlib`의 `Circle`, `FancyArrowPatch` 등으로 직접 그리기
  - 입력층 2개 노드, 은닉층 3개 노드, 출력층 1개 노드
  - 각 노드 안에 값 표시 (소수점 3자리)
  - 엣지 굵기 = `abs(weight)` 에 비례, 색상: 양수=파랑, 음수=빨강
- 하단 또는 우측: 레이어별 바 차트 (z1 vs a1, z2 vs a2)

**UI 컨트롤:**
- `QDoubleSpinBox` × 2: x1, x2 입력 (범위 -2.0~2.0, step 0.1)
- `QPushButton("Forward Pass")`: 계산 실행
- `QPushButton("Reset Weights")`: 가중치 재초기화
- `QTextEdit` (읽기 전용): 행렬 연산 과정을 단계별 텍스트로 표시

### 4.4 Tab 4: MLP (XOR)

**로직 클래스: `MLPNumpy`**
```python
class MLPNumpy:
    def __init__(self, hidden_size: int = 4, lr: float = 0.5):
        self.hidden_size = hidden_size
        self.lr = lr
        self._init_weights()

    def _init_weights(self):
        self.W1 = np.random.randn(2, self.hidden_size) * 0.5
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = np.random.randn(self.hidden_size, 1) * 0.5
        self.b2 = np.zeros(1)

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = 1 / (1 + np.exp(-self.z1))  # Sigmoid
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = 1 / (1 + np.exp(-self.z2))  # Sigmoid
        return self.a2

    def backward(self, X, y, output):
        m = X.shape[0]
        dz2 = output - y.reshape(-1, 1)
        dW2 = (1/m) * self.a1.T @ dz2
        db2 = (1/m) * np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.a1 * (1 - self.a1)  # sigmoid derivative
        dW1 = (1/m) * X.T @ dz1
        db1 = (1/m) * np.sum(dz1, axis=0)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train_step(self, X, y) -> float:
        """1 epoch 실행, loss 반환"""
        output = self.forward(X)
        loss = np.mean((output - y.reshape(-1, 1))**2)
        self.backward(X, y, output)
        return loss
```

**비동기 학습 (UI 멈춤 방지):**
```python
# QTimer 기반 배치 학습
self.timer = QTimer()
self.timer.timeout.connect(self._train_batch)

def start_training(self):
    self.mlp = MLPNumpy(hidden_size=self.hidden_combo.value(), lr=self.lr_slider.value())
    self.current_epoch = 0
    self.losses = []
    self.timer.start(0)  # 가능한 빨리, 하지만 이벤트 루프 블록 안 함

def _train_batch(self):
    BATCH = 100  # 한 번에 100 epoch씩
    for _ in range(BATCH):
        if self.current_epoch >= self.max_epochs:
            self.timer.stop()
            return
        loss = self.mlp.train_step(self.X, self.y)
        self.losses.append(loss)
        self.current_epoch += 1
    self.update_plot()  # 100 epoch마다 시각화 갱신
```

**시각화:**
- `subplot(1, 2, 1)`: Loss 곡선
- `subplot(1, 2, 2)`: 결정 경계 컨투어
  - `meshgrid` (해상도 100×100)로 전체 영역 예측
  - `contourf`로 색상 매핑
  - XOR 데이터 포인트 산점도 오버레이

**UI 컨트롤:**
- `QComboBox`: 은닉층 뉴런 수 (2, 4, 8, 16)
- `QSlider`: 학습률 (0.01~2.0)
- `QSlider`: Max Epoch (1000~20000, step 1000)
- `QPushButton("Train")`: 학습 시작
- `QPushButton("Stop")`: 학습 중단
- `QLabel`: 현재 Epoch / Loss 실시간 표시
- `QTableWidget`: 4행 (각 XOR 입력에 대한 예측 vs 정답)

### 4.5 Tab 5: Universal Approximation

**로직 클래스: `UniversalApproxNetwork`**
```python
class UniversalApproxNetwork:
    """1-hidden-layer network with variable neuron count"""
    def __init__(self, n_neurons: int, lr: float = 0.01):
        self.W1 = np.random.randn(1, n_neurons) * 0.5
        self.b1 = np.zeros(n_neurons)
        self.W2 = np.random.randn(n_neurons, 1) * 0.5
        self.b2 = np.zeros(1)
        self.lr = lr

    def forward(self, X):
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)  # ReLU
        self.z2 = self.a1 @ self.W2 + self.b2
        return self.z2  # 회귀이므로 활성화 없음

    def train_step(self, X, y):
        output = self.forward(X)
        loss = np.mean((output - y)**2)
        m = X.shape[0]
        # backward
        dz2 = (2/m) * (output - y)
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(float)  # ReLU derivative
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        return loss
```

**목표 함수 정의:**
```python
TARGET_FUNCTIONS = {
    "Sine Wave":       lambda x: np.sin(2 * np.pi * x),
    "Step Function":   lambda x: (x > 0.5).astype(float),
    "Complex Function": lambda x: np.sin(2*np.pi*x) + 0.5*np.sin(4*np.pi*x) + 0.3*np.cos(6*np.pi*x),
}
```

**학습 데이터**: `x = np.linspace(0, 1, 200).reshape(-1, 1)`, `y = target_func(x)`

**시각화:**
- 단일 플롯: 목표 함수 (점선, 회색) + 신경망 근사 (실선, 파랑)
- 타이틀에 뉴런 수와 MSE 표시

**UI 컨트롤:**
- `QComboBox`: 목표 함수 선택
- `QSlider`: 뉴런 수 (1~100)
- `QSlider`: Epoch 수 (100~5000)
- `QPushButton("Train")`: 학습 + 시각화
- `QLabel`: MSE 값 표시

---

## 5. matplotlib 임베딩 패턴

모든 탭에서 동일하게 사용하는 matplotlib 임베딩 코드:

```python
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.figure import Figure

class MplCanvas(FigureCanvas):
    def __init__(self, parent=None, figsize=(8, 6)):
        self.fig = Figure(figsize=figsize, tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
```

---

## 6. 한글 폰트 설정

파일 최상단에 다음 설정을 포함한다:

```python
import matplotlib
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False
```

---

## 7. 실행 방법

```bash
cd AIandMLcourse/week3
uv add PySide6 matplotlib numpy
uv run week3_gui.py
```

---

## 8. 코딩 컨벤션

- 타입 힌트 사용
- 클래스 docstring 필수
- 변수명: snake_case
- 상수: UPPER_CASE
- 시각화 갱신 메서드명: `update_plot()`
- 슬라이더 값 변환이 필요한 경우 (예: 0.01 단위) → 정수 슬라이더 + 표시 레이블에서 나누기

---

## 9. 에러 처리

- numpy 연산 중 overflow/underflow → `np.clip` 으로 방지 (특히 sigmoid)
- 학습률이 너무 크면 NaN 발생 가능 → loss가 NaN이면 학습 중단 + 경고 메시지
- XOR 퍼셉트론 학습 실패는 정상 동작 → "선형 분리 불가능" 메시지 표시
