"""
Week 3: Neural Network Fundamentals — PySide6 Interactive Visualizer
5개 Lab을 하나의 GUI 앱으로 통합:
  Tab 1: Perceptron
  Tab 2: Activation Functions
  Tab 3: Forward Propagation
  Tab 4: MLP (XOR)
  Tab 5: Universal Approximation
"""

import matplotlib
matplotlib.use('QtAgg')
matplotlib.rcParams['font.family'] = 'Malgun Gothic'
matplotlib.rcParams['axes.unicode_minus'] = False

import sys
import numpy as np
from matplotlib.figure import Figure
from matplotlib.backends.backend_qtagg import FigureCanvasQTAgg as FigureCanvas
from matplotlib.patches import FancyArrowPatch, Circle

from PySide6.QtWidgets import (
    QApplication, QMainWindow, QTabWidget, QWidget, QVBoxLayout, QHBoxLayout,
    QGroupBox, QLabel, QSlider, QPushButton, QComboBox, QCheckBox,
    QDoubleSpinBox, QTextEdit, QTableWidget, QTableWidgetItem, QSizePolicy,
    QMessageBox, QRadioButton, QButtonGroup,
)
from PySide6.QtCore import Qt, QTimer
from PySide6.QtGui import QFont

# ─────────────────────────────────────────────────────────────
# 데이터셋 상수
# ─────────────────────────────────────────────────────────────
GATES = {
    "AND": (np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), np.array([0, 0, 0, 1])),
    "OR":  (np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), np.array([0, 1, 1, 1])),
    "XOR": (np.array([[0, 0], [0, 1], [1, 0], [1, 1]]), np.array([0, 1, 1, 0])),
}

TARGET_FUNCTIONS = {
    "Sine Wave":        lambda x: np.sin(2 * np.pi * x),
    "Step Function":    lambda x: (x > 0.5).astype(float),
    "Complex Function": lambda x: np.sin(2 * np.pi * x) + 0.5 * np.sin(4 * np.pi * x) + 0.3 * np.cos(6 * np.pi * x),
}

XOR_X = np.array([[0, 0], [0, 1], [1, 0], [1, 1]], dtype=float)
XOR_Y = np.array([0, 1, 1, 0], dtype=float)


# ─────────────────────────────────────────────────────────────
# 활성화 함수
# ─────────────────────────────────────────────────────────────
def sigmoid(x: np.ndarray) -> np.ndarray:
    return 1 / (1 + np.exp(-np.clip(x, -500, 500)))

def sigmoid_d(x: np.ndarray) -> np.ndarray:
    s = sigmoid(x)
    return s * (1 - s)

def tanh_(x: np.ndarray) -> np.ndarray:
    return np.tanh(x)

def tanh_d(x: np.ndarray) -> np.ndarray:
    return 1 - np.tanh(x) ** 2

def relu(x: np.ndarray) -> np.ndarray:
    return np.maximum(0, x)

def relu_d(x: np.ndarray) -> np.ndarray:
    return (x > 0).astype(float)

def leaky_relu(x: np.ndarray, a: float = 0.01) -> np.ndarray:
    return np.where(x > 0, x, a * x)

def leaky_relu_d(x: np.ndarray, a: float = 0.01) -> np.ndarray:
    return np.where(x > 0, 1.0, a)


# ─────────────────────────────────────────────────────────────
# 신경망 로직 클래스
# ─────────────────────────────────────────────────────────────
class Perceptron:
    """단일 퍼셉트론 — AND/OR/XOR 학습"""

    def __init__(self, input_size: int, lr: float = 0.1):
        self.weights = np.random.randn(input_size) * 0.1
        self.bias = np.random.randn() * 0.1
        self.lr = lr

    def activation(self, x: float) -> int:
        return 1 if x >= 0 else 0

    def predict(self, inputs: np.ndarray) -> int:
        return self.activation(np.dot(inputs, self.weights) + self.bias)

    def train(self, X: np.ndarray, y: np.ndarray, epochs: int) -> list:
        """학습 실행, epoch별 loss 리스트 반환"""
        losses = []
        for _ in range(epochs):
            total_error = 0
            for xi, yi in zip(X, y):
                pred = self.predict(xi)
                error = yi - pred
                self.weights += self.lr * error * xi
                self.bias += self.lr * error
                total_error += abs(error)
            losses.append(total_error / len(X))
        return losses


class SimpleNetwork:
    """2-layer forward pass용: Input(2) → Hidden(3, ReLU) → Output(1, Sigmoid)"""

    def __init__(self):
        self.reset_weights()

    def reset_weights(self):
        np.random.seed(None)
        self.W1 = np.random.randn(2, 3) * 0.5
        self.b1 = np.zeros(3)
        self.W2 = np.random.randn(3, 1) * 0.5
        self.b2 = np.zeros(1)

    def forward(self, x: np.ndarray) -> dict:
        """단일 입력에 대한 forward pass, 중간값 전부 반환"""
        z1 = x @ self.W1 + self.b1
        a1 = np.maximum(0, z1)
        z2 = a1 @ self.W2 + self.b2
        a2 = sigmoid(z2)
        return {
            "x": x, "z1": z1, "a1": a1, "z2": z2, "a2": a2,
            "W1": self.W1, "b1": self.b1, "W2": self.W2, "b2": self.b2,
        }


class MLPNumpy:
    """Backpropagation 포함 MLP — XOR 문제 해결"""

    def __init__(self, hidden_size: int = 4, lr: float = 0.5):
        self.hidden_size = hidden_size
        self.lr = lr
        self._init_weights()

    def _init_weights(self):
        self.W1 = np.random.randn(2, self.hidden_size) * 0.5
        self.b1 = np.zeros(self.hidden_size)
        self.W2 = np.random.randn(self.hidden_size, 1) * 0.5
        self.b2 = np.zeros(1)
        self.z1 = self.a1 = self.z2 = self.a2 = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = sigmoid(self.z1)
        self.z2 = self.a1 @ self.W2 + self.b2
        self.a2 = sigmoid(self.z2)
        return self.a2

    def backward(self, X: np.ndarray, y: np.ndarray, output: np.ndarray):
        m = X.shape[0]
        dz2 = output - y.reshape(-1, 1)
        dW2 = (1 / m) * self.a1.T @ dz2
        db2 = (1 / m) * np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * self.a1 * (1 - self.a1)
        dW1 = (1 / m) * X.T @ dz1
        db1 = (1 / m) * np.sum(dz1, axis=0)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1

    def train_step(self, X: np.ndarray, y: np.ndarray) -> float:
        """1 epoch 실행, loss 반환"""
        output = self.forward(X)
        loss = float(np.mean((output - y.reshape(-1, 1)) ** 2))
        self.backward(X, y, output)
        return loss


class UniversalApproxNetwork:
    """1-hidden-layer, 가변 뉴런 수 — 함수 근사"""

    def __init__(self, n_neurons: int, lr: float = 0.01):
        self.W1 = np.random.randn(1, n_neurons) * 0.5
        self.b1 = np.zeros(n_neurons)
        self.W2 = np.random.randn(n_neurons, 1) * 0.5
        self.b2 = np.zeros(1)
        self.lr = lr
        self.z1 = self.a1 = None

    def forward(self, X: np.ndarray) -> np.ndarray:
        self.z1 = X @ self.W1 + self.b1
        self.a1 = np.maximum(0, self.z1)
        return self.a1 @ self.W2 + self.b2

    def train_step(self, X: np.ndarray, y: np.ndarray) -> float:
        output = self.forward(X)
        loss = float(np.mean((output - y) ** 2))
        m = X.shape[0]
        dz2 = (2 / m) * (output - y)
        dW2 = self.a1.T @ dz2
        db2 = np.sum(dz2, axis=0)
        da1 = dz2 @ self.W2.T
        dz1 = da1 * (self.z1 > 0).astype(float)
        dW1 = X.T @ dz1
        db1 = np.sum(dz1, axis=0)
        self.W2 -= self.lr * dW2
        self.b2 -= self.lr * db2
        self.W1 -= self.lr * dW1
        self.b1 -= self.lr * db1
        return loss


# ─────────────────────────────────────────────────────────────
# Matplotlib 캔버스
# ─────────────────────────────────────────────────────────────
class MplCanvas(FigureCanvas):
    """PySide6에 matplotlib Figure를 임베딩하는 캔버스"""

    def __init__(self, parent=None, figsize: tuple = (10, 6)):
        self.fig = Figure(figsize=figsize, tight_layout=True)
        super().__init__(self.fig)
        self.setParent(parent)
        self.setSizePolicy(QSizePolicy.Expanding, QSizePolicy.Expanding)


# ─────────────────────────────────────────────────────────────
# Tab 1: Perceptron
# ─────────────────────────────────────────────────────────────
class Tab1_Perceptron(QWidget):
    """퍼셉트론 학습 및 결정 경계 시각화"""

    def __init__(self):
        super().__init__()
        self._build_ui()

    def _build_ui(self):
        main = QHBoxLayout(self)

        # ── 좌측 컨트롤 패널 ──
        ctrl = QVBoxLayout()
        ctrl.setAlignment(Qt.AlignTop)
        ctrl_widget = QWidget()
        ctrl_widget.setLayout(ctrl)
        ctrl_widget.setFixedWidth(300)

        # 게이트 선택
        gate_group = QGroupBox("논리 게이트 선택")
        gate_layout = QVBoxLayout()
        self.gate_combo = QComboBox()
        self.gate_combo.addItems(["AND", "OR", "XOR"])
        gate_layout.addWidget(self.gate_combo)
        gate_group.setLayout(gate_layout)
        ctrl.addWidget(gate_group)

        # 파라미터
        param_group = QGroupBox("학습 파라미터")
        param_layout = QVBoxLayout()

        param_layout.addWidget(QLabel("학습률 (η):"))
        self.lr_label = QLabel("0.10")
        self.lr_slider = QSlider(Qt.Horizontal)
        self.lr_slider.setRange(1, 100)
        self.lr_slider.setValue(10)
        self.lr_slider.valueChanged.connect(
            lambda v: self.lr_label.setText(f"{v / 100:.2f}")
        )
        param_layout.addWidget(self.lr_slider)
        param_layout.addWidget(self.lr_label)

        param_layout.addWidget(QLabel("Epoch 수:"))
        self.epoch_label = QLabel("100")
        self.epoch_slider = QSlider(Qt.Horizontal)
        self.epoch_slider.setRange(10, 200)
        self.epoch_slider.setValue(100)
        self.epoch_slider.valueChanged.connect(
            lambda v: self.epoch_label.setText(str(v))
        )
        param_layout.addWidget(self.epoch_slider)
        param_layout.addWidget(self.epoch_label)

        param_group.setLayout(param_layout)
        ctrl.addWidget(param_group)

        # Train 버튼
        self.train_btn = QPushButton("Train")
        self.train_btn.clicked.connect(self._train)
        ctrl.addWidget(self.train_btn)

        # 결과 표시
        result_group = QGroupBox("학습 결과")
        result_layout = QVBoxLayout()
        self.result_label = QLabel("아직 학습 전")
        self.result_label.setWordWrap(True)
        result_layout.addWidget(self.result_label)

        self.table = QTableWidget(4, 3)
        self.table.setHorizontalHeaderLabels(["입력", "정답", "예측"])
        self.table.setMaximumHeight(140)
        result_layout.addWidget(self.table)
        result_group.setLayout(result_layout)
        ctrl.addWidget(result_group)

        ctrl.addStretch()
        main.addWidget(ctrl_widget)

        # ── 우측 시각화 ──
        self.canvas = MplCanvas(figsize=(10, 5))
        self.ax1 = self.canvas.fig.add_subplot(1, 2, 1)
        self.ax2 = self.canvas.fig.add_subplot(1, 2, 2)
        main.addWidget(self.canvas)

    def _train(self):
        gate = self.gate_combo.currentText()
        X, y = GATES[gate]
        lr = self.lr_slider.value() / 100
        epochs = self.epoch_slider.value()

        perceptron = Perceptron(input_size=2, lr=lr)
        losses = perceptron.train(X, y, epochs)

        # 정확도
        preds = [perceptron.predict(xi) for xi in X]
        acc = np.mean(np.array(preds) == y)

        # 결과 레이블
        w1, w2 = perceptron.weights
        b = perceptron.bias
        info = (
            f"가중치: w1={w1:.3f}, w2={w2:.3f}\n"
            f"편향: b={b:.3f}\n"
            f"정확도: {acc * 100:.1f}%"
        )
        if gate == "XOR":
            info += "\n⚠ XOR은 선형 분리 불가능 — 학습 실패 정상"
        self.result_label.setText(info)

        # 테이블
        gate_labels = ["(0,0)", "(0,1)", "(1,0)", "(1,1)"]
        for i in range(4):
            self.table.setItem(i, 0, QTableWidgetItem(gate_labels[i]))
            self.table.setItem(i, 1, QTableWidgetItem(str(int(y[i]))))
            self.table.setItem(i, 2, QTableWidgetItem(str(preds[i])))

        # 시각화
        self.ax1.clear()
        self.ax2.clear()

        # 산점도
        for xi, yi in zip(X, y):
            color = 'bs' if yi == 1 else 'ro'
            self.ax1.plot(xi[0], xi[1], color, markersize=12)

        # 결정 경계
        xx = np.linspace(-0.5, 1.5, 300)
        if abs(w2) > 1e-6:
            yy = -(w1 * xx + b) / w2
            self.ax1.plot(xx, yy, 'g-', linewidth=2, label='결정 경계')

        # 배경 색상 (meshgrid)
        x1g, x2g = np.meshgrid(np.linspace(-0.5, 1.5, 100), np.linspace(-0.5, 1.5, 100))
        grid = np.c_[x1g.ravel(), x2g.ravel()]
        z = np.array([perceptron.predict(p) for p in grid]).reshape(x1g.shape)
        self.ax1.contourf(x1g, x2g, z, alpha=0.3, cmap='RdYlBu')

        self.ax1.set_xlim(-0.5, 1.5)
        self.ax1.set_ylim(-0.5, 1.5)
        self.ax1.set_title(f"{gate} 게이트 — 결정 경계")
        self.ax1.set_xlabel("x1")
        self.ax1.set_ylabel("x2")
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        # Loss 곡선
        self.ax2.plot(losses, 'b-', linewidth=1.5)
        self.ax2.set_title("학습 Loss 곡선")
        self.ax2.set_xlabel("Epoch")
        self.ax2.set_ylabel("Loss")
        self.ax2.grid(True)

        self.canvas.draw()


# ─────────────────────────────────────────────────────────────
# Tab 2: Activation Functions
# ─────────────────────────────────────────────────────────────
class Tab2_ActivationFunctions(QWidget):
    """활성화 함수 및 도함수 그래프"""

    def __init__(self):
        super().__init__()
        self._build_ui()
        self._update_plot()

    def _build_ui(self):
        main = QHBoxLayout(self)

        # ── 좌측 컨트롤 ──
        ctrl = QVBoxLayout()
        ctrl.setAlignment(Qt.AlignTop)
        ctrl_widget = QWidget()
        ctrl_widget.setLayout(ctrl)
        ctrl_widget.setFixedWidth(300)

        func_group = QGroupBox("함수 선택")
        func_layout = QVBoxLayout()
        self.cb_sigmoid = QCheckBox("Sigmoid")
        self.cb_tanh = QCheckBox("Tanh")
        self.cb_relu = QCheckBox("ReLU")
        self.cb_leaky = QCheckBox("Leaky ReLU")
        self.cb_sigmoid.setChecked(True)
        self.cb_tanh.setChecked(True)
        self.cb_relu.setChecked(True)
        self.cb_leaky.setChecked(True)
        for cb in [self.cb_sigmoid, self.cb_tanh, self.cb_relu, self.cb_leaky]:
            cb.stateChanged.connect(self._update_plot)
            func_layout.addWidget(cb)
        func_group.setLayout(func_layout)
        ctrl.addWidget(func_group)

        # Leaky ReLU α 슬라이더
        alpha_group = QGroupBox("Leaky ReLU α 값")
        alpha_layout = QVBoxLayout()
        self.alpha_label = QLabel("α = 0.010")
        self.alpha_slider = QSlider(Qt.Horizontal)
        self.alpha_slider.setRange(1, 300)
        self.alpha_slider.setValue(10)
        self.alpha_slider.valueChanged.connect(self._on_alpha_changed)
        alpha_layout.addWidget(self.alpha_slider)
        alpha_layout.addWidget(self.alpha_label)
        alpha_group.setLayout(alpha_layout)
        ctrl.addWidget(alpha_group)

        # 특성 설명
        info_group = QGroupBox("함수 특성")
        info_layout = QVBoxLayout()
        info_text = QLabel(
            "<b>Sigmoid</b>: f(x)=1/(1+e⁻ˣ), 범위(0,1)<br>"
            "Vanishing Gradient 문제 있음<br><br>"
            "<b>Tanh</b>: f(x)=tanh(x), 범위(-1,1)<br>"
            "Sigmoid보다 gradient 강함<br><br>"
            "<b>ReLU</b>: f(x)=max(0,x), 범위[0,∞)<br>"
            "계산 효율적, Dead Neuron 가능<br><br>"
            "<b>Leaky ReLU</b>: f(x)=x if x>0 else αx<br>"
            "Dead Neuron 방지"
        )
        info_text.setWordWrap(True)
        info_layout.addWidget(info_text)
        info_group.setLayout(info_layout)
        ctrl.addWidget(info_group)

        ctrl.addStretch()
        main.addWidget(ctrl_widget)

        # ── 우측 시각화 ──
        self.canvas = MplCanvas(figsize=(10, 8))
        self.ax1 = self.canvas.fig.add_subplot(2, 1, 1)
        self.ax2 = self.canvas.fig.add_subplot(2, 1, 2)
        main.addWidget(self.canvas)

    def _on_alpha_changed(self, v: int):
        alpha = v / 1000
        self.alpha_label.setText(f"α = {alpha:.3f}")
        self._update_plot()

    def _update_plot(self):
        self.ax1.clear()
        self.ax2.clear()
        x = np.linspace(-6, 6, 500)
        alpha = self.alpha_slider.value() / 1000

        funcs = [
            (self.cb_sigmoid, sigmoid, sigmoid_d, 'Sigmoid', 'blue'),
            (self.cb_tanh, tanh_, tanh_d, 'Tanh', 'orange'),
            (self.cb_relu, relu, relu_d, 'ReLU', 'green'),
            (self.cb_leaky,
             lambda x_: leaky_relu(x_, alpha),
             lambda x_: leaky_relu_d(x_, alpha),
             f'Leaky ReLU(α={alpha:.3f})', 'red'),
        ]

        for cb, fn, fd, name, color in funcs:
            if cb.isChecked():
                self.ax1.plot(x, fn(x), color=color, label=name, linewidth=2)
                self.ax2.plot(x, fd(x), color=color, label=name, linewidth=2, linestyle='--')

        self.ax1.set_title("활성화 함수")
        self.ax1.set_xlabel("x")
        self.ax1.set_ylabel("f(x)")
        self.ax1.axhline(0, color='k', linewidth=0.5)
        self.ax1.axvline(0, color='k', linewidth=0.5)
        self.ax1.legend()
        self.ax1.grid(True, alpha=0.3)

        self.ax2.set_title("도함수 (Gradient)")
        self.ax2.set_xlabel("x")
        self.ax2.set_ylabel("f'(x)")
        self.ax2.axhline(0, color='k', linewidth=0.5)
        self.ax2.axvline(0, color='k', linewidth=0.5)
        self.ax2.legend()
        self.ax2.grid(True, alpha=0.3)

        self.canvas.fig.tight_layout()
        self.canvas.draw()


# ─────────────────────────────────────────────────────────────
# Tab 3: Forward Propagation
# ─────────────────────────────────────────────────────────────
class Tab3_ForwardPropagation(QWidget):
    """Forward Pass 단계별 시각화"""

    def __init__(self):
        super().__init__()
        self.net = SimpleNetwork()
        self._build_ui()
        self._run_forward()

    def _build_ui(self):
        main = QHBoxLayout(self)

        # ── 좌측 컨트롤 ──
        ctrl = QVBoxLayout()
        ctrl.setAlignment(Qt.AlignTop)
        ctrl_widget = QWidget()
        ctrl_widget.setLayout(ctrl)
        ctrl_widget.setFixedWidth(300)

        input_group = QGroupBox("입력값")
        input_layout = QVBoxLayout()

        input_layout.addWidget(QLabel("x1:"))
        self.spin_x1 = QDoubleSpinBox()
        self.spin_x1.setRange(-2.0, 2.0)
        self.spin_x1.setSingleStep(0.1)
        self.spin_x1.setValue(0.5)
        input_layout.addWidget(self.spin_x1)

        input_layout.addWidget(QLabel("x2:"))
        self.spin_x2 = QDoubleSpinBox()
        self.spin_x2.setRange(-2.0, 2.0)
        self.spin_x2.setSingleStep(0.1)
        self.spin_x2.setValue(0.5)
        input_layout.addWidget(self.spin_x2)

        input_group.setLayout(input_layout)
        ctrl.addWidget(input_group)

        self.forward_btn = QPushButton("Forward Pass")
        self.forward_btn.clicked.connect(self._run_forward)
        ctrl.addWidget(self.forward_btn)

        self.reset_btn = QPushButton("Reset Weights")
        self.reset_btn.clicked.connect(self._reset_weights)
        ctrl.addWidget(self.reset_btn)

        # 연산 과정 텍스트
        calc_group = QGroupBox("행렬 연산 과정")
        calc_layout = QVBoxLayout()
        self.calc_text = QTextEdit()
        self.calc_text.setReadOnly(True)
        self.calc_text.setFont(QFont("Courier New", 9))
        calc_layout.addWidget(self.calc_text)
        calc_group.setLayout(calc_layout)
        ctrl.addWidget(calc_group)

        main.addWidget(ctrl_widget)

        # ── 우측 시각화 ──
        self.canvas = MplCanvas(figsize=(10, 7))
        self.ax_net = self.canvas.fig.add_subplot(1, 2, 1)
        self.ax_bar = self.canvas.fig.add_subplot(1, 2, 2)
        main.addWidget(self.canvas)

    def _reset_weights(self):
        self.net.reset_weights()
        self._run_forward()

    def _run_forward(self):
        x = np.array([self.spin_x1.value(), self.spin_x2.value()])
        result = self.net.forward(x)
        self._update_plot(result)
        self._update_calc_text(result)

    def _update_calc_text(self, r: dict):
        lines = []
        lines.append("=== Forward Pass 단계별 계산 ===\n")
        lines.append(f"입력 x = [{r['x'][0]:.4f}, {r['x'][1]:.4f}]\n")
        lines.append("\n[Layer 1: Hidden (ReLU)]")
        lines.append(f"W1 =\n{np.array2string(r['W1'], precision=3)}")
        lines.append(f"b1 = {np.array2string(r['b1'], precision=3)}")
        lines.append(f"z1 = x @ W1 + b1 = {np.array2string(r['z1'], precision=4)}")
        lines.append(f"a1 = ReLU(z1)    = {np.array2string(r['a1'], precision=4)}\n")
        lines.append("[Layer 2: Output (Sigmoid)]")
        lines.append(f"W2 =\n{np.array2string(r['W2'], precision=3)}")
        lines.append(f"b2 = {np.array2string(r['b2'], precision=3)}")
        lines.append(f"z2 = a1 @ W2 + b2 = {np.array2string(r['z2'], precision=4)}")
        lines.append(f"a2 = σ(z2)        = {np.array2string(r['a2'], precision=4)}")
        lines.append(f"\n최종 출력: {float(r['a2']):.6f}")
        self.calc_text.setText("\n".join(lines))

    def _update_plot(self, r: dict):
        self.ax_net.clear()
        self.ax_bar.clear()

        # ─ 네트워크 다이어그램 ─
        ax = self.ax_net
        ax.set_xlim(0, 4)
        ax.set_ylim(-0.5, 3.5)
        ax.set_aspect('equal')
        ax.axis('off')
        ax.set_title("네트워크 다이어그램")

        # 노드 위치: [layer][node]
        positions = {
            'input':  [(0.5, 3.0), (0.5, 1.0)],
            'hidden': [(2.0, 3.5), (2.0, 2.0), (2.0, 0.5)],
            'output': [(3.5, 2.0)],
        }

        node_values = {
            'input':  [r['x'][0], r['x'][1]],
            'hidden_z': r['z1'],
            'hidden_a': r['a1'],
            'output_z': r['z2'][0],
            'output_a': float(r['a2']),
        }

        # 엣지 (W1)
        for i, inp_pos in enumerate(positions['input']):
            for j, hid_pos in enumerate(positions['hidden']):
                w = r['W1'][i, j]
                lw = max(0.3, min(4.0, abs(w) * 3))
                color = 'blue' if w >= 0 else 'red'
                ax.annotate("", xy=hid_pos, xytext=inp_pos,
                            arrowprops=dict(arrowstyle='->', color=color,
                                            lw=lw, alpha=0.6))

        # 엣지 (W2)
        for j, hid_pos in enumerate(positions['hidden']):
            out_pos = positions['output'][0]
            w = r['W2'][j, 0]
            lw = max(0.3, min(4.0, abs(w) * 3))
            color = 'blue' if w >= 0 else 'red'
            ax.annotate("", xy=out_pos, xytext=hid_pos,
                        arrowprops=dict(arrowstyle='->', color=color,
                                        lw=lw, alpha=0.6))

        # 노드 원 그리기
        r_circle = 0.28
        for pos, val in zip(positions['input'], node_values['input']):
            c = Circle(pos, r_circle, color='lightyellow', ec='black', zorder=5)
            ax.add_patch(c)
            ax.text(pos[0], pos[1], f"{val:.2f}", ha='center', va='center', fontsize=8, zorder=6)
        ax.text(0.5, -0.15, "입력층", ha='center', fontsize=9)

        for k, pos in enumerate(positions['hidden']):
            z_val = node_values['hidden_z'][k]
            a_val = node_values['hidden_a'][k]
            c = Circle(pos, r_circle, color='lightblue', ec='black', zorder=5)
            ax.add_patch(c)
            ax.text(pos[0], pos[1] + 0.1, f"z={z_val:.2f}", ha='center', va='center', fontsize=7, zorder=6)
            ax.text(pos[0], pos[1] - 0.12, f"a={a_val:.2f}", ha='center', va='center', fontsize=7, zorder=6)
        ax.text(2.0, -0.15, "은닉층(ReLU)", ha='center', fontsize=9)

        out_pos = positions['output'][0]
        c = Circle(out_pos, r_circle, color='lightgreen', ec='black', zorder=5)
        ax.add_patch(c)
        ax.text(out_pos[0], out_pos[1] + 0.1,
                f"z={float(node_values['output_z']):.2f}", ha='center', va='center', fontsize=7, zorder=6)
        ax.text(out_pos[0], out_pos[1] - 0.12,
                f"a={node_values['output_a']:.2f}", ha='center', va='center', fontsize=7, zorder=6)
        ax.text(3.5, -0.15, "출력층(σ)", ha='center', fontsize=9)

        # ─ 바 차트 ─
        categories = ['z1[0]', 'z1[1]', 'z1[2]', 'a1[0]', 'a1[1]', 'a1[2]', 'z2', 'a2']
        values = list(r['z1']) + list(r['a1']) + [float(r['z2'][0]), float(r['a2'])]
        colors = ['steelblue'] * 3 + ['lightblue'] * 3 + ['salmon', 'lightgreen']
        self.ax_bar.bar(categories, values, color=colors)
        self.ax_bar.set_title("레이어별 활성화 값")
        self.ax_bar.set_ylabel("값")
        self.ax_bar.axhline(0, color='k', linewidth=0.8)
        self.ax_bar.tick_params(axis='x', rotation=45)
        self.ax_bar.grid(True, axis='y', alpha=0.3)

        self.canvas.fig.tight_layout()
        self.canvas.draw()


# ─────────────────────────────────────────────────────────────
# Tab 4: MLP (XOR)
# ─────────────────────────────────────────────────────────────
class Tab4_MLP(QWidget):
    """MLP로 XOR 문제 해결 — QTimer 비동기 학습"""

    BATCH_SIZE = 100  # 한 번에 처리할 epoch 수

    def __init__(self):
        super().__init__()
        self.mlp: MLPNumpy | None = None
        self.losses: list = []
        self.current_epoch = 0
        self.max_epochs = 5000
        self.is_training = False

        self.timer = QTimer()
        self.timer.timeout.connect(self._train_batch)

        self._build_ui()
        self._draw_initial()

    def _build_ui(self):
        main = QHBoxLayout(self)

        # ── 좌측 컨트롤 ──
        ctrl = QVBoxLayout()
        ctrl.setAlignment(Qt.AlignTop)
        ctrl_widget = QWidget()
        ctrl_widget.setLayout(ctrl)
        ctrl_widget.setFixedWidth(300)

        param_group = QGroupBox("학습 파라미터")
        param_layout = QVBoxLayout()

        param_layout.addWidget(QLabel("은닉층 뉴런 수:"))
        self.hidden_combo = QComboBox()
        self.hidden_combo.addItems(["2", "4", "8", "16"])
        self.hidden_combo.setCurrentIndex(1)
        param_layout.addWidget(self.hidden_combo)

        param_layout.addWidget(QLabel("학습률:"))
        self.lr_label = QLabel("0.50")
        self.lr_slider = QSlider(Qt.Horizontal)
        self.lr_slider.setRange(1, 200)
        self.lr_slider.setValue(50)
        self.lr_slider.valueChanged.connect(
            lambda v: self.lr_label.setText(f"{v / 100:.2f}")
        )
        param_layout.addWidget(self.lr_slider)
        param_layout.addWidget(self.lr_label)

        param_layout.addWidget(QLabel("최대 Epoch:"))
        self.epoch_label = QLabel("5000")
        self.epoch_slider = QSlider(Qt.Horizontal)
        self.epoch_slider.setRange(1, 20)
        self.epoch_slider.setValue(5)
        self.epoch_slider.valueChanged.connect(
            lambda v: self.epoch_label.setText(str(v * 1000))
        )
        param_layout.addWidget(self.epoch_slider)
        param_layout.addWidget(self.epoch_label)

        param_group.setLayout(param_layout)
        ctrl.addWidget(param_group)

        btn_layout = QHBoxLayout()
        self.train_btn = QPushButton("Train")
        self.train_btn.clicked.connect(self._start_training)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._stop_training)
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.train_btn)
        btn_layout.addWidget(self.stop_btn)
        ctrl.addLayout(btn_layout)

        # 상태 표시
        self.status_label = QLabel("학습 대기 중")
        self.status_label.setWordWrap(True)
        ctrl.addWidget(self.status_label)

        # 예측 테이블
        result_group = QGroupBox("XOR 예측 결과")
        result_layout = QVBoxLayout()
        self.table = QTableWidget(4, 4)
        self.table.setHorizontalHeaderLabels(["x1", "x2", "정답", "예측"])
        result_layout.addWidget(self.table)
        result_group.setLayout(result_layout)
        ctrl.addWidget(result_group)

        ctrl.addStretch()
        main.addWidget(ctrl_widget)

        # ── 우측 시각화 ──
        self.canvas = MplCanvas(figsize=(10, 5))
        self.ax1 = self.canvas.fig.add_subplot(1, 2, 1)
        self.ax2 = self.canvas.fig.add_subplot(1, 2, 2)
        main.addWidget(self.canvas)

    def _draw_initial(self):
        self.ax1.set_title("학습 Loss 곡선")
        self.ax1.set_xlabel("Epoch")
        self.ax1.set_ylabel("Loss")
        self.ax1.grid(True)

        self.ax2.set_title("결정 경계")
        self.ax2.set_xlabel("x1")
        self.ax2.set_ylabel("x2")
        # XOR 데이터 포인트만 표시
        for xi, yi in zip(XOR_X, XOR_Y):
            m = 'bs' if yi == 1 else 'ro'
            self.ax2.plot(xi[0], xi[1], m, markersize=12)
        self.canvas.draw()

    def _start_training(self):
        hidden = int(self.hidden_combo.currentText())
        lr = self.lr_slider.value() / 100
        self.max_epochs = self.epoch_slider.value() * 1000
        self.mlp = MLPNumpy(hidden_size=hidden, lr=lr)
        self.losses = []
        self.current_epoch = 0
        self.is_training = True
        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.timer.start(0)

    def _stop_training(self):
        self.timer.stop()
        self.is_training = False
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("학습 중단됨")

    def _train_batch(self):
        for _ in range(self.BATCH_SIZE):
            if self.current_epoch >= self.max_epochs:
                self.timer.stop()
                self.is_training = False
                self.train_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                self.status_label.setText("학습 완료!")
                self._update_plot()
                return
            loss = self.mlp.train_step(XOR_X, XOR_Y)
            if np.isnan(loss):
                self.timer.stop()
                self.is_training = False
                self.train_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                QMessageBox.warning(self, "경고", "Loss가 NaN이 되었습니다.\n학습률을 낮춰 보세요.")
                return
            self.losses.append(loss)
            self.current_epoch += 1
        self._update_plot()

    def _update_plot(self):
        self.ax1.clear()
        self.ax2.clear()

        # Loss 곡선
        self.ax1.plot(self.losses, 'b-', linewidth=1)
        self.ax1.set_title(f"Loss 곡선 (Epoch {self.current_epoch})")
        self.ax1.set_xlabel("Epoch")
        self.ax1.set_ylabel("Loss")
        self.ax1.grid(True)

        # 결정 경계 컨투어
        if self.mlp is not None:
            x1g, x2g = np.meshgrid(np.linspace(-0.2, 1.2, 100), np.linspace(-0.2, 1.2, 100))
            grid = np.c_[x1g.ravel(), x2g.ravel()]
            z = self.mlp.forward(grid).reshape(x1g.shape)
            self.ax2.contourf(x1g, x2g, z, levels=20, cmap='coolwarm', alpha=0.7)
            self.ax2.contour(x1g, x2g, z, levels=[0.5], colors='k', linewidths=2)

        for xi, yi in zip(XOR_X, XOR_Y):
            m = 'bs' if yi == 1 else 'ro'
            self.ax2.plot(xi[0], xi[1], m, markersize=12)

        loss_now = self.losses[-1] if self.losses else 0
        self.ax2.set_title(f"결정 경계 (Loss={loss_now:.4f})")
        self.ax2.set_xlabel("x1")
        self.ax2.set_ylabel("x2")

        # 정확도 및 테이블
        if self.mlp is not None:
            preds = self.mlp.forward(XOR_X).ravel()
            rounded = (preds > 0.5).astype(int)
            acc = np.mean(rounded == XOR_Y.astype(int)) * 100
            self.status_label.setText(
                f"Epoch: {self.current_epoch} / {self.max_epochs}\n"
                f"Loss: {loss_now:.6f}\n"
                f"정확도: {acc:.1f}%"
            )
            for i in range(4):
                self.table.setItem(i, 0, QTableWidgetItem(str(int(XOR_X[i, 0]))))
                self.table.setItem(i, 1, QTableWidgetItem(str(int(XOR_X[i, 1]))))
                self.table.setItem(i, 2, QTableWidgetItem(str(int(XOR_Y[i]))))
                self.table.setItem(i, 3, QTableWidgetItem(f"{preds[i]:.3f}"))

        self.canvas.fig.tight_layout()
        self.canvas.draw()


# ─────────────────────────────────────────────────────────────
# Tab 5: Universal Approximation
# ─────────────────────────────────────────────────────────────
class Tab5_UniversalApproximation(QWidget):
    """신경망의 함수 근사 능력 시각화"""

    BATCH_SIZE = 50

    def __init__(self):
        super().__init__()
        self.net: UniversalApproxNetwork | None = None
        self.current_epoch = 0
        self.max_epochs = 1000
        self.x_data = np.linspace(0, 1, 200).reshape(-1, 1)
        self.y_data = None

        self.timer = QTimer()
        self.timer.timeout.connect(self._train_batch)

        self._build_ui()
        self._update_target()

    def _build_ui(self):
        main = QHBoxLayout(self)

        # ── 좌측 컨트롤 ──
        ctrl = QVBoxLayout()
        ctrl.setAlignment(Qt.AlignTop)
        ctrl_widget = QWidget()
        ctrl_widget.setLayout(ctrl)
        ctrl_widget.setFixedWidth(300)

        param_group = QGroupBox("근사 설정")
        param_layout = QVBoxLayout()

        param_layout.addWidget(QLabel("목표 함수:"))
        self.func_combo = QComboBox()
        self.func_combo.addItems(list(TARGET_FUNCTIONS.keys()))
        self.func_combo.currentTextChanged.connect(self._update_target)
        param_layout.addWidget(self.func_combo)

        param_layout.addWidget(QLabel("은닉 뉴런 수:"))
        self.neuron_label = QLabel("20")
        self.neuron_slider = QSlider(Qt.Horizontal)
        self.neuron_slider.setRange(1, 100)
        self.neuron_slider.setValue(20)
        self.neuron_slider.valueChanged.connect(
            lambda v: self.neuron_label.setText(str(v))
        )
        param_layout.addWidget(self.neuron_slider)
        param_layout.addWidget(self.neuron_label)

        param_layout.addWidget(QLabel("Epoch 수:"))
        self.epoch_label = QLabel("1000")
        self.epoch_slider = QSlider(Qt.Horizontal)
        self.epoch_slider.setRange(1, 50)
        self.epoch_slider.setValue(10)
        self.epoch_slider.valueChanged.connect(
            lambda v: self.epoch_label.setText(str(v * 100))
        )
        param_layout.addWidget(self.epoch_slider)
        param_layout.addWidget(self.epoch_label)

        param_group.setLayout(param_layout)
        ctrl.addWidget(param_group)

        btn_layout = QHBoxLayout()
        self.train_btn = QPushButton("Train")
        self.train_btn.clicked.connect(self._start_training)
        self.stop_btn = QPushButton("Stop")
        self.stop_btn.clicked.connect(self._stop_training)
        self.stop_btn.setEnabled(False)
        btn_layout.addWidget(self.train_btn)
        btn_layout.addWidget(self.stop_btn)
        ctrl.addLayout(btn_layout)

        self.mse_label = QLabel("MSE: -")
        self.status_label = QLabel("학습 대기 중")
        ctrl.addWidget(self.mse_label)
        ctrl.addWidget(self.status_label)

        ctrl.addStretch()
        main.addWidget(ctrl_widget)

        # ── 우측 시각화 ──
        self.canvas = MplCanvas(figsize=(10, 6))
        self.ax = self.canvas.fig.add_subplot(1, 1, 1)
        main.addWidget(self.canvas)

    def _update_target(self):
        func_name = self.func_combo.currentText()
        fn = TARGET_FUNCTIONS[func_name]
        self.y_data = fn(self.x_data)
        self._draw_target_only()

    def _draw_target_only(self):
        self.ax.clear()
        self.ax.plot(self.x_data, self.y_data, 'k--', linewidth=2, label='목표 함수', alpha=0.7)
        self.ax.set_title(f"목표: {self.func_combo.currentText()}")
        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()

    def _start_training(self):
        n_neurons = self.neuron_slider.value()
        self.max_epochs = self.epoch_slider.value() * 100
        self.net = UniversalApproxNetwork(n_neurons=n_neurons, lr=0.01)
        self.current_epoch = 0
        self.train_btn.setEnabled(False)
        self.stop_btn.setEnabled(True)
        self.timer.start(0)

    def _stop_training(self):
        self.timer.stop()
        self.train_btn.setEnabled(True)
        self.stop_btn.setEnabled(False)
        self.status_label.setText("학습 중단됨")

    def _train_batch(self):
        for _ in range(self.BATCH_SIZE):
            if self.current_epoch >= self.max_epochs:
                self.timer.stop()
                self.train_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                self.status_label.setText("학습 완료!")
                self._update_plot()
                return
            loss = self.net.train_step(self.x_data, self.y_data)
            if np.isnan(loss):
                self.timer.stop()
                self.train_btn.setEnabled(True)
                self.stop_btn.setEnabled(False)
                QMessageBox.warning(self, "경고", "Loss가 NaN이 되었습니다.")
                return
            self.current_epoch += 1
        self._update_plot()

    def _update_plot(self):
        self.ax.clear()
        n_neurons = self.neuron_slider.value()

        # 목표 함수
        self.ax.plot(self.x_data, self.y_data, 'k--', linewidth=2, label='목표 함수', alpha=0.7)

        # 신경망 근사
        if self.net is not None:
            y_pred = self.net.forward(self.x_data)
            mse = float(np.mean((y_pred - self.y_data) ** 2))
            self.ax.plot(self.x_data, y_pred, 'b-', linewidth=2,
                         label=f'신경망 근사 (뉴런={n_neurons})')
            self.mse_label.setText(f"MSE: {mse:.6f}")
            self.status_label.setText(
                f"Epoch: {self.current_epoch} / {self.max_epochs}\nMSE: {mse:.6f}"
            )
            self.ax.set_title(
                f"{self.func_combo.currentText()} — 뉴런={n_neurons}, "
                f"Epoch={self.current_epoch}, MSE={mse:.4f}"
            )
        else:
            self.ax.set_title(f"목표: {self.func_combo.currentText()}")

        self.ax.set_xlabel("x")
        self.ax.set_ylabel("y")
        self.ax.legend()
        self.ax.grid(True, alpha=0.3)
        self.canvas.draw()


# ─────────────────────────────────────────────────────────────
# MainWindow
# ─────────────────────────────────────────────────────────────
class MainWindow(QMainWindow):
    """메인 윈도우 — 5개 탭 통합"""

    def __init__(self):
        super().__init__()
        self.setWindowTitle("Week 3: 신경망 기초 인터랙티브 시각화")
        self.setMinimumSize(1200, 800)
        self.resize(1400, 900)

        tabs = QTabWidget()
        tabs.addTab(Tab1_Perceptron(), "1. Perceptron")
        tabs.addTab(Tab2_ActivationFunctions(), "2. Activation Functions")
        tabs.addTab(Tab3_ForwardPropagation(), "3. Forward Propagation")
        tabs.addTab(Tab4_MLP(), "4. MLP (XOR)")
        tabs.addTab(Tab5_UniversalApproximation(), "5. Universal Approximation")

        self.setCentralWidget(tabs)


# ─────────────────────────────────────────────────────────────
# 진입점
# ─────────────────────────────────────────────────────────────
def main():
    app = QApplication(sys.argv)
    app.setStyle("Fusion")
    window = MainWindow()
    window.show()
    sys.exit(app.exec())


if __name__ == "__main__":
    main()
