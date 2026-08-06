"""
train_predictor.py
-------------------
합성 워크로드로부터 (과거 window개 주파수 인덱스 -> 다음 인덱스) 지도학습
데이터를 만들고, StackedLSTMClassifier를 MSE 손실(Eq.4/논문 설계)로
학습한다.
"""
from __future__ import annotations
import os
import time
import numpy as np

from workload_generator import generate_workload, WorkloadConfig
from freq_table import build_frequency_table, demand_to_freq_index
from lstm_numpy import StackedLSTMClassifier

_SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
_DEFAULT_OUT_PATH = os.path.join(_SCRIPT_DIR, "..", "results", "predictor.npz")


def build_windows(z_seq: np.ndarray, window: int):
    T = len(z_seq)
    xs, ys = [], []
    for i in range(window, T):
        xs.append(z_seq[i - window:i])
        ys.append(z_seq[i])
    return np.stack(xs), np.array(ys, dtype=np.int64)


def train_val_split(X, y, val_ratio=0.15, seed=0):
    rng = np.random.default_rng(seed)
    n = len(X)
    idx = rng.permutation(n)
    n_val = int(n * val_ratio)
    val_idx, train_idx = idx[:n_val], idx[n_val:]
    return (X[train_idx], y[train_idx]), (X[val_idx], y[val_idx])


def iterate_minibatches(X, y, batch_size, rng):
    n = len(X)
    idx = rng.permutation(n)
    for start in range(0, n, batch_size):
        b = idx[start:start + batch_size]
        yield X[b], y[b]


def accuracy(model, X, y):
    pred = model.predict_index(X)
    return float((pred == y).mean())


def main(window=8, n_layers=2, hidden_dim=10, m=12, epochs=25, batch_size=64, lr=0.02,
          n_sessions=250, seed=0, out_path=None):
    if out_path is None:
        out_path = _DEFAULT_OUT_PATH
    os.makedirs(os.path.dirname(os.path.abspath(out_path)), exist_ok=True)

    print("1) 합성 워크로드 생성 중...")
    demand, types = generate_workload(WorkloadConfig(n_sessions=n_sessions, seed=seed))
    ft = build_frequency_table(m=m)
    f_min, f_max = ft[0], ft[-1]
    z_seq = demand_to_freq_index(demand, ft, f_min, f_max)
    print(f"   길이={len(z_seq)}, 주파수 인덱스 분포(0~{m-1}): "
          f"{np.bincount(z_seq, minlength=m)}")

    print("2) 슬라이딩 윈도우 데이터셋 구성 중...")
    X, y = build_windows(z_seq, window)
    (Xtr, ytr), (Xval, yval) = train_val_split(X, y, seed=seed)
    print(f"   train={len(Xtr)}, val={len(Xval)}")

    model = StackedLSTMClassifier(m, n_layers=n_layers, hidden_dim=hidden_dim, seed=seed)
    rng = np.random.default_rng(seed)
    baseline_acc = float((ytr == np.bincount(ytr).argmax()).mean())
    print(f"   baseline(최빈값 예측기) train accuracy = {baseline_acc:.3f}")

    print("3) 학습 시작 (validation accuracy 기준 early stopping)...")
    t0 = time.time()
    best_acc, best_params, best_epoch = -1.0, None, 0
    for ep in range(1, epochs + 1):
        losses = []
        for xb, yb in iterate_minibatches(Xtr, ytr, batch_size, rng):
            losses.append(model.train_step(xb, yb, lr=lr))
        val_acc = accuracy(model, Xval, yval)
        marker = ""
        if val_acc > best_acc:
            best_acc, best_epoch = val_acc, ep
            best_params = {k: v.copy() for k, v in model.params().items()}
            marker = "  *best*"
        print(f"   epoch {ep:2d}  train_MSE={np.mean(losses):.4f}  "
              f"val_acc={val_acc:.3f}{marker}")
    for k, v in best_params.items():
        model.params()[k][...] = v
    print(f"   학습 완료 ({time.time()-t0:.1f}s) — best epoch={best_epoch}, "
          f"best val_acc={best_acc:.3f} (baseline={baseline_acc:.3f})")

    model.save(out_path)
    print(f"4) 모델 저장 완료 -> {out_path}")
    return model, ft, (f_min, f_max)


if __name__ == "__main__":
    main()
