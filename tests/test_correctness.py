"""
tests/test_correctness.py
--------------------------
이 프로젝트의 핵심 구현이 올바른지 검증하는 테스트.

1. test_lstm_gradient_check_L1/L2/L3
   NumPy로 직접 구현한 다층 LSTM + softmax-MSE의 BPTT 역전파가 올바른지,
   수치미분과 비교하여 검증한다 (스택 층 수 1/2/3 모두).
2. test_cost_formula_matches_eq13
   Eq.(13) 계산량 공식이 손으로 계산한 값과 일치하는지 확인한다.
3. test_oracle_never_degrades
   Oracle 정책은 정의상 항상 정확히 필요한 만큼만 주파수를 설정하므로,
   어떤 워크로드에서도 성능 저하(degradation)가 0이어야 한다.
4. test_neuro_margin_reduces_degradation
   안전 마진(margin)을 늘릴수록 Neuro-Governor의 성능 저하율이 커지지
   않아야 한다 (단조 비증가) — 이 프로젝트가 추가한 안전장치가 실제로
   의도대로 동작하는지 확인.

실행 방법
    cd src && python3 -m pytest ../tests -q
    (pytest 없이) python3 tests/test_correctness.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

import numpy as np
from lstm_numpy import StackedLSTMClassifier, _gradient_check
from cost_model import forward_cost
from workload_generator import generate_workload, WorkloadConfig
from freq_table import build_frequency_table, demand_to_freq_index
from governors import simulate_oracle, evaluate
from run_experiment import simulate_neuro_with_margin


def test_lstm_gradient_check_L1():
    _gradient_check(n_layers=1)


def test_lstm_gradient_check_L2():
    _gradient_check(n_layers=2)


def test_lstm_gradient_check_L3():
    _gradient_check(n_layers=3)


def test_cost_formula_matches_eq13():
    # 손으로 계산: L=2, N=10, m=12
    # p = L(4N^2 + 5Nm + 8N) + 2m
    L, N, m = 2, 10, 12
    expected = L * (4 * N**2 + 5 * N * m + 8 * N) + 2 * m
    assert forward_cost(L, N, m) == expected
    # 논문 예시 값과 자릿수가 맞는지도 확인 (수천 단위)
    assert 1000 < forward_cost(L, N, m) < 10000


def test_oracle_never_degrades():
    demand, _ = generate_workload(WorkloadConfig(n_sessions=60, seed=7))
    ft = build_frequency_table(m=12)
    f_min, f_max = ft[0], ft[-1]
    z_true = demand_to_freq_index(demand, ft, f_min, f_max)
    oracle_idx = simulate_oracle(z_true)
    res = evaluate(oracle_idx, demand, ft, f_min, f_max)
    assert res["degradation_rate"] == 0.0, "Oracle은 정의상 성능 저하가 없어야 합니다"
    assert res["avg_deficit"] == 0.0


def test_neuro_margin_reduces_degradation():
    demand, _ = generate_workload(WorkloadConfig(n_sessions=250, seed=0))
    ft = build_frequency_table(m=12)
    f_min, f_max = ft[0], ft[-1]
    z_seq = demand_to_freq_index(demand, ft, f_min, f_max)

    window = 8
    from train_predictor import build_windows, train_val_split, iterate_minibatches
    X, y = build_windows(z_seq, window)
    (Xtr, ytr), (Xval, yval) = train_val_split(X, y, seed=0)

    model = StackedLSTMClassifier(12, n_layers=1, hidden_dim=10, seed=0)
    rng = np.random.default_rng(0)
    for _ in range(8):  # 짧게만 학습 (테스트 속도를 위해) — 정확도보다 단조성 확인이 목적
        for xb, yb in iterate_minibatches(Xtr, ytr, 64, rng):
            model.train_step(xb, yb, lr=0.02)

    rates = []
    for margin in [0, 1, 2, 3]:
        idx = simulate_neuro_with_margin(z_seq, model, window, 12, margin)
        res = evaluate(idx, demand, ft, f_min, f_max, warmup_len=window)
        rates.append(res["degradation_rate"])

    # 마진이 커질수록 저하율이 늘어나서는 안 된다 (단조 비증가)
    assert all(rates[i] >= rates[i + 1] - 1e-9 for i in range(len(rates) - 1)), (
        f"마진을 늘렸는데 저하율이 오히려 증가했습니다: {rates}"
    )


if __name__ == "__main__":
    test_lstm_gradient_check_L1(); print("PASSED: test_lstm_gradient_check_L1")
    test_lstm_gradient_check_L2(); print("PASSED: test_lstm_gradient_check_L2")
    test_lstm_gradient_check_L3(); print("PASSED: test_lstm_gradient_check_L3")
    test_cost_formula_matches_eq13(); print("PASSED: test_cost_formula_matches_eq13")
    test_oracle_never_degrades(); print("PASSED: test_oracle_never_degrades")
    test_neuro_margin_reduces_degradation(); print("PASSED: test_neuro_margin_reduces_degradation")
    print("\nAll tests passed.")
