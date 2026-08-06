"""
governors.py
------------
세 가지 프로세서 주파수 거버너와, 이를 평가하는 공통 시뮬레이터.

1. Interactive Governor (IG) : 논문 관련 연구 절의 서술을 그대로 구현한
   반응형(reactive) 정책 — 직전 시점의 관측 사용률이 임계치를 넘으면
   최대 주파수로 점프하고, 낮으면 한 단계씩 낮춘다. Android 커널 기본
   거버너의 단순화된 모델이다.
2. Neuro-Governor            : 논문이 제안하는 방식 — LSTM이 과거 실제
   필요 주파수 인덱스 시퀀스로부터 다음 시점에 필요한 인덱스를 예측하고,
   그 값으로 미리 주파수를 설정한다 (Eq. 12).
3. Oracle                    : 미래(사실은 '현재'의 실제 요구량)를 그대로
   아는 이론적 최적 — 항상 정확히 필요한 만큼만 주파수를 설정한다.
   전력 소모의 이론적 하한선이자, 성능 저하가 전혀 없는 기준선이다.

세 정책 모두 동일한 시뮬레이터로 평가해, 성능 저하(degradation)와
전력 소모를 함께 측정한다 — 원 논문이 "성능 저하 없이 전력을
절감했다"는 것을 두 가지 지표(Fig.9의 실행시간, Fig.8/11의 전력/에너지)로
따로 보인 것과 같은 구조다.
"""
from __future__ import annotations
import numpy as np

from freq_table import capacity_fraction
from power_model import power_fraction


def simulate_interactive_governor(demand, freq_table, f_min, f_max,
                                     up_th: float = 0.8, down_th: float = 0.3,
                                     rv_min_frac: float = 0.10):
    """반응형 거버너. set_idx[t]는 오직 t 이전 정보로만 결정된다(미래 누수 없음)."""
    T = len(demand)
    m = len(freq_table)
    set_idx = np.zeros(T, dtype=int)
    current = m - 1  # 콜드부팅 직후 보수적으로 최대 주파수에서 시작 (실제 관행과 유사)
    for t in range(T):
        set_idx[t] = current
        cap = capacity_fraction(freq_table[current], f_min, f_max, rv_min_frac)
        u_ratio = demand[t] / max(cap, 1e-6)
        if u_ratio > up_th:
            current = m - 1
        elif u_ratio < down_th:
            current = max(0, current - 1)
        # else: 유지
    return set_idx


def simulate_neuro_governor(z_true_seq, model, window: int, m: int):
    """Eq.(12) 그대로: 과거 window개의 '실제' 주파수 인덱스로 다음 인덱스를
    예측해 미리 설정한다. 워밍업 구간(첫 window개)은 아직 예측에 쓸 이력이
    없으므로 최대 주파수로 보수적으로 채운다 (콜드부팅과 동일한 관행)."""
    T = len(z_true_seq)
    set_idx = np.zeros(T, dtype=int)
    set_idx[:window] = m - 1
    for t in range(window, T):
        hist = z_true_seq[t - window:t][None, :]
        set_idx[t] = model.predict_index(hist)[0]
    return set_idx


def simulate_oracle(z_true_seq):
    """항상 정확히 필요한 만큼만 설정 — 성능 저하 0, 이론적 전력 하한선."""
    return z_true_seq.copy()


def evaluate(set_idx, demand, freq_table, f_min, f_max, rv_min_frac=0.10,
              power_p_min_frac=0.15, power_alpha=2.5, warmup_len=0):
    """set_idx, demand: (T,). warmup_len 이전 구간은 지표 집계에서 제외."""
    cap = capacity_fraction(freq_table[set_idx], f_min, f_max, rv_min_frac)
    deficit = np.maximum(0.0, demand - cap)          # 성능 저하 크기 (요구>제공)
    excess = np.maximum(0.0, cap - demand)            # 낭비된 여유 용량
    power = power_fraction(freq_table[set_idx], f_min, f_max, power_p_min_frac, power_alpha)

    sl = slice(warmup_len, None)
    degraded = deficit[sl] > 1e-9
    return {
        "degradation_rate": float(degraded.mean()),
        "avg_deficit": float(deficit[sl].mean()),
        "avg_excess_capacity": float(excess[sl].mean()),
        "avg_power_fraction": float(power[sl].mean()),
        "n_events": int(sl.stop - sl.start if sl.stop else len(demand) - warmup_len),
    }


if __name__ == "__main__":
    from workload_generator import generate_workload, WorkloadConfig
    from freq_table import build_frequency_table, demand_to_freq_index

    demand, _ = generate_workload(WorkloadConfig(n_sessions=50, seed=1))
    ft = build_frequency_table()
    f_min, f_max = ft[0], ft[-1]
    z_true = demand_to_freq_index(demand, ft, f_min, f_max)

    ig_idx = simulate_interactive_governor(demand, ft, f_min, f_max)
    oracle_idx = simulate_oracle(z_true)

    for name, idx in [("IG", ig_idx), ("Oracle", oracle_idx)]:
        res = evaluate(idx, demand, ft, f_min, f_max)
        print(f"{name:8s} {res}")
