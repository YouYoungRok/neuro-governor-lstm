"""
freq_table.py
-------------
논문의 Eq.(7)-(10)을 구현한다.

    r∀       : 시스템이 낼 수 있는 총 처리 능력 (Eq.7, 모든 코어의 rν_max 합)
    erν_l_t  : 코어가 현재 주파수 ν_l_t에서 낼 수 있는 처리 능력
               (Eq.8, 주파수에 선형 비례한다고 가정)
    û_t      : 정규화된 전체 프로세서 사용률 (Eq.9)
    z_t      : û_t × ν_max 에 해당하는, 주파수 테이블에서 가장 가까운
               상위 인덱스 (Eq.10) — 이 값이 LSTM이 예측하는 대상이다.

본 재현에서는 멀티코어를 개별적으로 시뮬레이션하는 대신(Eq.7-9가 결국
스칼라 하나로 합쳐지므로), 이미 정규화된 스칼라 요구량 demand_t
(workload_generator.py 참고)을 직접 다룬다 — 다운스트림 LSTM과 거버너는
원 논문에서도 다중 코어 정보가 아닌 이 스칼라 û_t만을 사용하므로, 최종
의사결정 파이프라인은 동일하다.
"""
from __future__ import annotations
import numpy as np


def build_frequency_table(m: int = 12, f_min_mhz: float = 300, f_max_mhz: float = 2400) -> np.ndarray:
    """실제 모바일 SoC의 DVFS 테이블과 유사하게, 저주파 구간을 촘촘히 배치한
    m단계 주파수 테이블(MHz)을 생성한다."""
    t = np.linspace(0, 1, m) ** 1.3  # 저주파 구간에 더 많은 단계를 배치
    return f_min_mhz + t * (f_max_mhz - f_min_mhz)


def capacity_fraction(freq_mhz: np.ndarray, f_min_mhz: float, f_max_mhz: float,
                        rv_min_frac: float = 0.10) -> np.ndarray:
    """Eq.(8): 주파수에 선형 비례하는 상대 처리 능력 (f_max에서 1.0)."""
    lin = (freq_mhz - f_min_mhz) / (f_max_mhz - f_min_mhz)
    return rv_min_frac + (1.0 - rv_min_frac) * lin


def demand_to_freq_index(demand: np.ndarray, freq_table: np.ndarray,
                            f_min_mhz: float, f_max_mhz: float, rv_min_frac: float = 0.10) -> np.ndarray:
    """Eq.(10): 요구량 demand_t(0~1, 시스템 최대 대비 비율)를 만족시킬 수 있는
    가장 낮은 주파수의 테이블 인덱스 z_t를 반환한다."""
    cap = capacity_fraction(freq_table, f_min_mhz, f_max_mhz, rv_min_frac)  # (m,)
    # demand[:, None] <= cap[None, :] 인 첫 번째(가장 낮은) 인덱스
    ge = demand[:, None] <= cap[None, :]
    idx = np.argmax(ge, axis=1)  # 모두 False면 0 반환되므로 아래에서 보정
    never_satisfied = ~ge.any(axis=1)
    idx[never_satisfied] = len(freq_table) - 1  # demand가 1.0(최대) 근처인 경우 최고 주파수
    return idx


if __name__ == "__main__":
    ft = build_frequency_table()
    print("frequency table (MHz):", np.round(ft).astype(int))
    cap = capacity_fraction(ft, ft[0], ft[-1])
    print("capacity fraction    :", np.round(cap, 3))

    demand = np.array([0.02, 0.15, 0.5, 0.8, 0.99])
    z = demand_to_freq_index(demand, ft, ft[0], ft[-1])
    print("demand -> freq index :", list(zip(demand.tolist(), z.tolist())))
