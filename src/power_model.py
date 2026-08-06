"""
power_model.py
---------------
원 논문은 SmartPower2 장비로 실제 전력을 측정했다 (Table 5, Fig.8-11).
실기기가 없는 본 재현 프로젝트에서는, 이를 대체하기 위한 **근사
전력 모델**을 도입한다 — 이는 원 논문에 없는, 이 프로젝트의 확장이다.

CMOS 회로의 동적 전력은 P ∝ f · V² 이고, 동작 전압 V는 일반적으로
주파수에 거의 비례하도록 설계되므로(DVFS), P ∝ f^α (α는 대략 2~3)로
근사하는 것이 일반적인 단순화다. 여기에 주파수와 무관한 누설(static)
전력 성분을 더해, 최저 주파수에서도 0이 되지 않도록 한다.

    P(f) = p_min_frac + (1 - p_min_frac) * f_norm^alpha
    (f_norm = (f - f_min) / (f_max - f_min), P(f_max) = 1.0 로 정규화)
"""
from __future__ import annotations
import numpy as np


def power_fraction(freq_mhz, f_min_mhz, f_max_mhz, p_min_frac: float = 0.15, alpha: float = 2.5):
    f_norm = (np.asarray(freq_mhz) - f_min_mhz) / (f_max_mhz - f_min_mhz)
    f_norm = np.clip(f_norm, 0.0, 1.0)
    return p_min_frac + (1.0 - p_min_frac) * f_norm ** alpha


if __name__ == "__main__":
    from freq_table import build_frequency_table
    ft = build_frequency_table()
    p = power_fraction(ft, ft[0], ft[-1])
    for f, pf in zip(ft, p):
        print(f"{f:7.0f} MHz  ->  power fraction {pf:.3f}")
