"""
cost_model.py
-------------
논문 Eq.(13)을 그대로 구현한다 — LSTM 순전파(forward propagation)에
필요한 연산 횟수를, 층 수 L, 층당 뉴런 수 N, 입력 차원 m(주파수 테이블
크기)의 함수로 나타낸 것이다.

    p = L(4N² + 5Nm + 8N) + 2m

논문은 이 수식으로 얻은 연산량을, 기존 interactive governor가 필요로
하는 연산량(gov-max/gov-med, 실기기 PMU로 측정)과 비교해 "성능상
손해가 안 되는" LSTM 아키텍처만 후보로 남긴 뒤, 그 안에서 예측
정확도가 가장 좋은 조합(L2N10)을 선택했다.

실기기 PMU 측정치는 재현할 수 없으므로, 본 프로젝트에서는 논문 Fig.6의
설명(브랜치 유무에 따라 gov-max/gov-med 두 값 존재)을 참고해 임의의
대표값을 지정하고, 이를 명시적으로 "재현 불가능한 값 — 근사치"로
표기한다.
"""
from __future__ import annotations
import numpy as np

# 논문은 실기기 PMU 레지스터로 gov-max/gov-med를 측정했다(Fig.6).
# 본 프로젝트는 실기기가 없으므로 논문 Fig.6 그래프상에서 대략적으로
# 읽을 수 있는 자릿수 규모(수만 사이클)를 참고한 "근사 상수"를 사용한다.
# 실제 기기에서 값이 다를 수 있음을 README에 명시한다.
GOV_MAX_CYCLES_APPROX = 30_000
GOV_MED_CYCLES_APPROX = 20_000


def forward_cost(L: int, N: int, m: int) -> int:
    """Eq.(13): p = L(4N^2 + 5Nm + 8N) + 2m"""
    return L * (4 * N ** 2 + 5 * N * m + 8 * N) + 2 * m


def architecture_grid(m: int):
    """논문 4.1절이 실제로 탐색한 10개 아키텍처: 1층 x {5,10,15,20,25},
    2층 x {5,10,15}, 3층 x {5,10}."""
    grid = []
    for n in [5, 10, 15, 20, 25]:
        grid.append((1, n))
    for n in [5, 10, 15]:
        grid.append((2, n))
    for n in [5, 10]:
        grid.append((3, n))
    return [(L, N, forward_cost(L, N, m)) for L, N in grid]


if __name__ == "__main__":
    m = 12
    print(f"m(frequency table size) = {m}")
    print(f"{'L':>2} {'N':>3} {'cost(ops)':>10}   vs gov-max({GOV_MAX_CYCLES_APPROX})")
    for L, N, cost in architecture_grid(m):
        flag = "OK (< gov-max)" if cost < GOV_MAX_CYCLES_APPROX else "초과"
        print(f"{L:>2} {N:>3} {cost:>10}   {flag}")
