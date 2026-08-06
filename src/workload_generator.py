"""
workload_generator.py
----------------------
Lee, Nam, Park (2019)의 Table 4는 모바일 앱을 프로세서 사용 특성에 따라
세 유형으로 분류한다.

    H/C (High/Continuous) : 평균·최대·최소 사용률이 모두 중간~높음
                              (예: 2160p 비디오 디코딩)
    H/B (High/Burst)      : 평균 사용률은 낮지만 최대 사용률은 중간~높음
                              (예: 웹 브라우징 — 평소엔 유휴, 렌더링 시 순간 폭증)
    L/C (Low/Continuous)  : 평균·최대 사용률 모두 낮음 (예: 음악 재생)

논문은 실제 Android 기기에서 2160p H.264 디코딩(H/C), Vorbis 음악(L/C),
WebView 브라우징(H/B)으로 학습 데이터를 수집했다. 실제 기기 접근이 불가능한
본 재현 프로젝트에서는, 위 세 유형의 정성적 정의(평균/최대/최소 사용률
수준)를 그대로 만족하는 합성 시계열을 생성한다.

생성되는 값은 "요구되는 처리 능력"을 시스템 최대 용량 대비 비율
(0.0~1.0)로 나타낸 demand_t 이며, 이후 freq_table.py의 Eq.(7)-(10)에
따라 실제 필요 주파수 인덱스 z_t로 변환된다.
"""
from __future__ import annotations
import numpy as np
from dataclasses import dataclass


@dataclass
class WorkloadConfig:
    n_sessions: int = 250
    session_len: tuple = (40, 120)     # 세션(앱 실행 구간)당 타임스텝 수
    type_probs: tuple = (0.35, 0.35, 0.30)  # (H/C, H/B, L/C) 세션 비율
    seed: int = 0


def _gen_hc(length, rng):
    """H/C: 평균·최대·최소 모두 중간~높음 — 지속적으로 바쁨."""
    base = rng.uniform(0.55, 0.85)
    demand = base + rng.normal(0, 0.05, length)
    # 완만한 저주파 변동(장면 전환 등) 추가
    drift = 0.08 * np.sin(np.linspace(0, rng.uniform(1, 4) * np.pi, length))
    return demand + drift


def _gen_lc(length, rng):
    """L/C: 평균·최대 모두 낮음 — 대부분 유휴."""
    base = rng.uniform(0.03, 0.15)
    demand = base + rng.normal(0, 0.02, length)
    return demand


def _gen_hb(length, rng):
    """H/B: 평균은 낮지만 순간적으로 중간~높은 버스트 발생."""
    demand = np.full(length, rng.uniform(0.03, 0.10)) + rng.normal(0, 0.01, length)
    n_bursts = max(1, length // rng.integers(15, 30))
    for _ in range(n_bursts):
        start = rng.integers(0, max(1, length - 5))
        burst_len = rng.integers(3, 10)
        end = min(length, start + burst_len)
        peak = rng.uniform(0.55, 0.95)
        # 급상승 후 완만히 감쇠 (렌더링 버스트 이후 유휴로 복귀하는 형태)
        ramp = np.linspace(peak, peak * 0.3, end - start)
        demand[start:end] = np.maximum(demand[start:end], ramp)
    return demand


_GENERATORS = {"H/C": _gen_hc, "H/B": _gen_hb, "L/C": _gen_lc}


def generate_workload(cfg: WorkloadConfig = WorkloadConfig()):
    """
    Returns
    -------
    demand : (T,) float array, 0~1 사이 정규화된 처리 요구량 시계열
    session_types : (T,) 각 시점이 속한 세션 유형 (문자열 배열)
    """
    rng = np.random.default_rng(cfg.seed)
    types = list(_GENERATORS.keys())

    demand_parts = []
    type_parts = []
    for _ in range(cfg.n_sessions):
        t = rng.choice(types, p=cfg.type_probs)
        length = rng.integers(cfg.session_len[0], cfg.session_len[1] + 1)
        d = _GENERATORS[t](length, rng)
        demand_parts.append(np.clip(d, 0.01, 0.99))
        type_parts.append(np.full(length, t))

    demand = np.concatenate(demand_parts)
    session_types = np.concatenate(type_parts)
    return demand, session_types


if __name__ == "__main__":
    demand, types = generate_workload()
    print(f"length={len(demand)}")
    for t in ["H/C", "H/B", "L/C"]:
        mask = types == t
        if mask.sum() > 0:
            print(f"  {t}: n={mask.sum():5d}  mean={demand[mask].mean():.3f}  "
                  f"max={demand[mask].max():.3f}  min={demand[mask].min():.3f}")
