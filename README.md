# Neuro-Governor 재구현 프로젝트 — LSTM 기반 모바일 프로세서 전력 관리

> **비공식 개인 재구현(reproduction) 프로젝트**입니다. 중앙대학교 대학원
> 지원을 준비하며, 관심 있는 연구실의 논문을 직접 읽고 알고리즘을
> 구현·검증해보기 위해 만들었습니다. 논문 저자/연구실과는 무관한 개인
> 학습용 프로젝트이며, 공식 구현체가 아닙니다. (같은 취지로 만든
> [M2ARP 재구현 프로젝트](https://github.com/YouYoungRok/m2arp-relaunch-distance)의
> 자매 프로젝트입니다.)

원 논문:

> Jaehwan Lee, Sanghyuck Nam, and Sangoh Park, **"Energy-Efficient Control
> of Mobile Processors Based on Long Short-Term Memory,"**
> *IEEE Access*, vol. 7, pp. 80552–80560, 2019.
> DOI: [10.1109/ACCESS.2019.2923334](https://doi.org/10.1109/ACCESS.2019.2923334)
> (IEEE Access, CC BY 4.0)

---

## 1. 이 프로젝트가 하는 일

스마트폰 OS는 배터리를 아끼기 위해 CPU 클럭 속도를 상황에 맞게
낮췄다 높였다 하는데(DVFS), 기존 방식(Android의 interactive/on-demand
거버너)은 **과거에 얼마나 바빴는지**를 보고 반응합니다. 문제는, 갑자기
바빠질 상황을 대비해 항상 여유 있게(often 최대 클럭까지) 자원을 배정해
버려서 전력을 낭비한다는 점입니다.

원 논문은 이 문제를, **"지금 당장 얼마나 필요할지"를 LSTM으로 미리
예측**해서, 딱 필요한 만큼만 클럭을 배정하는 **Neuro-Governor**를
제안합니다. 반응형이 아니라 예측형으로 바꾼 것이 핵심입니다. 실기기
(Google Nexus 6P) 실험에서 성능 저하 없이 전력을 최대 19% 절감했다고
보고합니다.

이 저장소는 이 알고리즘(LSTM 아키텍처 탐색, Eq.13 연산량 분석,
Neuro-Governor 의사결정 로직)을 **NumPy만으로(딥러닝 프레임워크 없이)**
처음부터 구현하고, 합성 워크로드로 논문과 같은 구조의 실험(아키텍처
탐색 → 최적 구조 학습 → 거버너 성능 비교)을 재현한 것입니다.

---

## 2. 원 논문 핵심 개념 요약 (제 이해로 정리)

> 아래 두 그림은 원 논문의 Figure를 그대로 캡처한 것이 아니라, 그 내용을
> 이해한 뒤 이 프로젝트에서 **직접 다시 그린** 것입니다
> (`src/make_paper_figures.py`로 재생성 가능).

- **정규화된 사용률 û_t (Eq. 7-9)**: 코어별 사용률을 현재 주파수 기준
  실제 처리량으로 환산해 전체 시스템 대비 하나의 비율로 합친 값.
- **주파수 인덱스 z_t (Eq. 10)**: û_t를 만족시킬 수 있는 가장 낮은
  주파수 테이블 항목의 인덱스. LSTM이 예측하는 대상이 바로 이 z_t다.

  ![utilization to freq index](docs/figures/utilization_to_freq_index.png)

- **LSTM 네트워크 (Fig. 4, Eq. 1-6, 11-12)**: 과거 z_t 시퀀스를
  원-핫 벡터로 받아, 다음 시점의 z_{t+1}을 **softmax 다중분류**로
  예측한다. (M2ARP처럼 회귀가 아니라 "다음 클래스가 뭘지 맞히는"
  분류 문제로 설계되어 있다는 점이 특징.)
- **MSE 손실**: 분류 문제인데도 cross-entropy가 아니라 **MSE**를
  손실 함수로 명시하고 있다 — 이례적이지만 원문 그대로 재현했다.
- **연산량 분석 (Eq. 13)**: `p = L(4N² + 5Nm + 8N) + 2m`. 층 수 L,
  층당 뉴런 수 N을 늘릴수록 연산량이 어떻게 느는지 수식으로 미리
  계산해, 기존 거버너보다 느려지지 않는 아키텍처만 후보로 남긴다.
- **아키텍처 선택**: 후보 10개(1층×5,10,15,20,25 / 2층×5,10,15 /
  3층×5,10) 중 정확도와 연산량의 트레이드오프가 가장 좋은 지점
  (논문은 L2N10)을 선택.
- **반응형 vs 예측형**: 기존 거버너는 "관측 후 반응"하지만, 제안하는
  Neuro-Governor는 "예측 후 선제 대응"한다. 아래 그림은 이 차이와,
  이 프로젝트가 추가한 안전 마진을 함께 보여준다.

  ![governor decision flow](docs/figures/governor_decision_flow.png)

---

## 3. 이 프로젝트에서 실제로 구현한 것

| 구성 요소 | 파일 | 설명 |
|---|---|---|
| 합성 워크로드 생성기 | `src/workload_generator.py` | 논문 Table 4의 H/C·H/B·L/C 세 유형(연속 고부하/버스트/유휴)을 만족하는 합성 사용률 시계열 생성 |
| 주파수 정규화 | `src/freq_table.py` | Eq.(7)-(10) 그대로 구현 — 주파수 테이블, 용량 환산, 인덱스 양자화 |
| **NumPy 다층 LSTM 분류기** | `src/lstm_numpy.py` | 프레임워크 없이 L층 스택형 LSTM + softmax + **MSE 손실**(논문 설계 그대로)을 직접 구현. 1/2/3층 모두 수치미분 gradient check로 검증 |
| 연산량 분석 | `src/cost_model.py` | Eq.(13) 그대로 구현, 논문과 동일한 10개 아키텍처 비교 |
| **거버너 시뮬레이션 엔진** | `src/governors.py` | Interactive Governor(반응형 baseline) / Neuro-Governor(예측형) / Oracle(이론적 최적) 세 정책을 동일한 시뮬레이터로 평가 |
| 근사 전력 모델 | `src/power_model.py` | 실기기 측정 대신 사용하는 DVFS 전력 근사 모델 (이 프로젝트의 확장) |
| 전체 파이프라인 | `src/run_experiment.py` | 아키텍처 탐색 → 최적 구조 학습 → 거버너 비교(안전 마진 스윕) → 결과 저장 |
| 정확성 검증 테스트 | `tests/test_correctness.py` | (1) 1/2/3층 BPTT gradient check (2) Eq.13 공식 검증 (3) Oracle 무결성(성능 저하 0) (4) 안전 마진 단조성 |

---

## 4. 원 논문과의 차이점 (반드시 밝혀야 할 한계)

원 논문은 Google Nexus 6P 실기기에서, MediaCodec/WebView로 실제 수집한
2160p 비디오 디코딩(H/C)·Vorbis 음악(L/C)·웹 브라우징(H/B) 데이터를
학습에 쓰고, TensorFlow/Keras로 구현한 LSTM을 SmartPower2 전력계로
직접 측정했습니다. 저는 실기기와 해당 데이터셋에 접근할 수 없었고,
개발 환경에 딥러닝 프레임워크를 쓰는 대신 NumPy로 직접 구현하는 쪽을
택했습니다 (M2ARP 프로젝트와 같은 이유 — forward/backward를 직접
구현해보면서 알고리즘 내부를 이해하고 싶었습니다). 그래서 아래와 같이
대체했습니다.

| 항목 | 원 논문 | 이 프로젝트 |
|---|---|---|
| 워크로드 데이터 | 실기기에서 MediaCodec/WebView로 수집 | H/C·H/B·L/C 정성적 정의를 만족하는 합성 시계열 |
| 모델 구현 | TensorFlow/Keras | **NumPy로 직접 구현한 스택형 LSTM** (프레임워크 미사용) |
| 연산량(Eq.13) 비교 대상 | 실기기 PMU 레지스터로 측정한 gov-max/gov-med | 논문 그래프에서 추정한 **근사 상수** (실측 아님, `cost_model.py`에 명시) |
| 전력/에너지 측정 | SmartPower2로 실측 (Table 5) | **근사 DVFS 전력 모델** `P(f) ∝ f^α` (이 프로젝트의 확장) |
| 성능 저하 지표 | PCMark for Android 벤치마크 점수 | 요구량 대비 배정 용량 부족분(`degradation_rate`, `avg_deficit`)으로 근사 |
| 아키텍처 선택 방식 | 정확도-연산량을 정성적으로 판단(L2N10 선택) | "최고 정확도 대비 1%p 이내에서 최소 연산량" 규칙으로 자동 선택 |
| **안전 마진(margin)** | 없음 (논문은 예측값을 그대로 사용) | **이 프로젝트가 추가**: 예측된 주파수 인덱스에 여유분을 더해, 예측 오차로 인한 성능 저하를 낮춘다 (아래 5절 참고) |

**안전 마진을 추가한 이유**: 예측을 오차 없이 그대로 쓰면(margin=0),
제 합성 워크로드에서는 저하율이 19%까지 치솟았습니다 — 논문이 강조하는
"성능 저하 없이 절감"이라는 결과와 맞지 않습니다. 실제로 IG 수준의
저하율(약 1.5%)에 근접하려면 마진이 필요했고, 이는 예측 정확도가
완벽하지 않은 현실적인 시스템에서 합리적인 엔지니어링 선택이라고
판단했습니다. 이 부분은 논문에 없는 제 설계이며, 아래 5절에 마진별
트레이드오프를 투명하게 전부 공개합니다.

---

## 5. 결과

### 5.0 원 논문 결과 vs 이 프로젝트의 재현 결과 (반드시 구분해서 볼 것)

원 논문의 결과는 **전부 Google Nexus 6P 실기기 + 실제 앱(2160p 비디오/
음악/웹 브라우징) + SmartPower2 실측 전력**을 기반으로 합니다. 저는
실기기와 그 워크로드에 접근할 수 없어 합성 워크로드 + 근사 전력
모델로 대체했으므로, **아래 수치들은 절대값으로 직접 비교할 수
없습니다.** 같은 방법론(architecture search, IG 대비 절감률 측정)을
적용했을 때 같은 방향의 결론에 도달하는지만 참고해주세요.

| 항목 | 논문 (실기기 실측, Fig.5-11) | 이 프로젝트 (합성 워크로드 시뮬레이션) |
|---|---|---|
| 선택된 아키텍처 | L2N10 | L1N5 |
| 선택 기준 | 정확도-연산량 트레이드오프 (정성적 판단) | "최고 정확도 대비 1%p 이내 최소 연산량" (자동 규칙) |
| 평균 전력 절감률 (vs IG) | **19.4%** (Fig.8) | **22.9%** (margin=2 기준) |
| 에너지 절감률 (vs IG) | 19.56% (Fig.11) | (전력과 동일 — 실행시간을 고정 dt로 단순화했기 때문) |
| 성능 저하 | PCMark 점수 3% 이내 (거의 없음, Fig.9-10) | 저하율 1.94% (IG의 1.48%와 근접, margin=2 기준) |

두 결과 모두에서 공통적으로 확인되는 것은 다음 두 가지입니다.

1. **"최고 정확도 모델이 아니라, 정확도 대비 연산량이 효율적인
   모델을 선택해야 한다"** — 논문은 L2N10을, 저는 L1N5를 선택했지만
   둘 다 "가장 큰 모델은 아니지만 충분히 정확한 모델"이라는 같은
   결론입니다.
2. **"예측형 거버너는 성능을 거의 희생하지 않고도(IG와 비슷한 수준의
   저하율로) 의미 있는 전력을 절감한다"** — 논문 19.4% vs 제 재현
   22.9%로 절감폭의 절대 숫자는 다르지만, "성능 저하 거의 없이
   20% 내외 절감"이라는 같은 정성적 결론에 도달합니다.

---

### 5.1 아키텍처 탐색 (원 논문 4.1절 / Fig. 5-6 형식)

| L | N | 연산량(Eq.13) | val accuracy |
|---|---|---|---|
| 1 | 5  | 464  | 0.700 |
| 1 | 10 | 1104 | 0.698 |
| 1 | 15 | 1944 | 0.699 |
| 1 | 20 | 2984 | 0.698 |
| 1 | 25 | 4224 | **0.704** (최고 정확도) |
| 2 | 5  | 904  | 0.691 |
| 2 | 10 | 2184 | 0.699 |
| 2 | 15 | 3864 | 0.700 |
| 3 | 5  | 1344 | 0.694 |
| 3 | 10 | 3264 | 0.700 |

![architecture accuracy](results/plots/architecture_accuracy.png)
![architecture cost](results/plots/architecture_cost.png)

최고 정확도(L1N25, 0.704)와 가장 저렴한 조합(L1N5, 0.700)의 차이는
0.004에 불과한데, 연산량은 약 9배 차이입니다. "최고 정확도 대비 1%p
이내에서 최소 연산량" 규칙에 따라 **L1N5**가 선택되었습니다 — 원
논문이 "정확도 향상보다 연산 비용 증가가 더 크면 손해"라며 L2N10을
선택한 논리와 같은 결론(작고 효율적인 모델로 충분하다)에 도달한
것입니다. (논문은 실제로 L2N10을 선택했는데, 제 합성 데이터가 실제
데이터보다 단순해 더 작은 모델로도 충분했을 가능성이 있습니다.)

베이스라인(최빈값 예측기) 정확도 0.441 대비, 선택된 모델은 0.700으로
크게 개선되었습니다.

### 5.2 거버너 비교 — 안전 마진 트레이드오프

eval 구간(합성 워크로드의 마지막 30%, 학습에 쓰이지 않은 구간)에서
측정한 결과입니다.

| 정책 | 성능 저하율 | 평균 전력(P(f_max) 대비) | IG 대비 절감률 |
|---|---|---|---|
| IG (baseline) | 1.48% | 0.499 | - |
| Neuro (margin=0) | 19.17% | 0.280 | 44.0% |
| Neuro (margin=1) | 2.96% | 0.335 | 32.9% |
| **Neuro (margin=2)** | **1.94%** | **0.385** | **22.9%** |
| Neuro (margin=3) | 1.70% | 0.433 | 13.3% |
| Neuro (margin=4) | 1.58% | 0.462 | 7.6% |
| Oracle (이론적 하한) | 0.00% | 0.288 | 42.4% |

![margin tradeoff](results/plots/margin_degradation_tradeoff.png)
![power comparison](results/plots/power_comparison.png)

**margin=2**가 IG(1.48%)와 가장 근접한 저하율(1.94%)을 보이면서
**22.9%의 전력 절감**을 달성해, 원 논문이 보고한 "성능 저하 없이
~19% 절감"과 가장 비슷한 지점입니다. margin=0(순수 예측값 그대로)은
저하율이 급격히 높아지는 반면, margin을 늘릴수록 IG에 가까워지고
절감폭은 줄어드는 명확한 트레이드오프가 관찰됩니다 — 예측이 완벽하지
않은 현실에서 "얼마나 공격적으로 예측을 신뢰할 것인가"의 문제를
잘 보여줍니다.

### 5.3 예측기 학습 곡선

![training curve](results/plots/training_curve.png)

### 5.4 정확성 검증

- `tests/test_correctness.py`의 gradient check: 1/2/3층 스택 모두
  수치미분 대비 최대 상대오차 `1e-6` 이하 — 다층 BPTT + softmax·MSE
  조합의 역전파 구현이 정확함을 확인.
- Eq.(13) 연산량 공식이 손으로 계산한 값과 정확히 일치함을 확인.
- Oracle 정책은 어떤 워크로드에서도 성능 저하율이 정확히 0임을 확인
  (정의상 당연하지만, 시뮬레이터 구현 자체의 정합성 검증).
- 안전 마진을 늘릴수록 저하율이 단조적으로 감소함을 확인 (마진
  메커니즘이 의도대로 동작).

---

## 6. 저장소 구조

```
.
├── README.md
├── LICENSE
├── requirements.txt
├── docs/
│   └── figures/                # README에 쓰인 개념도 (직접 그린 것, 캡처 아님)
│       ├── utilization_to_freq_index.png
│       └── governor_decision_flow.png
├── src/
│   ├── workload_generator.py   # H/C, H/B, L/C 합성 워크로드
│   ├── freq_table.py           # 주파수 테이블 및 정규화 (Eq.7-10)
│   ├── lstm_numpy.py           # NumPy 다층 LSTM 분류기 + MSE (Eq.1-6,11-13)
│   ├── cost_model.py           # 연산량 분석 (Eq.13)
│   ├── governors.py            # IG / Neuro-Governor / Oracle 시뮬레이터
│   ├── power_model.py          # 근사 DVFS 전력 모델
│   ├── train_predictor.py      # 예측기 단독 학습 스크립트
│   ├── run_experiment.py       # 전체 파이프라인 실행
│   └── make_paper_figures.py   # docs/figures/의 두 개념도를 생성하는 스크립트
├── tests/
│   └── test_correctness.py     # gradient check + 정합성 테스트
└── results/
    ├── architecture_search.csv
    ├── governor_comparison.csv
    ├── training_history.csv
    ├── run_config.json
    ├── predictor.npz
    └── plots/
        ├── architecture_accuracy.png
        ├── architecture_cost.png
        ├── training_curve.png
        ├── margin_degradation_tradeoff.png
        └── power_comparison.png
```

## 7. 실행 방법

```bash
pip install -r requirements.txt

# 정확성 테스트
python3 -m pytest tests -q
# (pytest 없이) python3 tests/test_correctness.py

# 전체 실험 재현 (아키텍처 탐색 → 학습 → 거버너 비교, 약 1~2분 소요)
cd src
python3 run_experiment.py
```

`src/run_experiment.py` 상단의 상수(`N_SESSIONS`, `MARGINS`,
`SEARCH_EPOCHS` 등)를 바꿔 워크로드 길이나 마진 범위를 조정할 수
있습니다.

---

## 8. 한계 및 향후 과제

- **실제 데이터·실기기 부재**: 합성 워크로드와 근사 전력 모델을
  사용했습니다. 실제 CPU 사용 패턴은 이 프로젝트의 생성기가 포착하지
  못하는 복잡성을 가질 것입니다.
- **안전 마진은 이 프로젝트의 추가 설계**입니다. 원 논문의 실제
  시스템이 왜 마진 없이도 낮은 저하율을 달성했는지(더 정확한 예측,
  더 정교한 아키텍처, 또는 실제 워크로드가 더 예측하기 쉬웠을 가능성
  등)는 알 수 없습니다.
- **연산량 비교 기준(gov-max/gov-med)이 근사치**입니다. 실기기 PMU
  측정이 아니므로, "제안 방식이 기존 거버너보다 가볍다"는 결론의
  정량적 여유폭은 참고용으로만 봐야 합니다.
- **향후 과제** (원 논문 5장의 방향과 동일): 프로세서 사용률만이
  아니라 앱별 특성이나 사용자 전반적 상황 정보까지 반영하는 예측
  모델로 확장.

---

## 9. 인용 (Citation)

```
@article{lee2019energy,
  title   = {Energy-Efficient Control of Mobile Processors Based on
             Long Short-Term Memory},
  author  = {Lee, Jaehwan and Nam, Sanghyuck and Park, Sangoh},
  journal = {IEEE Access},
  volume  = {7},
  pages   = {80552--80560},
  year    = {2019},
  doi     = {10.1109/ACCESS.2019.2923334}
}
```

원 논문은 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)
라이선스로 공개되어 있습니다. 이 저장소의 코드는 MIT 라이선스입니다
(`LICENSE` 참고).
