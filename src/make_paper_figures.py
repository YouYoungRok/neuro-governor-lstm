"""
make_paper_figures.py
----------------------
README에 넣을 두 개의 개념도를 직접 그린다 (논문 원본 이미지를 캡처한 것이
아니라, 논문 Eq.(7)-(10) / 거버너 설계 내용을 이해한 뒤 이 프로젝트에서
새로 그린 것). 재현 가능성을 위해 스크립트로 남겨둔다.

  1. utilization_to_freq_index.png : 정규화된 사용률 -> 주파수 인덱스 z_t (Eq.7-10) 개념도
  2. governor_decision_flow.png    : Interactive Governor(반응형) vs Neuro-Governor(예측형) 의사결정 흐름 비교
"""
import os
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import matplotlib.font_manager as fm
from matplotlib.patches import FancyBboxPatch, FancyArrowPatch, Polygon

# 한글 글리프 지원을 위해 시스템에 설치된 Noto Sans CJK KR을 명시적으로 사용
for _candidate in ["Noto Sans CJK KR", "Noto Sans KR", "NanumGothic"]:
    if any(_candidate.lower() in f.name.lower() for f in fm.fontManager.ttflist):
        plt.rcParams["font.family"] = _candidate
        break
else:
    _noto_path = "/usr/share/fonts/opentype/noto/NotoSansCJK-Regular.ttc"
    if os.path.exists(_noto_path):
        fm.fontManager.addfont(_noto_path)
        plt.rcParams["font.family"] = fm.FontProperties(fname=_noto_path).get_name()
plt.rcParams["axes.unicode_minus"] = False

OUT_DIR = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "docs", "figures")
os.makedirs(OUT_DIR, exist_ok=True)


def _box(ax, xy, w, h, text, fc="#eaf1fb", ec="#1a4d8f", fs=9.3):
    x, y = xy
    box = FancyBboxPatch((x - w / 2, y - h / 2), w, h,
                           boxstyle="round,pad=0.06,rounding_size=0.1",
                           linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(box)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#222",
             zorder=3, linespacing=1.4)


def _diamond(ax, xy, w, h, text, fc="#fff6e0", ec="#c98a1b", fs=9.0):
    x, y = xy
    pts = [(x, y + h / 2), (x + w / 2, y), (x, y - h / 2), (x - w / 2, y)]
    poly = Polygon(pts, closed=True, linewidth=1.4, edgecolor=ec, facecolor=fc, zorder=2)
    ax.add_patch(poly)
    ax.text(x, y, text, ha="center", va="center", fontsize=fs, color="#222",
             zorder=3, linespacing=1.3)


def _arrow(ax, p1, p2, color="#555", rad=0.0):
    arrow = FancyArrowPatch(p1, p2, arrowstyle="-|>", mutation_scale=13,
                              lw=1.4, color=color, zorder=1,
                              connectionstyle=f"arc3,rad={rad}")
    ax.add_patch(arrow)


def draw_utilization_to_freq_index():
    fig, ax = plt.subplots(figsize=(9.5, 5.2))
    ax.set_xlim(0, 11)
    ax.set_ylim(0, 7)
    ax.axis("off")
    ax.text(5.5, 6.6, "정규화된 사용률 -> 주파수 인덱스 z_t  (Eq. 7-10)",
             ha="center", fontsize=13, weight="bold")

    # 코어별 사용률 (예시 2개 코어)
    _box(ax, (1.6, 5.3), 2.6, 1.0, "core 0\nu=0.62, freq=1.2GHz", fc="#eef2f7", ec="#444")
    _box(ax, (1.6, 3.9), 2.6, 1.0, "core 1\nu=0.40, freq=1.2GHz", fc="#eef2f7", ec="#444")

    _arrow(ax, (2.9, 5.3), (4.2, 4.9), rad=-0.15)
    _arrow(ax, (2.9, 3.9), (4.2, 4.3), rad=0.15)

    _box(ax, (5.6, 4.6), 3.0, 1.5,
          "정규화 (Eq.7-9)\n코어별 현재 주파수 기준\n실제 처리량으로 환산 후 합산",
          fc="#eaf1fb", ec="#1a4d8f")

    _arrow(ax, (7.1, 4.6), (8.3, 4.6))
    _box(ax, (9.1, 4.6), 1.9, 1.1, "û_t\n= 0.50", fc="#fdecea", ec="#c0392b", fs=10.5)

    _arrow(ax, (9.1, 4.0), (9.1, 2.9))
    _box(ax, (9.1, 2.2), 3.4, 1.3,
          "주파수 테이블에서\n가장 낮은 만족 인덱스 탐색 (Eq.10)",
          fc="#eaf1fb", ec="#1a4d8f", fs=8.8)

    # 주파수 테이블 (작은 예시)
    table_x0 = 0.8
    table_y = 1.6
    ax.text(table_x0, table_y + 0.55, "주파수 테이블 (예시, capacity fraction)",
             fontsize=9, weight="bold")
    freqs = ["300MHz\n0.10", "688MHz\n0.27", "1053MHz\n0.42", "1467MHz\n0.60", "2400MHz\n1.00"]
    for i, f in enumerate(freqs):
        fx = table_x0 + i * 1.15
        highlight = (i == 3)  # capacity 0.60 >= demand 0.50 을 만족하는 첫 인덱스
        fc = "#ffe9e6" if highlight else "#f5f5f5"
        ec = "#c0392b" if highlight else "#aaa"
        _box(ax, (fx, table_y), 1.05, 0.85, f, fc=fc, ec=ec, fs=7.6)
    ax.annotate("z_t = 3\n(0.50을 만족하는\n가장 낮은 주파수)",
                 xy=(table_x0 + 3 * 1.15, table_y - 0.5), xytext=(table_x0 + 3 * 1.15, -0.35),
                 ha="center", fontsize=8.3, color="#c0392b",
                 arrowprops=dict(arrowstyle="-|>", color="#c0392b", lw=1.2))

    _arrow(ax, (9.1, 1.55), (9.1, 0.55), rad=0.0)
    ax.plot([9.1, table_x0 + 3 * 1.15], [0.55, -0.55], color="none")  # spacer

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "utilization_to_freq_index.png"), dpi=160)
    plt.close(fig)


def draw_governor_decision_flow():
    fig, ax = plt.subplots(figsize=(10.5, 7.8))
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 11)
    ax.axis("off")
    ax.text(6, 10.6, "Interactive Governor(반응형) vs Neuro-Governor(예측형)",
             ha="center", fontsize=13, weight="bold")

    # ---- 왼쪽: Interactive Governor ----
    lx = 3.0
    ax.text(lx, 9.7, "Interactive Governor (기존, 반응형)", ha="center",
             fontsize=10.5, weight="bold", color="#8a4b00")
    _box(ax, (lx, 8.7), 4.6, 0.9, "직전 시점 사용률 관측", fc="#fff6e0", ec="#c98a1b")
    _arrow(ax, (lx, 8.25), (lx, 7.5))
    _diamond(ax, (lx, 6.5), 4.4, 1.6, "관측 사용률이\n임계치를 넘는가?")
    _arrow(ax, (lx - 1.9, 6.1), (1.2, 5.35), rad=-0.2)
    ax.text(1.0, 5.85, "Yes", fontsize=8.5, color="#c0392b")
    _arrow(ax, (lx + 1.9, 6.1), (4.4, 5.35), rad=0.2)
    ax.text(4.6, 5.85, "No", fontsize=8.5, color="#2e7d32")

    _box(ax, (1.2, 4.75), 2.2, 1.0, "최대 주파수로\n즉시 점프", fc="#fdecea", ec="#c0392b", fs=8.6)
    _box(ax, (4.4, 4.75), 2.4, 1.0, "한 단계 감소\n(또는 유지)", fc="#e8f5e9", ec="#2e7d32", fs=8.6)

    ax.text(lx, 3.0, "-> \"이미 바빠진 뒤\"에만 반응\n-> 여유 있게 과다 배정하기 쉬움",
             ha="center", fontsize=8.8, color="#8a4b00", linespacing=1.6)

    # ---- 오른쪽: Neuro-Governor ----
    rx = 9.0
    ax.text(rx, 9.7, "Neuro-Governor (제안, 예측형)", ha="center",
             fontsize=10.5, weight="bold", color="#1a4d8f")
    _box(ax, (rx, 8.7), 4.8, 1.0, "과거 window개의\n실제 주파수 인덱스 이력", fc="#eaf1fb", ec="#1a4d8f")
    _arrow(ax, (rx, 8.2), (rx, 7.5))
    _box(ax, (rx, 6.6), 4.2, 1.0, "LSTM 예측\nz_{t+1} = argmax softmax(...)", fc="#eaf1fb", ec="#1a4d8f")
    _arrow(ax, (rx, 6.1), (rx, 5.4))
    _box(ax, (rx, 4.6), 4.6, 1.1, "+ 안전 마진(margin)\n(이 프로젝트가 추가한 설계)",
          fc="#fff3b0", ec="#c98a1b")
    _arrow(ax, (rx, 4.05), (rx, 3.3))
    _box(ax, (rx, 2.5), 4.2, 1.0, "다음 시점 주파수를\n미리(proactively) 설정", fc="#e8f5e9", ec="#2e7d32")

    ax.text(rx, 1.0, "-> \"필요해지기 전\"에 미리 대비\n-> 정확할수록 낭비 없이 절감",
             ha="center", fontsize=8.8, color="#1a4d8f", linespacing=1.6)

    # 중앙 구분선
    ax.plot([6, 6], [0.5, 10.2], color="#ccc", lw=1, linestyle="--")

    fig.tight_layout()
    fig.savefig(os.path.join(OUT_DIR, "governor_decision_flow.png"), dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    draw_utilization_to_freq_index()
    draw_governor_decision_flow()
    print(f"저장 완료 -> {OUT_DIR}")
