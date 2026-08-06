"""
run_experiment.py
------------------
전체 파이프라인.

1. 합성 워크로드 생성, train(70%)/eval(30%) 시간순 분할
2. 논문 4.1절과 동일한 10개 (L,N) 아키텍처에 대해 빠른 학습(15 epoch)으로
   validation accuracy를 비교 — 논문 Fig.5(정확도)와 Fig.6(Eq.13 연산량)에
   해당하는 아키텍처 탐색을 재현
3. 가장 좋은 아키텍처를 더 오래(30 epoch) 학습해 최종 예측기로 사용
4. eval 구간에서 Interactive Governor(IG) / Neuro-Governor / Oracle을
   비교. Neuro-Governor는 "안전 마진"(margin, 이 프로젝트의 확장 — 아래
   README 참고) 0~3에 대해 스윕하여, 성능 저하(degradation)와 전력
   절감의 트레이드오프를 확인한다 (논문 Fig.8-11에 해당하는 비교를,
   실기기 대신 근사 전력 모델로 재현)
"""
from __future__ import annotations
import json
import os
import time
import numpy as np
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

from workload_generator import generate_workload, WorkloadConfig
from freq_table import build_frequency_table, demand_to_freq_index
from lstm_numpy import StackedLSTMClassifier
from cost_model import forward_cost, architecture_grid, GOV_MAX_CYCLES_APPROX
from governors import simulate_interactive_governor, simulate_oracle, evaluate
from train_predictor import build_windows, train_val_split, iterate_minibatches, accuracy


M = 12                      # 주파수 테이블 크기
WINDOW = 8
N_SESSIONS = 250
TRAIN_FRAC = 0.7
SEARCH_EPOCHS = 15
FINAL_EPOCHS = 30
LR = 0.02
BATCH_SIZE = 64
MARGINS = [0, 1, 2, 3, 4]
SEED = 0


def train_one(m, n_layers, hidden_dim, Xtr, ytr, Xval, yval, epochs, seed, lr=LR):
    model = StackedLSTMClassifier(m, n_layers=n_layers, hidden_dim=hidden_dim, seed=seed)
    rng = np.random.default_rng(seed)
    best_acc, best_params = -1.0, None
    history = []
    for ep in range(1, epochs + 1):
        losses = []
        for xb, yb in iterate_minibatches(Xtr, ytr, BATCH_SIZE, rng):
            losses.append(model.train_step(xb, yb, lr=lr))
        val_acc = accuracy(model, Xval, yval)
        history.append({"epoch": ep, "train_mse": float(np.mean(losses)), "val_acc": val_acc})
        if val_acc > best_acc:
            best_acc = val_acc
            best_params = {k: v.copy() for k, v in model.params().items()}
    for k, v in best_params.items():
        model.params()[k][...] = v
    return model, best_acc, history


def simulate_neuro_with_margin(z_true_seq, model, window, m, margin):
    T = len(z_true_seq)
    set_idx = np.zeros(T, dtype=int)
    set_idx[:window] = m - 1
    for t in range(window, T):
        hist = z_true_seq[t - window:t][None, :]
        pred = model.predict_index(hist)[0]
        set_idx[t] = min(m - 1, pred + margin)
    return set_idx


def main():
    script_dir = os.path.dirname(os.path.abspath(__file__))
    out_dir = os.path.join(script_dir, "..", "results")
    plot_dir = os.path.join(out_dir, "plots")
    os.makedirs(plot_dir, exist_ok=True)

    print("=" * 60)
    print("1) 합성 워크로드 생성 및 train/eval 분할")
    print("=" * 60)
    demand, types = generate_workload(WorkloadConfig(n_sessions=N_SESSIONS, seed=SEED))
    ft = build_frequency_table(m=M)
    f_min, f_max = ft[0], ft[-1]
    z_seq = demand_to_freq_index(demand, ft, f_min, f_max)
    T = len(z_seq)
    split = int(T * TRAIN_FRAC)
    z_train, z_eval = z_seq[:split], z_seq[split:]
    demand_eval = demand[split:]
    print(f"전체 길이={T}  train={len(z_train)}  eval={len(z_eval)}  m={M}")

    print("\n" + "=" * 60)
    print("2) 아키텍처 탐색 (논문 4.1절과 동일한 10개 L,N 조합)")
    print("=" * 60)
    X, y = build_windows(z_train, WINDOW)
    (Xtr, ytr), (Xval, yval) = train_val_split(X, y, seed=SEED)
    print(f"train={len(Xtr)}  val={len(Xval)}")

    grid_results = []
    t0 = time.time()
    for L, N, cost in architecture_grid(M):
        _, val_acc, _ = train_one(M, L, N, Xtr, ytr, Xval, yval, SEARCH_EPOCHS, SEED)
        grid_results.append({"L": L, "N": N, "cost_ops": cost, "val_acc": val_acc})
        print(f"  L={L} N={N:2d}  cost={cost:6d} ops  val_acc={val_acc:.3f}  "
              f"({'OK' if cost < GOV_MAX_CYCLES_APPROX else '초과'} vs gov-max)")
    print(f"아키텍처 탐색 완료 ({time.time()-t0:.1f}s)")

    grid_df = pd.DataFrame(grid_results)
    grid_df.to_csv(os.path.join(out_dir, "architecture_search.csv"), index=False)

    # 논문은 단순 최고 정확도가 아니라 "정확도 대비 연산량"의 효율적인 지점을
    # 선택했다(L2N10). 이를 재현하기 위해, 최고 정확도의 1%p 이내인 후보들
    # 중 연산량이 가장 적은 것을 선택하는 효율 프런티어 규칙을 사용한다.
    best_acc_overall = grid_df.val_acc.max()
    efficient = grid_df[grid_df.val_acc >= best_acc_overall - 0.01]
    best_row = efficient.loc[efficient.cost_ops.idxmin()]
    best_L, best_N = int(best_row.L), int(best_row.N)
    print(f"-> 선택된 아키텍처: L={best_L}, N={best_N} (val_acc={best_row.val_acc:.3f}, "
          f"cost={int(best_row.cost_ops)} ops; 최고 정확도={best_acc_overall:.3f} 대비 "
          f"1%p 이내에서 가장 저렴한 조합)")

    print("\n" + "=" * 60)
    print(f"3) 선택된 아키텍처(L={best_L}, N={best_N})로 본학습 ({FINAL_EPOCHS} epoch)")
    print("=" * 60)
    model, final_acc, history = train_one(M, best_L, best_N, Xtr, ytr, Xval, yval,
                                             FINAL_EPOCHS, SEED)
    baseline_acc = float((ytr == np.bincount(ytr).argmax()).mean())
    print(f"최종 val_acc={final_acc:.3f} (최빈값 baseline={baseline_acc:.3f})")
    model.save(os.path.join(out_dir, "predictor.npz"))
    pd.DataFrame(history).to_csv(os.path.join(out_dir, "training_history.csv"), index=False)

    print("\n" + "=" * 60)
    print("4) eval 구간에서 IG / Oracle / Neuro-Governor(마진 스윕) 비교")
    print("=" * 60)
    warmup_ctx = z_train[-WINDOW:]
    sim_z = np.concatenate([warmup_ctx, z_eval])
    sim_demand = np.concatenate([np.zeros(WINDOW), demand_eval])  # 워밍업 구간은 집계에서 제외되므로 값 무관
    warmup_len = WINDOW

    ig_idx = simulate_interactive_governor(demand_eval, ft, f_min, f_max)
    ig_idx_full = np.concatenate([np.full(WINDOW, M - 1), ig_idx])
    oracle_idx_full = sim_z.copy()

    rows = []
    ig_res = evaluate(ig_idx_full, sim_demand, ft, f_min, f_max, warmup_len=warmup_len)
    ig_res["policy"] = "IG"; ig_res["margin"] = None
    rows.append(ig_res)
    oracle_res = evaluate(oracle_idx_full, sim_demand, ft, f_min, f_max, warmup_len=warmup_len)
    oracle_res["policy"] = "Oracle"; oracle_res["margin"] = None
    rows.append(oracle_res)

    for margin in MARGINS:
        neuro_idx = simulate_neuro_with_margin(sim_z, model, WINDOW, M, margin)
        res = evaluate(neuro_idx, sim_demand, ft, f_min, f_max, warmup_len=warmup_len)
        res["policy"] = "Neuro"; res["margin"] = margin
        rows.append(res)
        print(f"  Neuro(margin={margin})  degr={res['degradation_rate']*100:5.2f}%  "
              f"power={res['avg_power_fraction']:.3f}")
    print(f"  IG                    degr={ig_res['degradation_rate']*100:5.2f}%  "
          f"power={ig_res['avg_power_fraction']:.3f}")
    print(f"  Oracle                degr={oracle_res['degradation_rate']*100:5.2f}%  "
          f"power={oracle_res['avg_power_fraction']:.3f}")

    df = pd.DataFrame(rows)
    df["power_savings_vs_IG_%"] = (ig_res["avg_power_fraction"] - df["avg_power_fraction"]) / ig_res["avg_power_fraction"] * 100
    df.to_csv(os.path.join(out_dir, "governor_comparison.csv"), index=False)

    print("\n" + "=" * 60)
    print("5) 그래프 저장")
    print("=" * 60)

    # (a) 아키텍처 탐색: val_acc vs 연산량 (Fig.5/6에 해당)
    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    colors = {1: "#4c8bf5", 2: "#34a853", 3: "#ea4335"}
    for L in sorted(grid_df.L.unique()):
        sub = grid_df[grid_df.L == L].sort_values("N")
        ax1.plot(sub.N, sub.val_acc, marker="o", color=colors[L], label=f"{L} layer(s)")
    ax1.set_xlabel("Neurons per layer (N)")
    ax1.set_ylabel("Validation accuracy")
    ax1.set_title("Architecture Search: Accuracy by (L, N)  (cf. Fig. 5)")
    ax1.legend(); ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "architecture_accuracy.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    for L in sorted(grid_df.L.unique()):
        sub = grid_df[grid_df.L == L].sort_values("N")
        ax.plot(sub.N, sub.cost_ops, marker="o", color=colors[L], label=f"{L} layer(s)")
    ax.axhline(GOV_MAX_CYCLES_APPROX, color="gray", linestyle="--", label="gov-max (approx.)")
    ax.set_xlabel("Neurons per layer (N)")
    ax.set_ylabel("Forward-pass operations (Eq. 13)")
    ax.set_title("Computational Cost by (L, N)  (cf. Fig. 6)")
    ax.legend(); ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "architecture_cost.png"), dpi=150)
    plt.close(fig)

    # (b) 학습 곡선
    hist_df = pd.DataFrame(history)
    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    ax.plot(hist_df.epoch, hist_df.train_mse, label="train MSE")
    ax2 = ax.twinx()
    ax2.plot(hist_df.epoch, hist_df.val_acc, color="#ea4335", label="val accuracy")
    ax.set_xlabel("Epoch"); ax.set_ylabel("Train MSE")
    ax2.set_ylabel("Validation accuracy")
    ax.set_title(f"Final Predictor Training Curve (L={best_L}, N={best_N})")
    lines1, labels1 = ax.get_legend_handles_labels()
    lines2, labels2 = ax2.get_legend_handles_labels()
    ax.legend(lines1 + lines2, labels1 + labels2, loc="center right")
    ax.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "training_curve.png"), dpi=150)
    plt.close(fig)

    # (c) 거버너 비교: 마진에 따른 저하율 vs 전력 절감 트레이드오프
    neuro_df = df[df.policy == "Neuro"].sort_values("margin")
    fig, ax1 = plt.subplots(figsize=(7.5, 4.8))
    ax1.plot(neuro_df.margin, neuro_df.degradation_rate * 100, marker="o",
              color="#ea4335", label="Neuro-Governor degradation rate")
    ax1.axhline(ig_res["degradation_rate"] * 100, color="#9aa0a6", linestyle="--",
                 label="IG degradation rate")
    ax1.set_xlabel("Safety margin (frequency steps)")
    ax1.set_ylabel("Degradation rate (%)")
    ax1.set_title("Neuro-Governor: Safety Margin Trade-off (this project's extension)")
    ax1.legend(loc="upper right"); ax1.grid(alpha=0.3)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "margin_degradation_tradeoff.png"), dpi=150)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7.5, 4.8))
    labels_bar = ["IG", "Oracle"] + [f"Neuro\n(margin={m})" for m in MARGINS]
    powers = [ig_res["avg_power_fraction"], oracle_res["avg_power_fraction"]] + \
             [df[(df.policy == "Neuro") & (df.margin == m)]["avg_power_fraction"].iloc[0] for m in MARGINS]
    bar_colors = ["#9aa0a6", "#34a853"] + ["#4c8bf5"] * len(MARGINS)
    ax.bar(labels_bar, powers, color=bar_colors)
    ax.set_ylabel("Average power (fraction of P(f_max))")
    ax.set_title("Power Comparison  (cf. Fig. 8/11 — approximate power model)")
    for i, p in enumerate(powers):
        ax.text(i, p + 0.01, f"{p:.3f}", ha="center", fontsize=8)
    fig.tight_layout()
    fig.savefig(os.path.join(plot_dir, "power_comparison.png"), dpi=150)
    plt.close(fig)

    with open(os.path.join(out_dir, "run_config.json"), "w") as f:
        json.dump({
            "m": M, "window": WINDOW, "n_sessions": N_SESSIONS, "train_frac": TRAIN_FRAC,
            "search_epochs": SEARCH_EPOCHS, "final_epochs": FINAL_EPOCHS, "lr": LR,
            "margins": MARGINS, "seed": SEED, "trace_length": int(T),
            "selected_architecture": {"L": best_L, "N": best_N},
            "final_val_acc": float(final_acc), "baseline_val_acc": float(baseline_acc),
            "ig_degradation_rate": ig_res["degradation_rate"],
            "ig_avg_power_fraction": ig_res["avg_power_fraction"],
            "oracle_avg_power_fraction": oracle_res["avg_power_fraction"],
        }, f, ensure_ascii=False, indent=2)

    print(f"\n완료. {out_dir} 디렉터리에 CSV 및 그래프가 저장되었습니다.")


if __name__ == "__main__":
    main()
