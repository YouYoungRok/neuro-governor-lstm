"""
lstm_numpy.py
-------------
Lee, Nam, Park (2019), "Energy-Efficient Control of Mobile Processors
Based on Long Short-Term Memory," IEEE Access, vol. 7, pp. 80552-80560.
DOI: 10.1109/ACCESS.2019.2923334 (CC BY 4.0)

논문 Fig.4의 LSTM 네트워크를 NumPy만으로 (딥러닝 프레임워크 없이) 직접
구현한다. M2ARP 프로젝트와 달리 이 논문은:

  - 입력이 임베딩이 아니라 **원-핫 벡터**다 (Eq. 11).
  - **다층(L layers) 구조**를 실제로 하이퍼파라미터 탐색 대상으로 삼는다
    (1~3층, 층당 5~25 뉴런) — 그래서 이 파일은 임의 층 수를 지원하는
    스택형(stacked) LSTM으로 구현했다.
  - 출력이 회귀가 아니라 **softmax 다중분류**다 (다음 주파수 인덱스,
    Eq. 12) — 그런데 논문은 이 분류 문제에 cross-entropy가 아니라
    **MSE**를 손실 함수로 명시한다 ("using the mean squared error (MSE)
    as the backpropagation loss function"). 다소 이례적인 설계지만,
    원문 그대로 재현하기 위해 MSE를 사용했다.

각 LSTM 게이트 수식은 논문 Eq.(1)-(6)과 동일하다.
    f_t = σ(x_t w_xf + h_{t-1} w_hf + b_f)                    (1)
    g_t = tanh(x_t w_xg + h_{t-1} w_hg + b_g)                 (2)
    i_t = σ(x_t w_xi + h_{t-1} w_hi + b_i)                    (3)
    c_t = f_t ∘ c_{t-1} + i_t ∘ g_t                            (4)
    o_t = σ(x_t w_xo + h_{t-1} w_ho + b_o)                    (5)
    h_t = o_t ∘ tanh(c_t)                                      (6)

계산량은 Eq.(13): p = L(4N² + 5Nm + 8N) + 2m 로 별도 cost_model.py에서
분석한다.
"""
from __future__ import annotations
import numpy as np


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


class LSTMLayer:
    """스택의 한 층. 시퀀스 전체를 받아 시퀀스 전체를 출력하는 표준 LSTM.
    dH_ext(각 시점마다 외부에서 주입되는 그래디언트, shape (B,T,H))를
    받아들여, 다음 층(또는 손실)이 "이 층의 매 시점 출력을 어떻게
    사용했는지"에 따른 역전파를 지원한다 — 스택형 구조의 핵심."""

    def __init__(self, input_dim: int, hidden_dim: int, rng: np.random.Generator):
        self.in_dim = input_dim
        self.hd = hidden_dim
        z_dim = input_dim + hidden_dim

        def glorot(shape):
            limit = np.sqrt(6.0 / (shape[0] + shape[1]))
            return rng.uniform(-limit, limit, size=shape)

        self.Wz = glorot((4 * hidden_dim, z_dim))
        self.bz = np.zeros(4 * hidden_dim)
        self.bz[hidden_dim:2 * hidden_dim] = 1.0  # forget gate bias 초기화(학습 안정화 관행)

    def params(self):
        return {"Wz": self.Wz, "bz": self.bz}

    def forward(self, X):
        """X: (B, T, in_dim) -> H: (B, T, hd), cache"""
        B, T, _ = X.shape
        hd = self.hd
        h = np.zeros((B, hd)); c = np.zeros((B, hd))
        cache = {"X": X, "h_list": [h], "c_list": [c],
                  "i_list": [], "f_list": [], "o_list": [], "g_list": [], "z_list": []}
        H = np.zeros((B, T, hd))
        for t in range(T):
            z = np.concatenate([X[:, t, :], h], axis=1)
            a = z @ self.Wz.T + self.bz
            ai, af, ao, ag = np.split(a, 4, axis=1)
            i = sigmoid(ai); f = sigmoid(af); o = sigmoid(ao); g = np.tanh(ag)
            c = f * c + i * g
            h = o * np.tanh(c)
            cache["z_list"].append(z)
            cache["i_list"].append(i); cache["f_list"].append(f)
            cache["o_list"].append(o); cache["g_list"].append(g)
            cache["h_list"].append(h); cache["c_list"].append(c)
            H[:, t, :] = h
        cache["T"] = T; cache["B"] = B
        return H, cache

    def backward(self, dH_ext, cache):
        """dH_ext: (B,T,hd) 이 층의 각 시점 출력에 대한 외부 그래디언트.
        반환: dX (B,T,in_dim) — 이전 층으로 전달할 그래디언트, grads dict."""
        B, T, hd = cache["B"], cache["T"], self.hd
        grads = {k: np.zeros_like(v) for k, v in self.params().items()}
        dX = np.zeros((B, T, self.in_dim))

        dh_next = np.zeros((B, hd))
        dc_next = np.zeros((B, hd))

        for t in reversed(range(T)):
            h_prev = cache["h_list"][t]
            c_prev = cache["c_list"][t]
            c_t = cache["c_list"][t + 1]
            i_t, f_t, o_t, g_t = (cache["i_list"][t], cache["f_list"][t],
                                    cache["o_list"][t], cache["g_list"][t])
            z_t = cache["z_list"][t]

            dh = dH_ext[:, t, :] + dh_next
            tanh_c = np.tanh(c_t)
            do = dh * tanh_c
            dc = dc_next + dh * o_t * (1 - tanh_c ** 2)

            di = dc * g_t
            dg = dc * i_t
            df = dc * c_prev

            do_pre = do * o_t * (1 - o_t)
            di_pre = di * i_t * (1 - i_t)
            df_pre = df * f_t * (1 - f_t)
            dg_pre = dg * (1 - g_t ** 2)

            da = np.concatenate([di_pre, df_pre, do_pre, dg_pre], axis=1)
            grads["Wz"] += da.T @ z_t
            grads["bz"] += da.sum(axis=0)

            dz = da @ self.Wz
            dX[:, t, :] = dz[:, :self.in_dim]
            dh_next = dz[:, self.in_dim:]
            dc_next = dc * f_t

        return dX, grads


class StackedLSTMClassifier:
    """L개의 LSTMLayer를 쌓고, 마지막 층의 마지막 시점 hidden state를
    Dense + Softmax에 통과시켜 다음 주파수 인덱스의 확률분포를 출력한다.
    손실은 논문 설계대로 (cross-entropy가 아닌) MSE를 사용한다."""

    def __init__(self, m_classes: int, n_layers: int = 1, hidden_dim: int = 10, seed: int = 0):
        rng = np.random.default_rng(seed)
        self.m = m_classes
        self.L = n_layers
        self.hd = hidden_dim

        self.layers = []
        in_dim = m_classes
        for _ in range(n_layers):
            self.layers.append(LSTMLayer(in_dim, hidden_dim, rng))
            in_dim = hidden_dim

        limit = np.sqrt(6.0 / (hidden_dim + m_classes))
        self.Wd = rng.uniform(-limit, limit, size=(m_classes, hidden_dim))
        self.bd = np.zeros(m_classes)

        self._init_adam()

    def params(self):
        p = {"Wd": self.Wd, "bd": self.bd}
        for li, layer in enumerate(self.layers):
            for k, v in layer.params().items():
                p[f"L{li}_{k}"] = v
        return p

    def _init_adam(self):
        self.m_ = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.v_ = {k: np.zeros_like(v) for k, v in self.params().items()}
        self.t = 0

    def save(self, path):
        arrays = {k: v for k, v in self.params().items()}
        np.savez(path, m=self.m, L=self.L, hd=self.hd, **arrays)

    @classmethod
    def load(cls, path):
        d = np.load(path)
        model = cls(int(d["m"]), int(d["L"]), int(d["hd"]))
        model.Wd = d["Wd"]; model.bd = d["bd"]
        for li, layer in enumerate(model.layers):
            layer.Wz = d[f"L{li}_Wz"]; layer.bz = d[f"L{li}_bz"]
        return model

    @staticmethod
    def _one_hot(z_idx, m):
        B = len(z_idx)
        oh = np.zeros((B, m))
        oh[np.arange(B), z_idx] = 1.0
        return oh

    def _one_hot_seq(self, Z):
        """Z: (B,T) int class indices -> (B,T,m) one-hot (Eq.11)"""
        B, T = Z.shape
        X = np.zeros((B, T, self.m))
        for t in range(T):
            X[:, t, :] = self._one_hot(Z[:, t], self.m)
        return X

    def forward(self, Z):
        """Z: (B,T) int class-index sequence (원-핫 인코딩 전).
        returns p_hat (B,m) softmax 확률, cache"""
        X = self._one_hot_seq(Z)
        layer_caches = []
        H = X
        for layer in self.layers:
            H, cache = layer.forward(H)
            layer_caches.append(cache)
        h_last = H[:, -1, :]                      # (B, hd)
        logits = h_last @ self.Wd.T + self.bd     # (B, m)
        logits = logits - logits.max(axis=1, keepdims=True)  # 수치 안정화
        exp = np.exp(logits)
        p_hat = exp / exp.sum(axis=1, keepdims=True)
        cache = {"layer_caches": layer_caches, "h_last": h_last, "p_hat": p_hat,
                  "T": Z.shape[1]}
        return p_hat, cache

    @staticmethod
    def mse_loss(p_hat, target_idx, m):
        """target_idx: (B,) int. MSE(softmax 출력, 원-핫 타겟) — 논문 설계 그대로."""
        y = StackedLSTMClassifier._one_hot(target_idx, m)
        B = p_hat.shape[0]
        diff = p_hat - y
        loss = np.sum(diff ** 2) / (B * m)
        dp_hat = (2.0 / (B * m)) * diff
        return loss, dp_hat

    def backward(self, cache, dp_hat):
        p_hat = cache["p_hat"]
        # softmax 역전파 (MSE 손실이므로 cross-entropy처럼 dlogits = p - y 로 단순화되지 않음;
        # 야코비안을 직접 사용: dL/da_j = p_j * (dp_hat_j - sum_k dp_hat_k * p_k))
        s = np.sum(dp_hat * p_hat, axis=1, keepdims=True)
        dlogits = p_hat * (dp_hat - s)            # (B, m)

        grads = {}
        h_last = cache["h_last"]
        grads["Wd"] = dlogits.T @ h_last
        grads["bd"] = dlogits.sum(axis=0)
        dh_last = dlogits @ self.Wd               # (B, hd)

        T = cache["T"]
        B = h_last.shape[0]
        # 최상위 층으로 흘려보낼 dH_ext: 마지막 시점에만 dh_last, 나머지는 0
        dH_ext = np.zeros((B, T, self.hd))
        dH_ext[:, -1, :] = dh_last

        for li in reversed(range(self.L)):
            dX, layer_grads = self.layers[li].backward(dH_ext, cache["layer_caches"][li])
            for k, v in layer_grads.items():
                grads[f"L{li}_{k}"] = v
            dH_ext = dX  # 하위 층 입장에서는 자신의 매 시점 출력 전체가 상위 층 입력으로 쓰였다

        return grads

    def adam_step(self, grads, lr=0.01, beta1=0.9, beta2=0.999, eps=1e-8, clip=5.0):
        self.t += 1
        for k, p in self.params().items():
            g = grads[k]
            norm = np.linalg.norm(g)
            if norm > clip:
                g = g * (clip / (norm + 1e-12))
            self.m_[k] = beta1 * self.m_[k] + (1 - beta1) * g
            self.v_[k] = beta2 * self.v_[k] + (1 - beta2) * (g ** 2)
            m_hat = self.m_[k] / (1 - beta1 ** self.t)
            v_hat = self.v_[k] / (1 - beta2 ** self.t)
            p -= lr * m_hat / (np.sqrt(v_hat) + eps)

    def train_step(self, Z, target_idx, lr=0.01):
        p_hat, cache = self.forward(Z)
        loss, dp_hat = self.mse_loss(p_hat, target_idx, self.m)
        grads = self.backward(cache, dp_hat)
        self.adam_step(grads, lr=lr)
        return loss

    def predict_index(self, Z):
        """Eq.(12): z_{t+1} = argmax_k p(x_{t+1_k})"""
        p_hat, _ = self.forward(Z)
        return np.argmax(p_hat, axis=1)


# ------------------------------------------------------------------
# Gradient check (다층 + softmax-MSE 조합의 정확성 검증)
# ------------------------------------------------------------------
def _gradient_check(n_layers=2):
    rng = np.random.default_rng(0)
    m, hd, T, B = 6, 5, 4, 3
    model = StackedLSTMClassifier(m, n_layers=n_layers, hidden_dim=hd, seed=1)
    Z = rng.integers(0, m, size=(B, T))
    target = rng.integers(0, m, size=B)

    p_hat, cache = model.forward(Z)
    loss, dp_hat = model.mse_loss(p_hat, target, m)
    grads = model.backward(cache, dp_hat)

    eps = 1e-5
    max_rel_err = 0.0
    for name in ["Wd", "L0_Wz"] + ([f"L{n_layers-1}_Wz"] if n_layers > 1 else []):
        p = model.params()[name]
        flat = p.reshape(-1)
        g_flat = grads[name].reshape(-1)
        idxs = rng.choice(len(flat), size=min(8, len(flat)), replace=False)
        for idx in idxs:
            orig = flat[idx]
            flat[idx] = orig + eps
            y1, _ = model.forward(Z); l1, _ = model.mse_loss(y1, target, m)
            flat[idx] = orig - eps
            y2, _ = model.forward(Z); l2, _ = model.mse_loss(y2, target, m)
            flat[idx] = orig
            num_grad = (l1 - l2) / (2 * eps)
            ana_grad = g_flat[idx]
            rel_err = abs(num_grad - ana_grad) / max(1e-6, abs(num_grad) + abs(ana_grad))
            max_rel_err = max(max_rel_err, rel_err)
    print(f"[gradient check, L={n_layers}] max relative error: {max_rel_err:.2e}")
    assert max_rel_err < 1e-3, "gradient check failed!"


if __name__ == "__main__":
    _gradient_check(n_layers=1)
    _gradient_check(n_layers=2)
    _gradient_check(n_layers=3)
    print("[gradient check] PASSED for L=1,2,3")
