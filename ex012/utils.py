"""ex012: CIFAR-10 × GPU VRAM 限界規模 LimitResNetGN (d = 56,538) 11手法×10シード実験ユーティリティ。"""

import gc
import glob
import math
import os
import tempfile
import time
from collections import deque
from typing import Any, Deque, Dict, List, Optional, Tuple, Union

if "MPLCONFIGDIR" not in os.environ:
    _mpl_dir = os.path.join(tempfile.gettempdir(), "fedsso_moq_mplconfig")
    os.makedirs(_mpl_dir, exist_ok=True)
    os.environ["MPLCONFIGDIR"] = _mpl_dir

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
import torchvision
from tqdm import tqdm

from model import LimitResNetGN, get_flat_params, set_flat_params

ALGO_ORDER: List[str] = [
    "FedAvg",
    "FedSSO",
    "FedSSO-NAQ",
    "FedSSO-MoQ",
    "FedSSO-AdaNAQ",
    "FedSSO-AdaMoQ",
    "FedSSO-LBFGS",
    "FedSSO-LNAQ",
    "FedSSO-LMoQ",
    "FedSSO-MLNAQ",
    "FedSSO-MLMoQ",
]

DEFAULT_SEEDS: List[int] = [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]

DEFAULT_COLOR_MAP: Dict[str, str] = {
    "FedAvg": "#7f7f7f",
    "FedSSO": "#000000",
    "FedSSO-NAQ": "#1f77b4",
    "FedSSO-MoQ": "#d62728",
    "FedSSO-AdaNAQ": "#17becf",
    "FedSSO-AdaMoQ": "#ff7f0e",
    "FedSSO-LBFGS": "#8c564b",
    "FedSSO-LNAQ": "#9467bd",
    "FedSSO-LMoQ": "#2ca02c",
    "FedSSO-MLNAQ": "#bcbd22",
    "FedSSO-MLMoQ": "#e377c2",
}


def setup_japanese_matplotlib() -> None:
    plt.rcParams["font.family"] = ["Meiryo", "Yu Gothic", "MS Gothic", "sans-serif"]
    plt.rcParams["axes.unicode_minus"] = False


def set_seed(seed: int = 42) -> None:
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_and_partition_cifar10(
    data_dir: str = "../datasets",
    num_clients: int = 10,
    beta: float = 0.1,
    train_ratio: float = 0.75,
    seed: int = 42,
    device: str = "cuda",
) -> Tuple[List[Dict[str, Any]], torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    """
    CIFAR-10 (60,000枚, 3x32x32, 10クラス) をチャネル標準化し、
    N=10 クライアントへ Dir(beta=0.1) で Non-IID 分割する。
    """
    set_seed(seed)
    tr_ds = torchvision.datasets.CIFAR10(root=data_dir, train=True, download=False)
    te_ds = torchvision.datasets.CIFAR10(root=data_dir, train=False, download=False)

    X_np = np.concatenate([tr_ds.data, te_ds.data], axis=0).astype(np.float32) / 255.0
    mean = np.array([0.4914, 0.4822, 0.4465], dtype=np.float32)
    std = np.array([0.2470, 0.2435, 0.2616], dtype=np.float32)
    X_np = (X_np - mean) / std
    X_all = torch.from_numpy(X_np.transpose(0, 3, 1, 2).copy())
    y_all = torch.tensor(list(tr_ds.targets) + list(te_ds.targets), dtype=torch.long)

    rng = np.random.default_rng(seed)
    y_arr = y_all.numpy()
    min_size = 0
    client_indices: List[List[int]] = [[] for _ in range(num_clients)]
    while min_size < 150:
        client_indices = [[] for _ in range(num_clients)]
        for c in range(10):
            idx_c = np.where(y_arr == c)[0]
            rng.shuffle(idx_c)
            proportions = rng.dirichlet(np.repeat(beta, num_clients))
            proportions = np.clip(proportions, 0.004, None)
            proportions = proportions / proportions.sum()
            splits = (np.cumsum(proportions) * len(idx_c)).astype(int)[:-1]
            for cid, part in enumerate(np.split(idx_c, splits)):
                client_indices[cid].extend(part.tolist())
        min_size = min(len(ci) for ci in client_indices)

    clients: List[Dict[str, Any]] = []
    tr_idx_list, te_idx_list, tr_slices = [], [], []
    offset = 0
    total_train = sum(int(len(ci) * train_ratio) for ci in client_indices)
    for cid, idx_list in enumerate(client_indices):
        idx_arr = np.array(idx_list, dtype=np.int64)
        rng.shuffle(idx_arr)
        n_tr = int(len(idx_arr) * train_ratio)
        tr_idx_list.append(torch.from_numpy(idx_arr[:n_tr]))
        te_idx_list.append(torch.from_numpy(idx_arr[n_tr:]))
        tr_slices.append((cid, offset, offset + n_tr, n_tr))
        offset += n_tr

    # 単一の GPU テンソル上に保持し、各クライアントへはゼロコピーの連続スライスを割り当てて VRAM 複製を回避
    X_train_all = X_all[torch.cat(tr_idx_list, dim=0)].to(device)
    y_train_all = y_all[torch.cat(tr_idx_list, dim=0)].to(device)
    X_test_all = X_all[torch.cat(te_idx_list, dim=0)].to(device)
    y_test_all = y_all[torch.cat(te_idx_list, dim=0)].to(device)

    for cid, s, e, n_tr in tr_slices:
        clients.append({
            "id": cid,
            "X_train": X_train_all[s:e],
            "y_train": y_train_all[s:e],
            "n_train": n_tr,
            "weight": float(n_tr) / float(total_train),
        })

    return clients, X_train_all, y_train_all, X_test_all, y_test_all


def verify_sequential_vs_stateful_sgd(
    clients: List[Dict[str, Any]], tau: int = 5, batch_size: int = 100, lr: float = 0.03, seed: int = 42, device: str = "cuda"
) -> float:
    """GroupNorm モデルの局所 SGD 更新が状態ベクトルのみで決定論的に再現・集約可能であることを確認する。"""
    set_seed(seed)
    m1 = LimitResNetGN().to(device)
    m2 = LimitResNetGN().to(device)
    x0 = get_flat_params(m1).clone()
    set_flat_params(m2, x0)

    c0 = clients[0]
    Xc, yc = c0["X_train"], c0["y_train"]
    batches = []
    for _ in range(tau):
        bi = torch.randint(0, Xc.size(0), (batch_size,), device=device)
        batches.append((Xc[bi], yc[bi]))

    m1.train()
    for xb, yb in batches:
        loss = F.cross_entropy(m1(xb), yb)
        loss.backward()
        with torch.no_grad():
            for p in m1.parameters():
                p.add_(p.grad, alpha=-lr)
                p.grad = None

    m2.train()
    opt = torch.optim.SGD(m2.parameters(), lr=lr)
    for xb, yb in batches:
        opt.zero_grad()
        loss = F.cross_entropy(m2(xb), yb)
        loss.backward()
        opt.step()

    return float(torch.max(torch.abs(get_flat_params(m1) - get_flat_params(m2))).item())


def fedsso_curvature_clip(
    s: torch.Tensor, y: torch.Tensor, lam: float = 1e-4, Lam: float = 9999.0, enforce_pd: bool = True
) -> Tuple[torch.Tensor, torch.Tensor, Optional[float], bool]:
    """原論文 FedSSO の曲率クリッピング (正定値保証): lam < ||y||^2 / (y^T s) < Lam。"""
    yy = float(torch.dot(y, y).item())
    ys = float(torch.dot(y, s).item())
    if not math.isfinite(yy) or not math.isfinite(ys):
        return s, y, None, True
    if not enforce_pd:
        return s, y, ys, False
    if ys > 0.0:
        ratio = yy / ys
        if lam < ratio < Lam:
            return s, y, ys, False
    cur = (2.0 / (lam + Lam)) * yy
    return s, y, cur, True


def adaptive_momentum_step_scalar(theta: float, gamma: float = 1e-5) -> Tuple[float, float]:
    """AdaNAQ / AdaMoQ 適応慣性スケジューラ。"""
    t2 = theta * theta
    disc = max(0.0, (t2 - gamma) ** 2 + 4.0 * t2)
    theta_next = 0.5 * ((gamma - t2) + math.sqrt(disc))
    denom = t2 * (1.0 - theta_next) + theta_next * theta_next
    mu_k = (theta * (1.0 - theta)) / denom if abs(denom) > 1e-16 else 0.0
    mu_k = max(0.0, min(float(mu_k), 0.99))
    return mu_k, theta_next


def _two_loop_direction(
    grad: torch.Tensor, p_hist: Deque[torch.Tensor], q_hist: Deque[torch.Tensor], pq_hist: Deque[float]
) -> torch.Tensor:
    if not p_hist:
        return -grad.clone()
    q = grad.clone()
    m = len(p_hist)
    alphas: List[float] = [0.0] * m
    p_list, q_list, pq_list = list(p_hist), list(q_hist), list(pq_hist)
    for i in range(m - 1, -1, -1):
        a = float(torch.dot(p_list[i], q).item()) / pq_list[i]
        alphas[i] = a
        q.add_(q_list[i], alpha=-a)
    yy_last = float(torch.dot(q_list[-1], q_list[-1]).item())
    gamma_k = pq_list[-1] / yy_last if yy_last > 1e-14 else 1.0
    r = q.mul_(gamma_k)
    for i in range(m):
        b = float(torch.dot(q_list[i], r).item()) / pq_list[i]
        r.add_(p_list[i], alpha=(alphas[i] - b))
    return -r


def _memoryless_direction(grad: torch.Tensor, s_prev: torch.Tensor, y_prev: torch.Tensor, cur_prev: float, yy_prev: float) -> torch.Tensor:
    sg = float(torch.dot(s_prev, grad).item())
    yg = float(torch.dot(y_prev, grad).item())
    denom = cur_prev if abs(cur_prev) > 1e-14 else 1e-14
    d_k = -grad + ((sg / denom) * y_prev + (yg / denom) * s_prev) - ((1.0 + yy_prev / denom) * (sg / denom) * s_prev)
    return d_k


def estimate_server_memory_mb(algo: str, d: int, m_size: int = 10) -> float:
    b_per_elem = 4.0
    if algo == "FedAvg":
        elems = d
    elif algo in ("FedSSO",):
        elems = d * d + 2 * d
    elif algo in ("FedSSO-NAQ", "FedSSO-AdaNAQ"):
        elems = d * d + 4 * d
    elif algo in ("FedSSO-MoQ", "FedSSO-AdaMoQ"):
        elems = d * d + 5 * d
    elif algo == "FedSSO-LBFGS":
        elems = (2 * m_size + 2) * d
    elif algo == "FedSSO-LNAQ":
        elems = (2 * m_size + 4) * d
    elif algo == "FedSSO-LMoQ":
        elems = (2 * m_size + 5) * d
    elif algo == "FedSSO-MLNAQ":
        elems = 6 * d
    elif algo == "FedSSO-MLMoQ":
        elems = 7 * d
    else:
        elems = d
    return (elems * b_per_elem) / (1024.0 ** 2)


def local_sgd_clients(
    model: nn.Module,
    x: torch.Tensor,
    clients: List[Dict[str, Any]],
    tau: int,
    batch_size: int,
    lr: float,
) -> torch.Tensor:
    """全クライアントで tau ステップの局所 SGD を実行し重み付き集約モデルを返す。"""
    model.train()
    v_agg = torch.zeros_like(x)
    for c in clients:
        set_flat_params(model, x)
        Xc, yc = c["X_train"], c["y_train"]
        n_tr = Xc.size(0)
        for _ in range(tau):
            bi = torch.randint(0, n_tr, (batch_size,), device=x.device)
            loss = F.cross_entropy(model(Xc[bi]), yc[bi])
            loss.backward()
            with torch.no_grad():
                for p in model.parameters():
                    p.add_(p.grad, alpha=-lr)
                    p.grad = None
        with torch.no_grad():
            v_agg.add_(get_flat_params(model), alpha=c["weight"])
    return v_agg


@torch.no_grad()
def evaluate_nn(
    model: nn.Module, x: torch.Tensor, X_train: torch.Tensor, y_train: torch.Tensor, X_test: torch.Tensor, y_test: torch.Tensor, bs: int = 2048
) -> Tuple[float, float]:
    set_flat_params(model, x)
    model.eval()
    loss_sum = 0.0
    n_tr = X_train.size(0)
    for i in range(0, n_tr, bs):
        xb, yb = X_train[i : i + bs], y_train[i : i + bs]
        loss_sum += float(F.cross_entropy(model(xb), yb, reduction="sum").item())
    correct = 0
    n_te = X_test.size(0)
    for i in range(0, n_te, bs):
        xb, yb = X_test[i : i + bs], y_test[i : i + bs]
        correct += int((model(xb).argmax(dim=1) == yb).sum().item())
    model.train()
    return loss_sum / float(n_tr), correct / float(n_te)


def get_initial_params(seed: int, device: str) -> torch.Tensor:
    set_seed(seed)
    m = LimitResNetGN().to(device)
    return get_flat_params(m).detach().clone()


def run_fedsso_moq_limit_resnet(
    algo: str,
    clients: List[Dict[str, Any]],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    rounds: int = 150,
    eval_every: int = 5,
    tau: int = 5,
    batch_size: int = 100,
    lr: float = 0.03,
    eta: float = 0.3,
    mu: float = 0.25,
    max_mu: float = 0.30,
    gamma: float = 1e-5,
    m_size: int = 10,
    lam: float = 1e-4,
    Lam: float = 9999.0,
    reset_period: int = 200,
    enforce_pd: bool = True,
    max_step_norm: float = 20.0,
    seed: int = 42,
    measure_server_time: bool = True,
) -> Dict[str, Any]:
    if torch.cuda.is_available():
        torch.backends.cudnn.benchmark = True
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()

    device = X_train.device
    model = LimitResNetGN().to(device)
    x = get_initial_params(seed, str(device))
    set_seed(seed + 100)
    d = x.numel()
    eval_set = set([1] + list(range(eval_every, rounds + 1, eval_every)) + [rounds])
    n_sub = min(5000, X_train.size(0))
    X_tr_sub, y_tr_sub = X_train[:n_sub], y_train[:n_sub]

    if algo == "FedAvg":
        eval_rounds, losses, accs, comm_rounds = [], [], [], []
        server_time_ms = 0.0
        t0 = time.perf_counter()
        for k in range(1, rounds + 1):
            v = local_sgd_clients(model, x, clients, tau=tau, batch_size=batch_size, lr=lr)
            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()
            x = v
            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            server_time_ms += (time.perf_counter() - ts) * 1000.0
            if k in eval_set:
                X_tr_ev, y_tr_ev = (X_train, y_train) if k == rounds else (X_tr_sub, y_tr_sub)
                loss, acc = evaluate_nn(model, x, X_tr_ev, y_tr_ev, X_test, y_test)
                eval_rounds.append(k)
                losses.append(loss)
                accs.append(acc)
                comm_rounds.append(k)
        peak_vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
        return {
            "eval_rounds": eval_rounds,
            "train_loss": losses,
            "test_acc": accs,
            "comm_rounds": comm_rounds,
            "clip_count": 0,
            "reset_count": 0,
            "avg_server_time_ms": server_time_ms / rounds,
            "server_mem_mb": estimate_server_memory_mb("FedAvg", d),
            "peak_vram_mb": peak_vram,
            "total_time_s": time.perf_counter() - t0,
        }

    is_full = algo in ("FedSSO", "FedSSO-NAQ", "FedSSO-MoQ", "FedSSO-AdaNAQ", "FedSSO-AdaMoQ")
    is_limited = algo in ("FedSSO-LBFGS", "FedSSO-LNAQ", "FedSSO-LMoQ")
    is_ml = algo in ("FedSSO-MLNAQ", "FedSSO-MLMoQ")
    is_naq = algo in ("FedSSO-NAQ", "FedSSO-AdaNAQ", "FedSSO-LNAQ", "FedSSO-MLNAQ")
    is_ada = algo in ("FedSSO-AdaNAQ", "FedSSO-AdaMoQ", "FedSSO-LNAQ", "FedSSO-LMoQ", "FedSSO-MLNAQ", "FedSSO-MLMoQ")
    has_momentum = algo not in ("FedSSO", "FedSSO-LBFGS")

    H = None
    try:
        if is_full:
            # d = 56,538 -> H は約 11.91 GB。完全 in-place addmm_ 更新で追加 VRAM 消費を回避。
            H = torch.eye(d, device=device, dtype=x.dtype)
        p_hist: Deque[torch.Tensor] = deque(maxlen=m_size)
        q_hist: Deque[torch.Tensor] = deque(maxlen=m_size)
        pq_hist: Deque[float] = deque(maxlen=m_size)
        ml_prev: Optional[Tuple[torch.Tensor, torch.Tensor, float, float]] = None

        vel = torch.zeros_like(x)
        theta = 1.0
        g_prev: Optional[torch.Tensor] = None
        g_base_prev: Optional[torch.Tensor] = None
        s_prev: Optional[torch.Tensor] = None

        eval_rounds, losses, accs, comm_rounds = [], [], [], []
        cum_comm, clip_count, reset_count = 0, 0, 0
        server_time_ms = 0.0
        t_total_start = time.perf_counter()

        def _reset_hessian() -> None:
            nonlocal ml_prev, reset_count
            if H is not None:
                H.zero_()
                H.diagonal().fill_(1.0)
            p_hist.clear()
            q_hist.clear()
            pq_hist.clear()
            ml_prev = None
            reset_count += 1

        for k in range(1, rounds + 1):
            v_agg = local_sgd_clients(model, x, clients, tau=tau, batch_size=batch_size, lr=lr)
            cum_comm += 1

            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            ts = time.perf_counter()

            with torch.no_grad():
                g_k = (x - v_agg) / (lr * tau)
                if k % reset_period == 0:
                    _reset_hessian()
                elif k > 1 and g_base_prev is not None and s_prev is not None:
                    y_hat = g_k - g_base_prev
                    s_c, y_c, cur, did_clip = fedsso_curvature_clip(s_prev, y_hat, lam=lam, Lam=Lam, enforce_pd=enforce_pd)
                    if did_clip:
                        clip_count += 1
                    if cur is not None and abs(cur) > 1e-14:
                        if is_full and H is not None:
                            rho = 1.0 / cur
                            Hv = H @ y_c
                            c = rho * (1.0 + rho * float(torch.dot(y_c, Hv).item()))
                            U = torch.stack([c * s_c - rho * Hv, -rho * s_c], dim=1)
                            V = torch.stack([s_c, Hv], dim=0)
                            H.addmm_(U, V)
                            del Hv, U, V
                        elif is_limited:
                            p_hist.append(s_c.clone())
                            q_hist.append(y_c.clone())
                            pq_hist.append(cur)
                        elif is_ml:
                            ml_prev = (s_c.clone(), y_c.clone(), cur, float(torch.dot(y_c, y_c).item()))

                if not has_momentum:
                    mu_k = 0.0
                elif is_ada:
                    mu_k, theta = adaptive_momentum_step_scalar(theta, gamma=gamma)
                    mu_k = min(mu_k, max_mu)
                else:
                    mu_k = mu

            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            server_time_ms += (time.perf_counter() - ts) * 1000.0

            if (not has_momentum) or k == 1 or mu_k == 0.0:
                g_base = g_k
            elif is_naq:
                x_look = x + mu_k * vel
                v_look = local_sgd_clients(model, x_look, clients, tau=tau, batch_size=batch_size, lr=lr)
                cum_comm += 1
                if measure_server_time and device.type == "cuda":
                    torch.cuda.synchronize()
                ts2 = time.perf_counter()
                with torch.no_grad():
                    g_base = (x_look - v_look) / (lr * tau)
                if measure_server_time and device.type == "cuda":
                    torch.cuda.synchronize()
                server_time_ms += (time.perf_counter() - ts2) * 1000.0
            else:
                if measure_server_time and device.type == "cuda":
                    torch.cuda.synchronize()
                ts2 = time.perf_counter()
                with torch.no_grad():
                    g_base = (1.0 + mu_k) * g_k - mu_k * g_prev
                if measure_server_time and device.type == "cuda":
                    torch.cuda.synchronize()
                server_time_ms += (time.perf_counter() - ts2) * 1000.0

            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            ts3 = time.perf_counter()

            with torch.no_grad():
                if is_full and H is not None:
                    d_k = -(H @ g_base)
                elif is_limited:
                    d_k = _two_loop_direction(g_base, p_hist, q_hist, pq_hist)
                else:
                    d_k = -g_base.clone() if ml_prev is None else _memoryless_direction(g_base, *ml_prev)

                slope = float(torch.dot(g_base, d_k).item())
                d_norm = float(torch.norm(d_k).item())
                if enforce_pd and (math.isnan(slope) or math.isnan(d_norm) or slope >= 0.0 or d_norm > max_step_norm):
                    _reset_hessian()
                    d_k = -g_base.clone()
                    gn = float(torch.norm(d_k).item())
                    if math.isfinite(gn) and gn > max_step_norm:
                        d_k.mul_(max_step_norm / gn)

                vel = mu_k * vel + eta * d_k
                x = x + vel
                g_prev = g_k.clone()
                g_base_prev = g_base.clone()
                s_prev = (eta * d_k).clone()

            if measure_server_time and device.type == "cuda":
                torch.cuda.synchronize()
            server_time_ms += (time.perf_counter() - ts3) * 1000.0

            if k in eval_set:
                X_tr_ev, y_tr_ev = (X_train, y_train) if k == rounds else (X_tr_sub, y_tr_sub)
                loss, acc = evaluate_nn(model, x, X_tr_ev, y_tr_ev, X_test, y_test)
                eval_rounds.append(k)
                losses.append(loss)
                accs.append(acc)
                comm_rounds.append(cum_comm)

        peak_vram = torch.cuda.max_memory_allocated() / (1024.0 ** 2) if device.type == "cuda" else 0.0
        return {
            "eval_rounds": eval_rounds,
            "train_loss": losses,
            "test_acc": accs,
            "comm_rounds": comm_rounds,
            "clip_count": clip_count,
            "reset_count": reset_count,
            "avg_server_time_ms": server_time_ms / rounds,
            "server_mem_mb": estimate_server_memory_mb(algo, d, m_size=m_size),
            "peak_vram_mb": peak_vram,
            "total_time_s": time.perf_counter() - t_total_start,
        }
    finally:
        if H is not None:
            del H
        del model
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()


def first_round_reaching_target(
    values: List[float], target: float, eval_rounds: List[int], comm_rounds: Optional[List[int]] = None
) -> Tuple[Optional[int], Optional[int]]:
    for idx, val in enumerate(values):
        if val >= target:
            er = eval_rounds[idx]
            cr = comm_rounds[idx] if comm_rounds is not None else er
            return er, cr
    return None, None


def run_multiseed_cifar10_resnet(
    algo_configs: List[Dict[str, Any]],
    clients: List[Dict[str, Any]],
    X_train: torch.Tensor,
    y_train: torch.Tensor,
    X_test: torch.Tensor,
    y_test: torch.Tensor,
    seeds: List[int] = DEFAULT_SEEDS,
    rounds: int = 150,
    eval_every: int = 5,
    tau: int = 5,
    batch_size: int = 100,
    targets: Tuple[float, ...] = (0.30, 0.40, 0.50, 0.55),
    save_log_dir: Optional[str] = "../datasets/ex012_cifar10_resnet_logs",
    history_csv_path: Optional[str] = "../datasets/ex012_cifar10_resnet_history.csv",
) -> Tuple[pd.DataFrame, pd.DataFrame, Dict[str, Dict[str, Any]]]:
    d = get_initial_params(seeds[0], str(X_train.device)).numel()
    bytes_per_comm = d * 8
    if save_log_dir:
        os.makedirs(save_log_dir, exist_ok=True)
    if history_csv_path and os.path.dirname(history_csv_path):
        os.makedirs(os.path.dirname(history_csv_path), exist_ok=True)

    summary_rows: List[Dict[str, Any]] = []
    per_seed_rows: List[Dict[str, Any]] = []
    history_frames: List[pd.DataFrame] = []
    curves_dict: Dict[str, Dict[str, Any]] = {}
    pbar = tqdm(total=len(algo_configs) * len(seeds), desc="CIFAR-10 LimitResNet Multi-Seed")

    for cfg in algo_configs:
        name = cfg["name"]
        algo = cfg["algo"]
        lr = cfg["lr"]
        eta = cfg.get("eta", 0.3)
        mu = cfg.get("mu", 0.25)
        max_mu = cfg.get("max_mu", 0.30)
        m_size = cfg.get("m_size", 10)
        mem_mb = estimate_server_memory_mb(algo, d, m_size=m_size)

        eval_rounds_ref: Optional[List[int]] = None
        losses_mat, accs_mat, comm_mat = [], [], []
        final_accs, max_accs, final_losses = [], [], []
        clips_list, resets_list, srv_ms_list, vram_list = [], [], [], []
        target_iters: Dict[float, List[int]] = {t: [] for t in targets}
        target_comms: Dict[float, List[int]] = {t: [] for t in targets}

        for s in seeds:
            res = run_fedsso_moq_limit_resnet(
                algo=algo,
                clients=clients,
                X_train=X_train,
                y_train=y_train,
                X_test=X_test,
                y_test=y_test,
                rounds=rounds,
                eval_every=eval_every,
                tau=tau,
                batch_size=batch_size,
                lr=lr,
                eta=eta,
                mu=mu,
                max_mu=max_mu,
                m_size=m_size,
                seed=s,
            )
            eval_rounds_ref = res["eval_rounds"]
            losses_mat.append(res["train_loss"])
            accs_mat.append(res["test_acc"])
            comm_mat.append(res["comm_rounds"])
            final_accs.append(res["test_acc"][-1])
            max_accs.append(max(res["test_acc"]))
            final_losses.append(res["train_loss"][-1])
            clips_list.append(res["clip_count"])
            resets_list.append(res["reset_count"])
            srv_ms_list.append(res["avg_server_time_ms"])
            vram_list.append(res["peak_vram_mb"])

            seed_df = pd.DataFrame({
                "Algorithm": name,
                "Seed": s,
                "Round": res["eval_rounds"],
                "Comm_Round": res["comm_rounds"],
                "Train_Loss": res["train_loss"],
                "Test_Acc": res["test_acc"],
            })
            history_frames.append(seed_df)
            if save_log_dir:
                safe_name = name.replace(" ", "_").replace("/", "_")
                seed_df.to_csv(os.path.join(save_log_dir, f"{safe_name}_seed{s}.csv"), index=False)

            row_ps: Dict[str, Any] = {
                "Algorithm": name,
                "Seed": s,
                "Final_Loss": res["train_loss"][-1],
                "Final_Acc": res["test_acc"][-1],
                "Max_Acc": max(res["test_acc"]),
                "Clip_Count": res["clip_count"],
                "Reset_Count": res["reset_count"],
                "Server_Time_ms": res["avg_server_time_ms"],
                "Server_Mem_MB": mem_mb,
                "Peak_VRAM_MB": res["peak_vram_mb"],
                "Total_Comm_Rounds": res["comm_rounds"][-1],
                "Total_Time_s": res["total_time_s"],
            }
            for t in targets:
                it_t, cm_t = first_round_reaching_target(res["test_acc"], t, res["eval_rounds"], res["comm_rounds"])
                row_ps[f"Iter@{t:.2f}"] = it_t
                row_ps[f"Comm@{t:.2f}"] = cm_t
                if it_t is not None and cm_t is not None:
                    target_iters[t].append(it_t)
                    target_comms[t].append(cm_t)
            per_seed_rows.append(row_ps)
            pbar.update(1)

        loss_arr = np.asarray(losses_mat, dtype=np.float64)
        acc_arr = np.asarray(accs_mat, dtype=np.float64)
        comm_arr = np.mean(np.asarray(comm_mat, dtype=np.float64), axis=0)
        curves_dict[name] = {
            "rounds": np.asarray(eval_rounds_ref),
            "comm_rounds": comm_arr,
            "loss_mean": np.nanmean(loss_arr, axis=0),
            "loss_std": np.nanstd(loss_arr, axis=0),
            "acc_mean": np.mean(acc_arr, axis=0),
            "acc_std": np.std(acc_arr, axis=0),
        }

        main_target = 0.40 if 0.40 in targets else targets[-1]
        mean_comm_main = float(np.mean(target_comms[main_target])) if target_comms[main_target] else float(comm_arr[-1])
        row_sum = {
            "Algorithm": name,
            "Comm_Per_Iter": round(float(comm_arr[-1]) / rounds, 3),
            "Loss_Ave": float(np.nanmean(final_losses)),
            "Acc_Ave": float(np.mean(final_accs)),
            "Acc_Med": float(np.median(final_accs)),
            "Acc_Best": float(np.max(final_accs)),
            "Acc_Worst": float(np.min(final_accs)),
            "Acc_Std": float(np.std(final_accs)),
            "MaxAcc_Ave": float(np.mean(max_accs)),
            "Clip_Ave": float(np.mean(clips_list)),
            "Reset_Ave": float(np.mean(resets_list)),
            "Server_Time_ms": float(np.mean(srv_ms_list)),
            "Server_Mem_MB": mem_mb,
            "Peak_VRAM_MB": float(np.max(vram_list)),
            f"Bytes@{main_target:.2f}": int(round(mean_comm_main * bytes_per_comm)),
        }
        for t in targets:
            row_sum[f"Reach@{t:.2f}"] = f"{len(target_iters[t])}/{len(seeds)}"
            row_sum[f"Iter@{t:.2f}"] = round(float(np.mean(target_iters[t])), 1) if target_iters[t] else None
            row_sum[f"Comm@{t:.2f}"] = round(float(np.mean(target_comms[t])), 1) if target_comms[t] else None
        summary_rows.append(row_sum)

    if history_csv_path and history_frames:
        pd.concat(history_frames, ignore_index=True).to_csv(history_csv_path, index=False)
    pbar.close()
    return pd.DataFrame(summary_rows), pd.DataFrame(per_seed_rows), curves_dict


def plot_cifar10_resnet_curves(curves_dict: Dict[str, Dict[str, Any]], save_path: Optional[str] = None) -> None:
    setup_japanese_matplotlib()
    fig, axes = plt.subplots(1, 3, figsize=(19.5, 5.4))
    styles = [
        ("FedAvg",        "#7f7f7f", "--", "o"),
        ("FedSSO",        "#000000", "-",  "s"),
        ("FedSSO-NAQ",    "#1f77b4", "-",  "^"),
        ("FedSSO-MoQ",    "#d62728", "-",  "v"),
        ("FedSSO-AdaNAQ", "#17becf", "-.", "D"),
        ("FedSSO-AdaMoQ", "#ff7f0e", "-.", "p"),
        ("FedSSO-LBFGS",  "#8c564b", ":",  "X"),
        ("FedSSO-LNAQ",   "#9467bd", "--", "<"),
        ("FedSSO-LMoQ",   "#2ca02c", "--", ">"),
        ("FedSSO-MLNAQ",  "#bcbd22", ":",  "*"),
        ("FedSSO-MLMoQ",  "#e377c2", ":",  "h"),
    ]
    for name, col, ls, mk in styles:
        if name not in curves_dict:
            continue
        c = curves_dict[name]
        r, cr = c["rounds"], c["comm_rounds"]
        axes[0].plot(r, c["loss_mean"], color=col, linestyle=ls, marker=mk, markevery=4, markersize=4.5, linewidth=1.7, label=name)
        axes[1].plot(r, c["acc_mean"], color=col, linestyle=ls, marker=mk, markevery=4, markersize=4.5, linewidth=1.7, label=name)
        axes[1].fill_between(r, c["acc_mean"] - c["acc_std"], c["acc_mean"] + c["acc_std"], color=col, alpha=0.07)
        axes[2].plot(cr, c["acc_mean"], color=col, linestyle=ls, marker=mk, markevery=4, markersize=4.5, linewidth=1.7, label=name)

    axes[0].set_title("(a) CIFAR-10 LimitResNet 訓練損失 (10シード平均)", fontsize=11.5)
    axes[0].set_xlabel("グローバル反復数 (k)")
    axes[0].set_ylabel("訓練損失 (Train Loss)")
    axes[0].set_yscale("log")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title("(b) CIFAR-10 LimitResNet テスト精度 vs 反復数", fontsize=11.5)
    axes[1].set_xlabel("グローバル反復数 (k)")
    axes[1].set_ylabel("テスト精度 (Test Accuracy)")
    axes[1].grid(True, linestyle="--", alpha=0.4)

    axes[2].set_title("(c) CIFAR-10 LimitResNet テスト精度 vs 累積通信量", fontsize=11.5)
    axes[2].set_xlabel("累積通信ラウンド数")
    axes[2].set_ylabel("テスト精度 (Test Accuracy)")
    axes[2].grid(True, linestyle="--", alpha=0.4)

    handles, labels = axes[1].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", bbox_to_anchor=(0.5, 1.07), ncol=6, fontsize=9, framealpha=0.95)
    plt.tight_layout(rect=[0, 0, 1, 0.94])
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def plot_cifar10_resnet_boxplot(per_seed_df: pd.DataFrame, save_path: Optional[str] = None) -> None:
    setup_japanese_matplotlib()
    order = [a for a in ALGO_ORDER if a in set(per_seed_df["Algorithm"])]
    data = [per_seed_df[per_seed_df["Algorithm"] == a]["Final_Acc"].values for a in order]
    fig, ax = plt.subplots(figsize=(13.5, 5.2))
    bp = ax.boxplot(data, tick_labels=order, patch_artist=True, showmeans=True)
    for patch, a in zip(bp["boxes"], order):
        patch.set_facecolor(DEFAULT_COLOR_MAP.get(a, "#cccccc"))
        patch.set_alpha(0.55)
    ax.set_title("CIFAR-10 LimitResNet (d=56,538) 最終テスト精度のシード間分布 (10シード, 150ラウンド)", fontsize=12)
    ax.set_ylabel("最終テスト精度 (Test Accuracy)")
    ax.tick_params(axis="x", rotation=25)
    ax.grid(True, axis="y", linestyle="--", alpha=0.4)
    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()


def _resolve_mean_only_flag(flag: Union[bool, str], selected_seeds: Optional[List[int]], param_name: str) -> bool:
    if isinstance(flag, str):
        if flag == "auto":
            return selected_seeds is None
        raise ValueError(f"{param_name} は True, False, または 'auto' を指定してください: {flag!r}")
    if isinstance(flag, bool):
        return flag
    raise ValueError(f"{param_name} は True, False, または 'auto' を指定してください: {flag!r}")


def load_history_csv(history_csv_path: str = "../datasets/ex012_cifar10_resnet_history.csv", log_dir: str = "../datasets/ex012_cifar10_resnet_logs") -> pd.DataFrame:
    if history_csv_path and os.path.isfile(history_csv_path):
        return pd.read_csv(history_csv_path)
    if log_dir and os.path.isdir(log_dir):
        files = sorted(glob.glob(os.path.join(log_dir, "*.csv")))
        if files:
            return pd.concat([pd.read_csv(f) for f in files], ignore_index=True)
    raise FileNotFoundError(f"履歴CSVが見つかりません: {history_csv_path} / {log_dir}")


def plot_filtered_results(
    selected_algos: Optional[List[str]] = None,
    selected_seeds: Optional[List[int]] = None,
    history_csv_path: str = "../datasets/ex012_cifar10_resnet_history.csv",
    log_dir: str = "../datasets/ex012_cifar10_resnet_logs",
    x_axis: str = "round",
    show_mean: bool = True,
    plot_mean_only: Union[bool, str] = "auto",
    table_mean_only: Union[bool, str] = "auto",
    save_path: Optional[str] = None,
) -> pd.DataFrame:
    setup_japanese_matplotlib()
    use_plot_mean_only = _resolve_mean_only_flag(plot_mean_only, selected_seeds, "plot_mean_only")
    use_table_mean_only = _resolve_mean_only_flag(table_mean_only, selected_seeds, "table_mean_only")
    df = load_history_csv(history_csv_path=history_csv_path, log_dir=log_dir)

    if selected_algos is not None:
        df = df[df["Algorithm"].isin(selected_algos)]
    if selected_seeds is not None:
        df = df[df["Seed"].isin([int(s) for s in selected_seeds])]
    if df.empty:
        raise ValueError("指定されたアルゴリズム・シード条件に一致するデータがありません。")

    algos_present = (
        [a for a in selected_algos if a in set(df["Algorithm"])]
        if selected_algos is not None
        else [a for a in ALGO_ORDER if a in set(df["Algorithm"])] + [a for a in sorted(df["Algorithm"].unique()) if a not in ALGO_ORDER]
    )
    seeds_present = sorted(int(s) for s in df["Seed"].unique())
    x_col = "Comm_Round" if x_axis == "comm" else "Round"
    x_label = "累積通信ラウンド数" if x_axis == "comm" else "グローバル反復数 (k)"

    fig, axes = plt.subplots(1, 2, figsize=(15, 5.6))
    multi_seed = len(seeds_present) > 1
    draw_mean = multi_seed and (show_mean or use_plot_mean_only)
    draw_individuals = (not multi_seed) or (not use_plot_mean_only)
    seed_linestyles = ["-", "--", "-.", ":"]

    for algo in algos_present:
        col = DEFAULT_COLOR_MAP.get(algo, "#333333")
        sub_a = df[df["Algorithm"] == algo].sort_values(["Seed", "Round"])
        if draw_individuals:
            for idx_s, s in enumerate(seeds_present):
                sub_s = sub_a[sub_a["Seed"] == s]
                if sub_s.empty:
                    continue
                ls = seed_linestyles[idx_s % len(seed_linestyles)] if (multi_seed and len(seeds_present) <= 4) else "-"
                lw = 1.1 if draw_mean else 2.0
                alpha = 0.55 if draw_mean else 0.90
                lbl = f"{algo} (seed={s})" if (not multi_seed or len(seeds_present) <= 3 or not draw_mean) else None
                axes[0].plot(sub_s[x_col], sub_s["Train_Loss"], color=col, linestyle=ls, linewidth=lw, alpha=alpha)
                axes[1].plot(sub_s[x_col], sub_s["Test_Acc"], color=col, linestyle=ls, linewidth=lw, alpha=alpha, label=lbl)
        if draw_mean:
            mean_df = sub_a.groupby("Round", as_index=False)[["Comm_Round", "Train_Loss", "Test_Acc"]].mean()
            axes[0].plot(mean_df[x_col], mean_df["Train_Loss"], color=col, linestyle="-", linewidth=2.3, alpha=0.95)
            axes[1].plot(mean_df[x_col], mean_df["Test_Acc"], color=col, linestyle="-", linewidth=2.3, alpha=0.95, label=f"{algo} (Ave, {len(seeds_present)} seeds)")

    if len(seeds_present) == 1:
        seed_desc = f"Seed={seeds_present[0]}"
    elif use_plot_mean_only:
        seed_desc = f"全{len(seeds_present)}シード平均のみ" if selected_seeds is None else f"{len(seeds_present)}シード平均のみ (Seeds={seeds_present})"
    else:
        seed_desc = f"Seeds={seeds_present}"

    axes[0].set_title(f"(a) CIFAR-10 LimitResNet 訓練損失 絞り込み比較 ({seed_desc})", fontsize=11.5)
    axes[0].set_xlabel(x_label)
    axes[0].set_ylabel("訓練損失 (Train Loss)")
    axes[0].set_yscale("log")
    axes[0].grid(True, linestyle="--", alpha=0.4)

    axes[1].set_title(f"(b) CIFAR-10 LimitResNet テスト精度 絞り込み比較 ({seed_desc})", fontsize=11.5)
    axes[1].set_xlabel(x_label)
    axes[1].set_ylabel("テスト精度 (Test Accuracy)")
    axes[1].grid(True, linestyle="--", alpha=0.4)
    handles, labels = axes[1].get_legend_handles_labels()
    if handles:
        axes[1].legend(loc="lower right", fontsize=8.5, ncol=1 if len(labels) <= 8 else 2, framealpha=0.92)

    plt.tight_layout()
    if save_path:
        plt.savefig(save_path, dpi=150, bbox_inches="tight")
    plt.show()

    max_round = df.groupby(["Algorithm", "Seed"])["Round"].transform("max")
    final_df = df[df["Round"] == max_round][["Algorithm", "Seed", "Round", "Comm_Round", "Train_Loss", "Test_Acc"]].copy()
    final_df["Algorithm"] = pd.Categorical(final_df["Algorithm"], categories=algos_present, ordered=True)
    if use_table_mean_only:
        mean_tbl = (
            final_df.groupby("Algorithm", as_index=False, observed=True)
            .agg(
                Seeds=("Seed", "count"),
                Round=("Round", "max"),
                Comm_Round=("Comm_Round", "mean"),
                Train_Loss_Ave=("Train_Loss", "mean"),
                Test_Acc_Ave=("Test_Acc", "mean"),
            )
            .sort_values("Algorithm")
            .reset_index(drop=True)
        )
        mean_tbl["Algorithm"] = mean_tbl["Algorithm"].astype(str)
        return mean_tbl
    final_df = final_df.sort_values(["Algorithm", "Seed"]).reset_index(drop=True)
    final_df["Algorithm"] = final_df["Algorithm"].astype(str)
    return final_df
