import copy
import math
import random
import numpy as np
import torch
from typing import Dict, List, Tuple
from .config import SAMBOConfig

def _collect_cal_batches(
    loader, n: int
) -> List[Tuple[torch.Tensor, torch.Tensor]]:
    batches: List[Tuple[torch.Tensor, torch.Tensor]] = []
    for x, y in loader:
        batches.append((x.cpu(), y.cpu()))
        if len(batches) >= n:
            break
    return batches

def _lhs_log_sample(rho_min: float, rho_max: float, n: int, seed: int) -> np.ndarray:
    rng = np.random.default_rng(seed)
    log_min, log_max = math.log(rho_min), math.log(rho_max)
    bins = np.linspace(log_min, log_max, n + 1)
    log_rho = rng.uniform(bins[:-1], bins[1:])
    log_rho.sort()
    return np.exp(log_rho).astype(np.float64)

def _compute_batch_scores(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    batch: Tuple[torch.Tensor, torch.Tensor],
    rho_candidates: np.ndarray,
    device: torch.device,
    tau: float,
    optimizer=None,
) -> Tuple[List[float], float]:
    x, y = batch
    x, y = x.to(device), y.to(device)

    was_training = model.training
    model.eval()
    model.zero_grad()

    with torch.enable_grad():
        loss_clean = criterion(model(x), y).mean()
        loss_clean.backward()

    clean_val = float(loss_clean.detach().item())

    saved_grads: Dict[str, torch.Tensor] = {
        name: p.grad.detach().clone()
        for name, p in model.named_parameters()
        if p.grad is not None
    }

    scores: List[float] = []

    if optimizer is not None:
        original_rhos = [g["rho"] for g in optimizer.param_groups]

        for rho in rho_candidates:
            for name, p in model.named_parameters():
                if name in saved_grads:
                    p.grad = saved_grads[name].clone()

            for g in optimizer.param_groups:
                g["rho"] = float(rho)

            optimizer.first_step(zero_grad=False)

            with torch.no_grad():
                loss_pert = criterion(model(x), y).mean()
            pert_val = float(loss_pert.item())

            with torch.no_grad():
                for group in optimizer.param_groups:
                    for p in group["params"]:
                        if "old_p" in optimizer.state[p]:
                            p.data.copy_(optimizer.state[p]["old_p"])

            scores.append((pert_val - clean_val) / (clean_val + tau))

        for g, rho_orig in zip(optimizer.param_groups, original_rhos):
            g["rho"] = rho_orig

    else:
        sq_sum = sum(
            p.grad.pow(2).sum().item()
            for p in model.parameters() if p.grad is not None
        )
        grad_norm = math.sqrt(sq_sum) + 1e-12
        unit_perturb: Dict[str, torch.Tensor] = {
            name: (p.grad.detach() / grad_norm).clone()
            for name, p in model.named_parameters() if p.grad is not None
        }

        for rho in rho_candidates:
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in unit_perturb:
                        p.data.add_(rho * unit_perturb[name])
            with torch.no_grad():
                pert_val = float(criterion(model(x), y).mean().item())
            with torch.no_grad():
                for name, p in model.named_parameters():
                    if name in unit_perturb:
                        p.data.sub_(rho * unit_perturb[name])
            scores.append((pert_val - clean_val) / (clean_val + tau))

    model.zero_grad()
    model.train(was_training)
    return scores, clean_val


def _conformal_quantile(scores: List[float], n: int, delta: float) -> float:
    k = math.ceil((n + 1) * (1.0 - delta))
    k = max(1, min(k, n))       
    sorted_s = sorted(scores)
    return float(sorted_s[k - 1])


def _weight_norm_sq(model: torch.nn.Module) -> float:
    with torch.no_grad():
        return float(sum(p.data.pow(2).sum().item() for p in model.parameters()))


def conformal_calibrate(
    model: torch.nn.Module,
    criterion: torch.nn.Module,
    train_loader,
    cfg: SAMBOConfig,
    optimizer=None,
    optimizer_type: str = "SAM",
    eta: float = 0.01,
) -> Dict:
    device = next(model.parameters()).device
    opt_name = type(optimizer).__name__ if optimizer is not None else optimizer_type
    print(f"\n===== Conformal Calibration  [{opt_name}] =====")
    print(f"  perturbation mode : {'optimizer.first_step()' if optimizer is not None else 'SAM (plain fallback)'}")

    random.seed(cfg.seed)
    np.random.seed(cfg.seed)
    torch.manual_seed(cfg.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg.seed)

    batches = _collect_cal_batches(train_loader, cfg.cal_n_batches)
    n = len(batches)
    if n == 0:
        raise RuntimeError("[Calibration] train_loader에서 배치를 수집할 수 없습니다.")
    print(f"  collected {n} calibration batches  (requested {cfg.cal_n_batches})")

    rho_candidates = _lhs_log_sample(
        cfg.cal_rho_global_min,
        cfg.cal_rho_global_max,
        cfg.cal_n_rho_candidates,
        seed=cfg.seed,
    )
    print(f"  rho candidates: {cfg.cal_n_rho_candidates} points  "
          f"in [{cfg.cal_rho_global_min}, {cfg.cal_rho_global_max}] (log-LHS)")

    scores_matrix: List[List[float]] = [[] for _ in range(len(rho_candidates))]
    clean_losses: List[float] = []

    model_backup = copy.deepcopy(model.state_dict())
    try:
        for batch in batches:
            scores_per_batch, clean_val = _compute_batch_scores(
                model, criterion, batch, rho_candidates, device, cfg.cal_tau,
                optimizer=optimizer,
            )
            clean_losses.append(clean_val)
            for j, s in enumerate(scores_per_batch):
                scores_matrix[j].append(s)
    finally:
        model.load_state_dict(model_backup)  

    k = math.ceil((n + 1) * (1.0 - cfg.cal_delta))
    k = max(1, min(k, n))
    q_hat: List[float] = [
        _conformal_quantile(scores_matrix[j], n, cfg.cal_delta)
        for j in range(len(rho_candidates))
    ]

    safe_rho_max = float(rho_candidates[0]) 
    n_safe = 0
    for j, rho in enumerate(rho_candidates):
        if q_hat[j] <= cfg.cal_kappa:
            safe_rho_max = float(rho)
            n_safe = j + 1
        else:
            break

    safe_rho_max = max(safe_rho_max, cfg.rho_min * 2.0)

    L_cal = float(np.mean(clean_losses))
    w_norm_sq = _weight_norm_sq(model)

    if cfg.cal_rho_min_reg is not None:
        rho_min_reg = cfg.cal_rho_min_reg
    else:
        rho_min_reg = math.sqrt(cfg.rho_min * safe_rho_max)

    if cfg.adaptive_gamma_with_norm:
        reg_ref = 1.0
        if cfg.reg_use_alpha:
            reg_ref *= cfg.cal_alpha_ratio
        if cfg.reg_use_lcl:
            reg_ref *= L_cal
        gamma_auto = reg_ref * (rho_min_reg ** 2) / max(w_norm_sq, 1e-12)
        active_terms = (
            ("a" if cfg.reg_use_alpha else "")
            + ("*L_cal" if cfg.reg_use_lcl else "")
            + ("*(rho_reg/rho)^2")
            + ("*||w||^2/w_cal" if cfg.reg_use_w else "")
        ).lstrip("*")
        gamma_desc = (
            f"reg={active_terms or '(rho_reg/rho)^2'}  "
            f"[use_alpha={cfg.reg_use_alpha}, use_lcl={cfg.reg_use_lcl}, use_w={cfg.reg_use_w}]"
        )
    else:
        gamma_auto = cfg.cal_alpha_ratio * L_cal * (rho_min_reg ** 2) / max(w_norm_sq, 1e-12)
        gamma_desc = f"a*L_cal*rho_reg^2/||w||^2  (alpha={cfg.cal_alpha_ratio})"

    print(f"  conformal k       : {k}/{n}  (delta={cfg.cal_delta})")
    print(f"  safe threshold    : kappa={cfg.cal_kappa}")
    print(f"  safe rho count    : {n_safe}/{len(rho_candidates)}")
    print(f"  rho_max (cal)     : {safe_rho_max:.5f}")
    print(f"  L_cal             : {L_cal:.4f}")
    print(f"  ||w||^2           : {w_norm_sq:.2f}")
    print(f"  rho_min           : {cfg.rho_min:.5f}")
    print(f"  rho_min_reg       : {rho_min_reg:.5f}"
          f"  ({'explicit' if cfg.cal_rho_min_reg is not None else 'geometric mean'})")
    print(f"  gamma_auto        : {gamma_auto:.4e}  ({gamma_desc})")

    print(f"\n  {'rho':>10}  {'q_hat':>8}  status")
    print(f"  {'-'*10}  {'-'*8}  ------")
    for j in range(len(rho_candidates)):
        tag = "SAFE" if q_hat[j] <= cfg.cal_kappa else "UNSAFE"
        print(f"  {rho_candidates[j]:10.5f}  {q_hat[j]:8.4f}  {tag}")
    print("===== Conformal Calibration done =====\n")

    return {
        "rho_max":        safe_rho_max,
        "gamma_auto":     gamma_auto,
        "L_cal":          L_cal,
        "w_norm_sq":      w_norm_sq,
        "rho_min_used":   cfg.rho_min,
        "rho_min_reg":    rho_min_reg,
        "rho_candidates": rho_candidates.tolist(),
        "q_hat":          q_hat,
        "k_quantile":     k,
        "n_batches":      n,
        "kappa":          cfg.cal_kappa,
        "delta":          cfg.cal_delta,
        "alpha_ratio":    cfg.cal_alpha_ratio,
        "n_safe":         n_safe,
    }