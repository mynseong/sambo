from dataclasses import dataclass, field
from typing import List, Optional

@dataclass
class SAMBOConfig:
    # 초기 설정
    seed: int = 1   # 시드
    rho_min: float = 1e-2   # rho 탐색 범위 최솟값
    rho_max: float = 1.0   # rho 탐색 범위 최댓값
    n_init: int = 10   # 초기 탐색에 사용할 rho 개수
    init_strategy: str = "lhs_log"   # 초기 rho 샘플링 전략: "log_uniform" | "lhs_log" | "normal_clipped"
    init_center: float = 0.1   # normal_clipped에서 초기 샘플링의 중심값 (log scale)
    init_sigma: float = 0.5   # normal_clipped에서 초기 샘플링의 표준편차 (log scale)

    # BO surrogate/acquisition 설정
    acquisition: str = "ei"   # acquisition 함수 유형: "ei" (Expected Improvement) | "ucb" (Upper Confidence Bound)
    ei_xi: float = 0.01   # EI에서 탐색-활용 균형 조절 (값이 클수록 탐색 선호)
    auto_set_ei_best: bool = True   # True면 acquisition 최적화 전에 EI의 f_best를 관측된 y의 최솟값으로 자동 설정 (기본값: True)
    ucb_beta: float = 2.0   # UCB에서 탐색-활용 균형 조절 (값이 클수록 탐색 선호)
    kernel_type: str = "matern52"   # GP 커널 유형: "rbf" | "matern52"
    lengthscale: float = 1   # GP RBF 커널의 lengthscale 또는 Matern 커널의 거리 척도
    noise_var: float = 1e-4   # GP 관측 노이즈 분산
    prior_var: float = 1.0    # GP 사전 분산 
    jitter: float = 1e-6   # GP 수치 안정성을 위한 jitter 분산
    normalize_targets: bool = True   # GP 타겟 정규화 여부 (평균 0, 표준편차 1)
    min_y_std: float = 1e-6   # GP 예측 표준편차의 최솟값
    fit_hyperparams: bool = True   # GP 하이퍼파라미터 최적화 여부
    fit_every: int = 1   # fit_hyperparams가 True일 때, 관측이 추가될 때마다 몇 번마다 하이퍼파라미터를 최적화
    ls_grid: Optional[List[float]] = field(default_factory=lambda: [0.3, 0.5, 1.0, 1.5, 2.0, 3.0])   # GP lengthscale 후보 그리드
    noise_grid: Optional[List[float]] = field(default_factory=lambda: [1e-3, 5e-3, 1e-2, 5e-2, 0.1])   # GP 노이즈 분산 후보 그리드
    prior_grid: Optional[List[float]] = field(default_factory=lambda: [0.1, 0.5, 1.0, 2.0])   # GP 사전 분산 후보 그리드
    include_noise_in_sigma: bool = False   # acquisition 함수에서 GP 예측의 표준편차에 관측 노이즈 포함 여부
    avoid_observed: bool = True   # acquisition 최적화 시 이미 평가된 rho 후보를 제외할지 여부
    dedup_radius: float = 0.07   # avoid_observed가 True일 때 이미 평가된 log(rho)에서 제외할 반경 (log scale). 0이면 dedup_decimals 사용
    dedup_decimals: int = 3   # dedup_radius=0일 때 log(rho) 반올림 소수점 자릿수
    refine: bool = False   # acquisition 최적화 후 후보 rho를 국소적으로 추가 샘플링하여 최적화할지 여부
    top_k: int = 3   # refine가 True일 때 acquisition 점수가 가장 좋은 상위 k 후보를 국소 최적화 대상으로 선택할 개수
    refine_radius: float = 0.5   # refine가 True일 때 후보 rho 주변을 추가 샘플링할 반경 (log scale)
    refine_candidates: int = 100   # refine가 True일 때 각 후보 주변에 샘플링할 점 개수

    # 목적 함수 평가 설정
    budget: int = 20   # BO 예산
    train_budget_epochs: int = 1   # 각 BO iteration마다 SAM 모델을 학습할 에포크 수
    eval_n_batches: int = 10   # 각 BO iteration마다 평가에 사용할 배치 수 (평균 성능 안정화)
    epsilon_k: int = 10   # ε*_j 계산에 사용할 배치
    gamma: float = 1e-7   # reg = gamma * ||w||^2 / rho^2  (adaptive_gamma_with_norm=False 시 사용)
    adaptive_gamma_with_norm: bool = False   # True → reg = (ρ_reg/ρ)² × [α] × [L_clean] × [‖w‖²/w_cal]
    max_iters: int = 0   # BO 학습 루프에서 epoch당 최대 iteration 수 (0=무제한)
    n_candidates: int = 500   # BO에서 후보 rho를 샘플링할 때 사용할 점 개수

    # 랜덤성 옵션
    resample_eval_batches: bool = False # True면 매 evaluate()마다 proxy_loader에서 배치 재샘플링
    random_grid_search: bool = False    # True면 GP hyperparameter grid를 랜덤 서브샘플링
    random_grid_frac: float = 0.5       # random_grid_search 시 각 grid에서 탐색할 비율

    # 보정 설정
    cal_n_batches: int = 100            # calibration에 사용할 배치 수
    cal_n_rho_candidates: int = 30      # calibration rho 후보 수 (log-LHS)
    cal_rho_global_min: float = 0.01    # calibration 탐색 전역 하한
    cal_rho_global_max: float = 5.0     # calibration 탐색 전역 상한
    cal_kappa: float = 0.8              # safe threshold κ: q̂(rho) ≤ κ 이면 safe
    cal_delta: float = 0.1              # conformal failure probability δ
    cal_alpha_ratio: float = 0.5        # regularizer 비율 α: reg/loss = α at rho_min_reg
    cal_tau: float = 1e-6               # nonconformity score 분모 안정화 상수 τ
    cal_rho_min_reg: Optional[float] = None  # reg 기준점 ρ_reg. None → sqrt(rho_min * rho_max) (log-scale 기하평균)
    reg_use_alpha: bool = False   # reg에 α 곱 포함 여부
    reg_use_lcl:   bool = False   # reg에 L_clean 곱 포함 여부
    reg_use_w:     bool = False   # reg에 ‖w_t‖²/w_cal 곱 포함 여부
    cal_w_norm_sq: Optional[float] = None  # conformal calibration 시점의 ‖w‖² (reg_use_w 정규화용)