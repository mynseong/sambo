# CIFAR100N: SAM baseline (rho=0.5) + SAMBO, 200 epochs
Push-Location $PSScriptRoot
$env:CUDA_VISIBLE_DEVICES = "0"

$DATASETS   = "CIFAR100N"
$NOISE_TYPE = "noisy"
$MODEL      = "resnet18"
$SCHEDULE   = "cosine"
$WD         = 0.001
$EPOCH      = 200
$BZ         = 128
$LR         = 0.05
$SIGMA      = 1.0
$LMBDA      = 0.6
$ETA        = 0.01
$WORKERS    = 4
$SEED       = 1

$SAMBO_N_INIT       = 10
$SAMBO_BUDGET       = 20
$SAMBO_EPOCHS       = 1
$SAMBO_GAMMA        = 5e-6
$SAMBO_RHO_MIN      = 0.03
$SAMBO_RHO_MAX      = 1.0
$SAMBO_EVAL_BATCHES = 10
$SAMBO_EPSILON_K    = 10
$SAMBO_PROXY_SIZE   = 1280
$BASELINE_RHO       = 0.5

# 1) SAM Baseline
$DST = "results_cifar100n/baseline/SAM/rho${BASELINE_RHO}_seed${SEED}"
Write-Host "=== SAM Baseline | rho=$BASELINE_RHO | seed=$SEED ===" -ForegroundColor Cyan

python -u train.py `
    --datasets      $DATASETS `
    --noise_type    $NOISE_TYPE `
    --arch          $MODEL `
    --epochs        $EPOCH `
    --weight-decay  $WD `
    --randomseed    $SEED `
    --lr            $LR `
    --rho           $BASELINE_RHO `
    --optimizer     SAM `
    --save-dir      "${DST}/checkpoints" `
    --log-dir       $DST `
    --log-name      log `
    -p              200 `
    --schedule      $SCHEDULE `
    -b              $BZ `
    --cutout `
    --workers       $WORKERS `
    --sigma         $SIGMA `
    --lmbda         $LMBDA `
    --eta           $ETA

# 2) SAMBO
$DST = "results_cifar100n/sambo/SAM/seed${SEED}"
Write-Host "=== SAMBO | rho=[$SAMBO_RHO_MIN,$SAMBO_RHO_MAX] | gamma=$SAMBO_GAMMA | seed=$SEED ===" -ForegroundColor Cyan

python -u train.py `
    --datasets             $DATASETS `
    --noise_type           $NOISE_TYPE `
    --arch                 $MODEL `
    --epochs               $EPOCH `
    --weight-decay         $WD `
    --randomseed           $SEED `
    --lr                   $LR `
    --rho                  0.1 `
    --optimizer            SAM `
    --save-dir             "${DST}/checkpoints" `
    --log-dir              $DST `
    --log-name             log `
    -p                     200 `
    --schedule             $SCHEDULE `
    -b                     $BZ `
    --cutout `
    --workers              $WORKERS `
    --sigma                $SIGMA `
    --lmbda                $LMBDA `
    --eta                  $ETA `
    --sambo `
    --sambo_n_init         $SAMBO_N_INIT `
    --sambo_budget         $SAMBO_BUDGET `
    --sambo_epochs         $SAMBO_EPOCHS `
    --sambo_gamma          $SAMBO_GAMMA `
    --sambo_rho_min        $SAMBO_RHO_MIN `
    --sambo_rho_max        $SAMBO_RHO_MAX `
    --sambo_eval_batches   $SAMBO_EVAL_BATCHES `
    --sambo_epsilon_k      $SAMBO_EPSILON_K `
    --sambo_proxy_size     $SAMBO_PROXY_SIZE

Write-Host "=== Done ===" -ForegroundColor Green
Pop-Location