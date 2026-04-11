# SAM-BO: Bayesian Optimization for Sharpness-Aware Minimization via PAC-Bayesian Generalization Proxies
A framework that automatically selects the perturbation radius (rho) of SAM-family optimizers via PAC-Bayes proxy objective and Bayesian Optimization.

## Motivation and Contribution
Conventional SAM uses a manually tuned rho on clean benchmarks, but the optimal rho changes significantly under distribution shift (noisy labels, domain shift, corruption). A poorly chosen rho degrades performance, requiring expensive re-tuning for every new data condition.
SAM-BO adaptively selects rho through a proxy objective grounded in PAC-Bayes generalization bounds, achieving robust performance under distribution shift without manual tuning.
On CIFAR-100N (40% noisy label, ResNet-18, RTX 4070 SUPER), SAM-BO achieves **67.24%** vs SAM baseline **63.10%** (**+4.14%p**), demonstrating significant improvement over the best manually tuned rho.
SAM-BO minimizes the following PAC-Bayes proxy objective via Bayesian Optimization:
```
J(rho) = L_S(w + eps*(rho)) + gamma * ||w||^2 / rho^2
```
- `L_S(w + eps*)`: Training loss after perturbation by rho
- `gamma * ||w||^2 / rho^2`: Regularization term derived from PAC-Bayes bound
- `eps*(rho)`: Average worst-case perturbation computed by SAM's first_step

## Project Structure
```
sambo/
  train.py                # Main training script (SAM/ASAM/FriendlySAM + SAM-BO)
  utils.py                # Dataset loaders, optimizer definitions
  run.ps1                 # Experiment runner (CIFAR100N: SAM baseline + SAMBO)
  requirements.txt        # Python dependencies
  bo/                     # SAM-BO core module
    config.py             #   Hyperparameter config (SAMBOConfig dataclass)
    evaluator.py          #   Rho candidate evaluation (proxy objective J(rho))
    surrogate.py          #   Gaussian Process surrogate (Matern 5/2 kernel)
    acquisition.py        #   Acquisition functions (EI, UCB)
    initialization.py     #   Initial rho sampling (LHS, log-uniform)
    runner.py             #   BO loop (init -> GP fit -> acquire -> evaluate)
    calibration.py        #   Conformal calibration (auto rho_max & gamma)
  datasets/               # Datasets (CIFAR auto-download, CIFAR-N labels included)
  models/                 # Model architectures
    resnet.py             #   ResNet (18, 34, 50, 101, 152)
    wide_resnet.py        #   WideResNet
    vgg.py                #   VGG (11, 13, 16, 19)
    pyramidnet.py         #   PyramidNet
```
Conformal calibration also automates the rho search range per optimizer and dataset.

### `bo/` Module Details
| File | Description |
|---|---|
| `config.py` | All SAM-BO hyperparameters in a single dataclass. Controls BO budget, rho search range, GP kernel, acquisition type, and regularization options. |
| `evaluator.py` | Evaluates a candidate rho: short training, eps* computation via SAM first_step averaging, returns J = perturbed_loss + reg. Model state is fully restored after each evaluation. |
| `surrogate.py` | Gaussian Process with Matern 5/2 kernel. Supports target normalization, hyperparameter fitting via marginal likelihood grid search, and predictive mean/variance. |
| `acquisition.py` | Expected Improvement (EI) and Upper Confidence Bound (UCB) for minimization. Supports observed-point masking and local refinement around top candidates. |
| `initialization.py` | Generates initial rho candidates via Latin Hypercube Sampling in log-space (default), log-uniform, or clipped normal. |
| `runner.py` | Orchestrates the full BO loop: initial evaluation, GP fitting, acquisition optimization, and logging. Returns best rho and GP posterior. |
| `calibration.py` | Conformal calibration: evaluates sharpness scores across rho candidates with statistical guarantees to determine safe rho_max and automatic gamma. |

### `models/` Module Details
| File | Description |
|---|---|
| `resnet.py` | ResNet for CIFAR (32x32) and ImageNet (224x224). Supports ResNet-18/34/50/101/152. |
| `wide_resnet.py` | WideResNet with configurable depth and widen factor. |
| `vgg.py` | VGG (11, 13, 16, 19) with batch normalization. |
| `pyramidnet.py` | PyramidNet with ShakeDrop regularization. |

### Main Scripts
| File | Description |
|---|---|
| `train.py` | Main training script. Supports SAM/ASAM/FriendlySAM training, SAM-BO rho search, conformal calibration, and checkpoint save/resume. Use `--sambo` flag to enable BO mode. |
| `utils.py` | SAM, ASAM, FriendlySAM optimizer classes. Dataset loaders for CIFAR-10/100, CIFAR-10N/100N (noisy label), Tiny-ImageNet, and ImageNet. Includes Cutout augmentation. |
| `run.ps1` | Runs SAM baseline (rho=0.5) and SAM-BO sequentially on CIFAR-100N. |

### Supported Datasets
| Dataset | Classes | Description |
|---|---|---|
| CIFAR-10 | 10 | 32x32 natural images (auto-download) |
| CIFAR-10N | 10 | CIFAR-10 + human annotator noisy labels (worse/aggre/rand) |
| CIFAR-100 | 100 | 32x32 natural images, 100 classes (auto-download) |
| CIFAR-100N | 100 | CIFAR-100 + human annotator noisy labels (40% noise) |
| Tiny-ImageNet | 200 | 64x64, 200-class subset of ImageNet |
| ImageNet | 1000 | 224x224, large-scale image classification |
> CIFAR-10/100 are automatically downloaded on first run. CIFAR-N noisy label files are included in `datasets/CIFAR-N/`.

## Requirements
| Package | Version |
|---|---|
| Python | 3.11.3 |
| torch | 2.0.1+cu118 |
| torchvision | 0.15.2+cu118 |
| torchaudio | 2.0.2+cu118 |
| timm | 0.9.8 |
| numpy | 2.4.3 |
| matplotlib | 3.10.8 |
| scipy | 1.17.1 |
| tqdm | 4.67.3 |
| scikit-learn | latest |
| pillow | 12.1.1 |

## Installation
```bash
conda create -n sambo python=3.11.3 -y
conda activate sambo
git clone https://github.com/mynseong/sambo.git
cd sambo
# PyTorch (CUDA 11.8)
pip install torch==2.0.1+cu118 torchvision==0.15.2+cu118 torchaudio==2.0.2+cu118 --index-url https://download.pytorch.org/whl/cu118
# Dependencies
pip install -r requirements.txt
```

## Running Experiments
Run from the project root:
```bash
# Linux / Server
bash run.sh
# Windows (PowerShell)
.\run.ps1
```
This executes two experiments on CIFAR-100N (40% noisy label):
1. **SAM Baseline** - Fixed rho=0.5, 200 epochs
2. **SAM-BO** - Automatic rho search via BO, then 200 epochs with optimal rho

## Output
```
results_cifar100n/
  baseline/SAM/rho0.5_seed1/
    checkpoints/
      model_best.th           # Best validation accuracy checkpoint
      checkpoint_last.th      # Last epoch (model, optimizer, scheduler, rho)
      model_epoch10.th        # Periodic checkpoints (every 10 epochs)
      ...
    log                       # Per-epoch training/validation log
  sambo/SAM/seed1/
    checkpoints/              # Same structure as above
    log
    bo_result.json            # BO results (optimal rho, search trajectory, GP posterior)
```