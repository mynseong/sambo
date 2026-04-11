from collections import defaultdict
import os
import sys
import random
import numpy as np
import torch
import torch.nn as nn
import torch.utils.data
import torchvision.transforms as transforms
import torchvision.datasets as datasets
from PIL import Image
from torch.utils.data import DataLoader         
from functools import partial
import models

def _worker_init_fn(worker_id, seed=0):
    np.random.seed(seed + worker_id)
    random.seed(seed + worker_id)

def set_seed(seed=1):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False

class Logger:
    def __init__(self, filename="Default.log"):
        self.terminal = sys.stdout
        self.log = open(filename, "a")

    def write(self, message):
        self.terminal.write(message)
        self.log.write(message)
        self.log.flush()

    def flush(self):
        self.terminal.flush()
        self.log.flush()

class Cutout:
    def __init__(self, size=16, p=0.5):
        self.size = size
        self.half_size = size // 2
        self.p = p

    def __call__(self, image):
        if torch.rand([1]).item() > self.p:
            return image
        left   = torch.randint(-self.half_size, image.size(1) - self.half_size, [1]).item()
        top    = torch.randint(-self.half_size, image.size(2) - self.half_size, [1]).item()
        right  = min(image.size(1), left + self.size)
        bottom = min(image.size(2), top  + self.size)
        image[:, max(0, left):right, max(0, top):bottom] = 0
        return image

CIFAR10N_PATH  = './datasets/CIFAR-N/CIFAR-10_human.pt'
CIFAR100N_PATH = './datasets/CIFAR-N/CIFAR-100_human.pt'

class CIFAR10N(datasets.CIFAR10):
    NOISE_TYPES = {
        'clean': 'clean_label',
        'aggre': 'aggre_label',
        'worse': 'worse_label',
        'rand1': 'random_label1',
        'rand2': 'random_label2',
        'rand3': 'random_label3',
    }

    def __init__(self, root, noise_type='worse', noise_path=CIFAR10N_PATH, **kwargs):
        super().__init__(root, **kwargs)
        assert noise_type in self.NOISE_TYPES, \
            f"noise_type must be one of {list(self.NOISE_TYPES.keys())}"
        noise_file = torch.load(noise_path, weights_only=False)
        clean = noise_file['clean_label'].tolist()
        assert clean == self.targets, \
            "CIFAR-10N clean_label order does not match torchvision CIFAR-10!"
        noisy = noise_file[self.NOISE_TYPES[noise_type]].tolist()
        noise_rate = 1 - sum(a == b for a, b in zip(noisy, clean)) / len(clean)
        self.targets = noisy
        print(f'CIFAR-10N  noise_type={noise_type}  noise_rate={noise_rate:.3f}')

class CIFAR100N(datasets.CIFAR100):
    NOISE_TYPES = {
        'clean': 'clean_label',
        'noisy': 'noisy_label',
    }

    def __init__(self, root, noise_type='noisy', noise_path=CIFAR100N_PATH, **kwargs):
        super().__init__(root, **kwargs)
        assert noise_type in self.NOISE_TYPES, \
            f"noise_type must be one of {list(self.NOISE_TYPES.keys())}"
        noise_file = torch.load(noise_path, weights_only=False)
        clean = noise_file['clean_label'].tolist()
        assert clean == self.targets, \
            "CIFAR-100N clean_label order does not match torchvision CIFAR-100!"
        noisy = noise_file[self.NOISE_TYPES[noise_type]].tolist()
        noise_rate = 1 - sum(a == b for a, b in zip(noisy, clean)) / len(clean)
        self.targets = noisy
        print(f'CIFAR-100N  noise_type={noise_type}  noise_rate={noise_rate:.3f}')

_CIFAR_NORMALIZE   = transforms.Normalize((0.4914, 0.4822, 0.4465), (0.2023, 0.1994, 0.2010))
_IMAGENET_NORMALIZE = transforms.Normalize((0.485, 0.456, 0.406), (0.229, 0.224, 0.225))
_TINY_IMAGENET_NORMALIZE = transforms.Normalize((0.4802, 0.4481, 0.3975), (0.2302, 0.2265, 0.2262))

def _train_transforms(cutout=True):
    aug = [transforms.RandomHorizontalFlip(), transforms.RandomCrop(32, 4),
           transforms.ToTensor(), _CIFAR_NORMALIZE]
    if cutout:
        aug.append(Cutout())
    return transforms.Compose(aug)

def _val_transforms():
    return transforms.Compose([transforms.ToTensor(), _CIFAR_NORMALIZE])

def _tiny_imagenet_train_transforms():
    return transforms.Compose([
        transforms.RandomCrop(64, padding=4),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        _TINY_IMAGENET_NORMALIZE,
    ])

def _tiny_imagenet_val_transforms():
    return transforms.Compose([
        transforms.ToTensor(),
        _TINY_IMAGENET_NORMALIZE,
    ])

class TinyImageNetValDataset(torch.utils.data.Dataset):
    def __init__(self, root, class_to_idx=None, transform=None):
        self.root = root
        self.transform = transform

        wnids_path = os.path.join(root, 'wnids.txt')
        val_dir = os.path.join(root, 'val')
        ann_path = os.path.join(val_dir, 'val_annotations.txt')
        images_dir = os.path.join(val_dir, 'images')

        if not os.path.isfile(wnids_path):
            raise FileNotFoundError(f"Missing wnids.txt: {wnids_path}")
        if not os.path.isfile(ann_path):
            raise FileNotFoundError(f"Missing val_annotations.txt: {ann_path}")
        if not os.path.isdir(images_dir):
            raise FileNotFoundError(f"Missing val images dir: {images_dir}")

        if class_to_idx is None:
            with open(wnids_path, 'r', encoding='utf-8') as f:
                class_names = [line.strip() for line in f if line.strip()]
            self.class_to_idx = {name: i for i, name in enumerate(class_names)}
        else:
            self.class_to_idx = dict(class_to_idx)

        self.samples = []
        with open(ann_path, 'r', encoding='utf-8') as f:
            for line in f:
                parts = line.strip().split('\t')
                if len(parts) < 2:
                    continue
                img_name, wnid = parts[0], parts[1]
                if wnid not in self.class_to_idx:
                    continue
                img_path = os.path.join(images_dir, img_name)
                self.samples.append((img_path, self.class_to_idx[wnid]))

        if not self.samples:
            raise RuntimeError(f"No validation samples found in: {images_dir}")

    def __len__(self):
        return len(self.samples)

    def __getitem__(self, idx):
        path, target = self.samples[idx]
        img = Image.open(path).convert('RGB')
        if self.transform is not None:
            img = self.transform(img)
        return img, target

def _imagenet_train_transforms():
    return transforms.Compose([
        transforms.RandomResizedCrop(224),
        transforms.RandomHorizontalFlip(),
        transforms.ToTensor(),
        _IMAGENET_NORMALIZE,
    ])

def _imagenet_val_transforms():
    return transforms.Compose([
        transforms.Resize(256),
        transforms.CenterCrop(224),
        transforms.ToTensor(),
        _IMAGENET_NORMALIZE,
    ])

def get_datasets_cutout(args):
    cutout    = args.cutout
    n_workers = args.workers
    batch     = args.batch_size
    val_batch = getattr(args, 'val_batch_size', 128)
    noise_type = getattr(args, 'noise_type', 'worse')

    if args.datasets == 'CIFAR10':
        train_set = datasets.CIFAR10('./datasets/', train=True, download=True,
                                     transform=_train_transforms(cutout))
        val_set   = datasets.CIFAR10('./datasets/', train=False,
                                     transform=_val_transforms())

    elif args.datasets == 'CIFAR10N':
        kw = {}
        if getattr(args, 'noise_path', None):
            kw['noise_path'] = args.noise_path
        train_set = CIFAR10N('./datasets/', noise_type=noise_type, train=True,
                             download=True, transform=_train_transforms(cutout), **kw)
        val_set   = datasets.CIFAR10('./datasets/', train=False, transform=_val_transforms())

    elif args.datasets == 'CIFAR100N':
        kw = {}
        if getattr(args, 'noise_path', None):
            kw['noise_path'] = args.noise_path
        train_set = CIFAR100N('./datasets/', noise_type=noise_type, train=True,
                              download=True, transform=_train_transforms(cutout), **kw)
        val_set   = datasets.CIFAR100('./datasets/', train=False, transform=_val_transforms())

    elif args.datasets == 'CIFAR100':
        train_set = datasets.CIFAR100('./datasets/', train=True, download=True,
                                      transform=_train_transforms(cutout))
        val_set   = datasets.CIFAR100('./datasets/', train=False, transform=_val_transforms())

    elif args.datasets in ('TinyImageNet', 'tiny-imagenet', 'tiny-imagenet-200'):
        tiny_root = getattr(args, 'tiny_imagenet_root', os.path.join('./datasets', 'tiny-imagenet-200'))
        train_dir = os.path.join(tiny_root, 'train')
        val_dir = os.path.join(tiny_root, 'val')

        if not os.path.isdir(train_dir):
            raise FileNotFoundError(f"Tiny-ImageNet train dir not found: {train_dir}")

        train_set = datasets.ImageFolder(train_dir, transform=_tiny_imagenet_train_transforms())

        val_has_class_subdirs = False
        if os.path.isdir(val_dir):
            for name in os.listdir(val_dir):
                p = os.path.join(val_dir, name)
                if os.path.isdir(p) and name != 'images':
                    val_has_class_subdirs = True
                    break

        if val_has_class_subdirs:
            val_set = datasets.ImageFolder(val_dir, transform=_tiny_imagenet_val_transforms())
        else:
            val_set = TinyImageNetValDataset(
                tiny_root,
                class_to_idx=train_set.class_to_idx,
                transform=_tiny_imagenet_val_transforms(),
            )

    elif args.datasets == 'ImageNet':
        imagenet_root = getattr(args, 'imagenet_root', './datasets/imagenet')
        train_dir = os.path.join(imagenet_root, 'train')
        val_dir   = os.path.join(imagenet_root, 'val')
        if not os.path.isdir(train_dir):
            raise FileNotFoundError(f"ImageNet train dir not found: {train_dir}")
        if not os.path.isdir(val_dir):
            raise FileNotFoundError(f"ImageNet val dir not found: {val_dir}")
        train_set = datasets.ImageFolder(train_dir, transform=_imagenet_train_transforms())
        val_set   = datasets.ImageFolder(val_dir,   transform=_imagenet_val_transforms())

    else:
        raise ValueError(f"Unknown dataset: {args.datasets}")

    train_loader = torch.utils.data.DataLoader(
        train_set, batch_size=batch, shuffle=True,
        num_workers=n_workers, pin_memory=True,
        persistent_workers=(n_workers > 0),
        worker_init_fn=partial(_worker_init_fn, seed=args.randomseed))
    val_loader = torch.utils.data.DataLoader(
        val_set, batch_size=val_batch, shuffle=False,
        num_workers=n_workers, pin_memory=True,
        persistent_workers=(n_workers > 0))
    return train_loader, val_loader

def get_model(args):
    print(f'Model: {args.arch}')

    tiny_imagenet = args.datasets in ('TinyImageNet', 'tiny-imagenet', 'tiny-imagenet-200')

    if args.datasets in ('CIFAR10', 'CIFAR10N'):
        num_classes = 10
    elif args.datasets in ('CIFAR100', 'CIFAR100N'):
        num_classes = 100
    elif tiny_imagenet:
        num_classes = 200
    elif args.datasets == 'ImageNet':
        num_classes = 1000
    else:
        raise ValueError(f"Unknown dataset: {args.datasets}")

    is_imagenet = (args.datasets == 'ImageNet')

    if (is_imagenet or tiny_imagenet) and not hasattr(models, args.arch):
        import torchvision.models as tv_models
        return tv_models.__dict__[args.arch](num_classes=num_classes)
    model_cfg = getattr(models, args.arch)
    return model_cfg.base(num_classes=num_classes, imagenet=is_imagenet, tiny_imagenet=tiny_imagenet, **model_cfg.kwargs)

class PlainSGD:
    def __init__(self, params, **kwargs):
        self.base_optimizer = torch.optim.SGD(params, **kwargs)
        self.param_groups   = self.base_optimizer.param_groups

    def first_step(self, zero_grad=False):
        self.base_optimizer.step()
        if zero_grad:
            self.base_optimizer.zero_grad()

    def second_step(self, zero_grad=False):
        if zero_grad:
            self.base_optimizer.zero_grad()

    def zero_grad(self):
        self.base_optimizer.zero_grad()

    def state_dict(self):
        return self.base_optimizer.state_dict()

    def load_state_dict(self, sd):
        self.base_optimizer.load_state_dict(sd)

    def __repr__(self):
        return f'PlainSGD({self.base_optimizer})'


class SAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "requires closure for step()"
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for group in self.param_groups for p in group["params"] if p.grad is not None
        ]), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

class ASAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, eta=0.01,
                 selective_weight=True, model=None, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, eta=eta, selective_weight=selective_weight, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        self._param_name = (
            {id(p): n for n, p in model.named_parameters()} if model is not None else {}
        )

    def _t_w(self, p, group):
        if not group["selective_weight"]:
            return torch.abs(p.data) + group["eta"]
        if self._param_name:
            if "weight" not in self._param_name.get(id(p), ""):
                return None
        elif p.ndim == 1:
            return None
        return torch.abs(p.data) + group["eta"]

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                state = self.state[p]
                if "old_p" not in state:
                    state["old_p"] = torch.empty_like(p.data)
                state["old_p"].copy_(p.data)
                if "eps" not in state:
                    state["eps"] = torch.empty_like(p.data)

        wgrads = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                t_w = self._t_w(p, group)
                if t_w is not None:
                    p.grad.mul_(t_w)
                wgrads.append(p.grad.norm(p=2))
        wgrad_norm = torch.norm(torch.stack(wgrads), p=2) + 1e-16

        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                t_w = self._t_w(p, group)
                if t_w is not None:
                    p.grad.mul_(t_w)
                eps = self.state[p]["eps"]
                eps.copy_(p.grad).mul_(group["rho"] / wgrad_norm)
                p.add_(eps)

        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                if "eps" in self.state[p]:
                    p.data.sub_(self.state[p]["eps"])
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "requires closure for step()" "ASAM requires closure."
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        norms = []
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                t_w = self._t_w(p, group)
                g = p.grad if t_w is None else p.grad * t_w
                norms.append(g.norm(p=2).to(shared_device))
        return (torch.norm(torch.stack(norms), p=2) if norms
                else torch.tensor(0.0, device=shared_device))

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups

# 원본 class ASAM:
#     def __init__(self, optimizer, model, rho=0.5, eta=0.01):
#         self.optimizer = optimizer
#         self.model = model
#         self.rho = rho
#         self.eta = eta
#         self.state = defaultdict(dict)

#     @torch.no_grad()
#     def ascent_step(self):
#         wgrads = []
#         for n, p in self.model.named_parameters():
#             if p.grad is None:
#                 continue
#             t_w = self.state[p].get("eps")
#             if t_w is None:
#                 t_w = torch.clone(p).detach()
#                 self.state[p]["eps"] = t_w
#             if 'weight' in n:
#                 t_w[...] = p[...]
#                 t_w.abs_().add_(self.eta)
#                 p.grad.mul_(t_w)
#             wgrads.append(torch.norm(p.grad, p=2))
#         wgrad_norm = torch.norm(torch.stack(wgrads), p=2) + 1.e-16
#         for n, p in self.model.named_parameters():
#             if p.grad is None:
#                 continue
#             t_w = self.state[p].get("eps")
#             if 'weight' in n:
#                 p.grad.mul_(t_w)
#             eps = t_w
#             eps[...] = p.grad[...]
#             eps.mul_(self.rho / wgrad_norm)
#             p.add_(eps)
#         self.optimizer.zero_grad()

#     @torch.no_grad()
#     def descent_step(self):
#         for n, p in self.model.named_parameters():
#             if p.grad is None:
#                 continue
#             p.sub_(self.state[p]["eps"])
#         self.optimizer.step()
#         self.optimizer.zero_grad()

# 구현했던 class ASAM(torch.optim.Optimizer):
#     """Adaptive SAM (Kwon et al., ICML 2021).
#     ε*(ρ,w) = ρ · T_w² · ∇f / ‖T_w · ∇f‖   (T_w = diag(|w| + η))
#     selective_weight=True: bias 파라미터는 plain SAM 섭동을 사용한다.
#     """
#     def __init__(self, params, base_optimizer, rho=0.05, eta=0.01,
#                  selective_weight=True, model=None, **kwargs):
#         assert rho >= 0.0, f"Invalid rho: {rho}"
#         defaults = dict(rho=rho, eta=eta, selective_weight=selective_weight, **kwargs)
#         super().__init__(params, defaults)
#         self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
#         self.param_groups = self.base_optimizer.param_groups
#         self.defaults.update(self.base_optimizer.defaults)
#         self._param_name = (
#             {id(p): n for n, p in model.named_parameters()} if model is not None else {}
#         )

#     def _t_w(self, p, group):
#         """T_w = |w|+η (weight) 또는 None (bias → plain SAM)을 반환한다."""
#         if not group["selective_weight"]:
#             return torch.abs(p.data) + group["eta"]
#         if self._param_name:
#             if "weight" not in self._param_name.get(id(p), ""):
#                 return None
#         elif p.ndim == 1:
#             return None
#         return torch.abs(p.data) + group["eta"]

#     @torch.no_grad()
#     def first_step(self, zero_grad=False):
#         """ASAM ε* = ρ·T_w²·∇f/‖T_w·∇f‖ 섭동을 w에 적용한다."""
#         grad_norm = self._grad_norm()
#         for group in self.param_groups:
#             scale = group["rho"] / (grad_norm + 1e-12)
#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 state = self.state[p]
#                 if "old_p" not in state:
#                     state["old_p"] = torch.empty_like(p.data)
#                 state["old_p"].copy_(p.data)
#                 t_w = self._t_w(p, group)
#                 e_w = (p.grad if t_w is None else p.grad * t_w * t_w) * scale.to(p)
#                 p.add_(e_w)
#         if zero_grad:
#             self.zero_grad()

#     @torch.no_grad()
#     def second_step(self, zero_grad=False):
#         """w+ε*에서 계산한 gradient로 base optimizer step 후 w를 복원한다."""
#         for group in self.param_groups:
#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 if "old_p" in self.state[p]:
#                     p.data.copy_(self.state[p]["old_p"])
#         self.base_optimizer.step()
#         if zero_grad:
#             self.zero_grad()

#     @torch.no_grad()
#     def step(self, closure=None):
#         """closure를 사용하는 ASAM 단일 step."""
#         assert closure is not None, "requires closure for step()" "ASAM requires closure."
#         closure = torch.enable_grad()(closure)
#         self.first_step(zero_grad=True)
#         closure()
#         self.second_step()

#     def _grad_norm(self):
#         """‖T_w · ∇f‖를 계산한다 (ASAM 섭동 정규화 분모)."""
#         shared_device = self.param_groups[0]["params"][0].device
#         norms = []
#         for group in self.param_groups:
#             for p in group["params"]:
#                 if p.grad is None:
#                     continue
#                 t_w = self._t_w(p, group)
#                 g = p.grad if t_w is None else p.grad * t_w
#                 norms.append(g.norm(p=2).to(shared_device))
#         return (torch.norm(torch.stack(norms), p=2) if norms
#                 else torch.tensor(0.0, device=shared_device))

#     def load_state_dict(self, state_dict):
#         super().load_state_dict(state_dict)
#         self.base_optimizer.param_groups = self.param_groups

class FriendlySAM(torch.optim.Optimizer):
    def __init__(self, params, base_optimizer, rho=0.05, sigma=1.0, lmbda=0.9,
                 adaptive=False, **kwargs):
        assert rho >= 0.0, f"Invalid rho: {rho}"
        defaults = dict(rho=rho, adaptive=adaptive, **kwargs)
        super().__init__(params, defaults)
        self.base_optimizer = base_optimizer(self.param_groups, **kwargs)
        self.param_groups = self.base_optimizer.param_groups
        self.defaults.update(self.base_optimizer.defaults)
        self.sigma = sigma
        self.lmbda = lmbda
        print(f'FriendlySAM sigma: {self.sigma} lambda: {self.lmbda}')

    @torch.no_grad()
    def first_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                grad = p.grad.clone()
                if "momentum" not in self.state[p]:
                    self.state[p]["momentum"] = grad
                else:
                    p.grad -= self.state[p]["momentum"] * self.sigma
                    self.state[p]["momentum"] = (
                        self.state[p]["momentum"] * self.lmbda + grad * (1 - self.lmbda)
                    )

        grad_norm = self._grad_norm()
        for group in self.param_groups:
            scale = group["rho"] / (grad_norm + 1e-12)
            for p in group["params"]:
                if p.grad is None:
                    continue
                self.state[p]["old_p"] = p.data.clone()
                e_w = (torch.pow(p, 2) if group["adaptive"] else 1.0) * p.grad * scale.to(p)
                p.add_(e_w)
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def second_step(self, zero_grad=False):
        for group in self.param_groups:
            for p in group["params"]:
                if p.grad is None:
                    continue
                p.data = self.state[p]["old_p"]
        self.base_optimizer.step()
        if zero_grad:
            self.zero_grad()

    @torch.no_grad()
    def step(self, closure=None):
        assert closure is not None, "requires closure for step()"
        closure = torch.enable_grad()(closure)
        self.first_step(zero_grad=True)
        closure()
        self.second_step()

    def _grad_norm(self):
        shared_device = self.param_groups[0]["params"][0].device
        return torch.norm(torch.stack([
            ((torch.abs(p) if group["adaptive"] else 1.0) * p.grad).norm(p=2).to(shared_device)
            for group in self.param_groups for p in group["params"] if p.grad is not None
        ]), p=2)

    def load_state_dict(self, state_dict):
        super().load_state_dict(state_dict)
        self.base_optimizer.param_groups = self.param_groups