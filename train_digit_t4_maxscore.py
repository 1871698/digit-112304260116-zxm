from __future__ import annotations

import copy
import json
import math
import random
from contextlib import nullcontext
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Callable, Optional

import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from torch import nn
from torch.utils.data import DataLoader, Dataset


@dataclass
class Config:
    train_csv: str = "train.csv"
    test_csv: str = "test.csv"
    output_dir: str = "outputs_t4_maxscore"
    submission_name: str = "submission_t4_maxscore.csv"
    history_name: str = "training_history_t4_maxscore.csv"
    oof_name: str = "oof_predictions_t4_maxscore.csv"
    config_name: str = "train_config_t4_maxscore.json"
    checkpoint_prefix: str = "maxscore_seed"
    batch_size: int = 256
    epochs: int = 40
    num_folds: int = 5
    seeds: tuple[int, ...] = (42, 3407)
    num_classes: int = 10
    image_size: int = 28
    num_workers: int = 4
    use_amp: bool = True
    compile_model: bool = False
    deterministic: bool = False
    max_learning_rate: float = 2.5e-3
    weight_decay: float = 8e-5
    grad_clip_norm: float = 3.0
    early_stopping_patience: int = 8
    early_stopping_delta: float = 1e-4
    label_smoothing: float = 0.02
    mixup_alpha: float = 0.20
    mixup_probability: float = 0.50
    ema_decay: float = 0.999
    aug_probability: float = 0.85
    max_rotation_degrees: float = 10.0
    max_translation_ratio: float = 0.08
    scale_min: float = 0.94
    scale_max: float = 1.06
    noise_std: float = 0.015
    erase_probability: float = 0.05
    use_tta: bool = True
    tta_rotation_degrees: float = 4.0
    tta_shift_ratio: float = 0.05
    tta_scales: tuple[float, ...] = (1.0, 0.96, 1.04)
    ensemble_weight_power: float = 4.0


def set_seed(seed: int, deterministic: bool) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = deterministic
    torch.backends.cudnn.benchmark = not deterministic


def get_autocast_context(device: torch.device, enabled: bool):
    if enabled and device.type == "cuda":
        return torch.cuda.amp.autocast()
    return nullcontext()


def apply_affine(
    image: torch.Tensor,
    angle_radians: float,
    tx_ratio: float,
    ty_ratio: float,
    scale: float,
) -> torch.Tensor:
    theta = torch.tensor(
        [
            [scale * math.cos(angle_radians), -scale * math.sin(angle_radians), tx_ratio],
            [scale * math.sin(angle_radians), scale * math.cos(angle_radians), ty_ratio],
        ],
        dtype=image.dtype,
        device=image.device,
    ).unsqueeze(0)

    batch = image.unsqueeze(0)
    grid = F.affine_grid(theta, batch.size(), align_corners=False)
    warped = F.grid_sample(
        batch,
        grid,
        mode="bilinear",
        padding_mode="zeros",
        align_corners=False,
    )
    return warped.squeeze(0)


class RandomAffineTransform:
    def __init__(
        self,
        max_rotation_degrees: float,
        max_translation_ratio: float,
        scale_min: float,
        scale_max: float,
    ) -> None:
        self.max_rotation_radians = math.radians(max_rotation_degrees)
        self.max_translation_ratio = max_translation_ratio
        self.scale_min = scale_min
        self.scale_max = scale_max

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        angle = (torch.rand(1).item() * 2.0 - 1.0) * self.max_rotation_radians
        tx = (torch.rand(1).item() * 2.0 - 1.0) * self.max_translation_ratio
        ty = (torch.rand(1).item() * 2.0 - 1.0) * self.max_translation_ratio
        scale = self.scale_min + (self.scale_max - self.scale_min) * torch.rand(1).item()
        return apply_affine(image, angle, tx, ty, scale)


class FixedAffineTransform:
    def __init__(
        self,
        rotation_degrees: float = 0.0,
        tx_ratio: float = 0.0,
        ty_ratio: float = 0.0,
        scale: float = 1.0,
    ) -> None:
        self.angle_radians = math.radians(rotation_degrees)
        self.tx_ratio = tx_ratio
        self.ty_ratio = ty_ratio
        self.scale = scale

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return apply_affine(image, self.angle_radians, self.tx_ratio, self.ty_ratio, self.scale)


class IdentityTransform:
    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        return image


class DigitAugmenter:
    def __init__(
        self,
        probability: float,
        max_rotation_degrees: float,
        max_translation_ratio: float,
        scale_min: float,
        scale_max: float,
        noise_std: float,
        erase_probability: float,
    ) -> None:
        self.probability = probability
        self.affine = RandomAffineTransform(
            max_rotation_degrees=max_rotation_degrees,
            max_translation_ratio=max_translation_ratio,
            scale_min=scale_min,
            scale_max=scale_max,
        )
        self.noise_std = noise_std
        self.erase_probability = erase_probability

    def __call__(self, image: torch.Tensor) -> torch.Tensor:
        if torch.rand(1).item() > self.probability:
            return image

        image = image.clone()
        image = self.affine(image)
        if self.noise_std > 0:
            image = image + torch.randn_like(image) * self.noise_std
        if torch.rand(1).item() <= self.erase_probability:
            _, height, width = image.shape
            erase_h = int(torch.randint(2, 5, (1,)).item())
            erase_w = int(torch.randint(2, 5, (1,)).item())
            top = int(torch.randint(0, max(1, height - erase_h + 1), (1,)).item())
            left = int(torch.randint(0, max(1, width - erase_w + 1), (1,)).item())
            image[:, top : top + erase_h, left : left + erase_w] = 0.0
        return image.clamp(0.0, 1.0)


class DigitDataset(Dataset):
    def __init__(
        self,
        images: np.ndarray,
        labels: Optional[np.ndarray] = None,
        transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
        mean: Optional[float] = None,
        std: Optional[float] = None,
    ) -> None:
        self.images = torch.from_numpy(images).float()
        self.labels = None if labels is None else torch.from_numpy(labels).long()
        self.transform = transform
        self.mean = mean
        self.std = std

    def __len__(self) -> int:
        return self.images.shape[0]

    def __getitem__(self, index: int):
        image = self.images[index]
        if self.transform is not None:
            image = self.transform(image)
        if self.mean is not None and self.std is not None:
            image = (image - self.mean) / self.std

        if self.labels is None:
            return image

        return image, self.labels[index]


class SqueezeExcitation(nn.Module):
    def __init__(self, channels: int, reduction: int = 8) -> None:
        super().__init__()
        hidden = max(channels // reduction, 16)
        self.pool = nn.AdaptiveAvgPool2d(1)
        self.fc1 = nn.Conv2d(channels, hidden, kernel_size=1)
        self.fc2 = nn.Conv2d(hidden, channels, kernel_size=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        scale = self.pool(x)
        scale = F.silu(self.fc1(scale), inplace=True)
        scale = torch.sigmoid(self.fc2(scale))
        return x * scale


class ResidualSEBlock(nn.Module):
    def __init__(self, in_channels: int, out_channels: int, stride: int, dropout: float) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_channels, out_channels, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = nn.BatchNorm2d(out_channels)
        self.conv2 = nn.Conv2d(out_channels, out_channels, kernel_size=3, padding=1, bias=False)
        self.bn2 = nn.BatchNorm2d(out_channels)
        self.se = SqueezeExcitation(out_channels)
        self.dropout = nn.Dropout2d(dropout) if dropout > 0 else nn.Identity()

        if stride != 1 or in_channels != out_channels:
            self.shortcut = nn.Sequential(
                nn.Conv2d(in_channels, out_channels, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_channels),
            )
        else:
            self.shortcut = nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        identity = self.shortcut(x)
        out = self.conv1(x)
        out = self.bn1(out)
        out = F.silu(out, inplace=True)
        out = self.dropout(out)
        out = self.conv2(out)
        out = self.bn2(out)
        out = self.se(out)
        out = out + identity
        return F.silu(out, inplace=True)


class MaxScoreDigitNet(nn.Module):
    def __init__(self, num_classes: int = 10) -> None:
        super().__init__()
        self.stem = nn.Sequential(
            nn.Conv2d(1, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.SiLU(inplace=True),
        )
        self.layer1 = nn.Sequential(
            ResidualSEBlock(64, 64, stride=1, dropout=0.03),
            ResidualSEBlock(64, 64, stride=1, dropout=0.03),
        )
        self.layer2 = nn.Sequential(
            ResidualSEBlock(64, 128, stride=2, dropout=0.05),
            ResidualSEBlock(128, 128, stride=1, dropout=0.05),
        )
        self.layer3 = nn.Sequential(
            ResidualSEBlock(128, 256, stride=2, dropout=0.08),
            ResidualSEBlock(256, 256, stride=1, dropout=0.08),
            ResidualSEBlock(256, 256, stride=1, dropout=0.08),
        )
        self.head = nn.Sequential(
            nn.AdaptiveAvgPool2d((1, 1)),
            nn.Flatten(),
            nn.Linear(256, 256),
            nn.SiLU(inplace=True),
            nn.Dropout(0.20),
            nn.Linear(256, num_classes),
        )
        self.apply(self._init_weights)

    @staticmethod
    def _init_weights(module: nn.Module) -> None:
        if isinstance(module, nn.Conv2d):
            nn.init.kaiming_normal_(module.weight, mode="fan_out", nonlinearity="relu")
        elif isinstance(module, nn.Linear):
            nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                nn.init.zeros_(module.bias)
        elif isinstance(module, nn.BatchNorm2d):
            nn.init.ones_(module.weight)
            nn.init.zeros_(module.bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.stem(x)
        x = self.layer1(x)
        x = self.layer2(x)
        x = self.layer3(x)
        return self.head(x)


class EarlyStopping:
    def __init__(self, patience: int, min_delta: float) -> None:
        self.patience = patience
        self.min_delta = min_delta
        self.best_score = -float("inf")
        self.bad_epochs = 0

    def step(self, score: float) -> bool:
        if score > self.best_score + self.min_delta:
            self.best_score = score
            self.bad_epochs = 0
            return False
        self.bad_epochs += 1
        return self.bad_epochs >= self.patience


class ModelEMA:
    def __init__(self, model: nn.Module, decay: float) -> None:
        self.decay = decay
        self.module = copy.deepcopy(model).eval()
        for parameter in self.module.parameters():
            parameter.requires_grad_(False)

    @torch.no_grad()
    def update(self, model: nn.Module) -> None:
        model_state = model.state_dict()
        ema_state = self.module.state_dict()
        for key, ema_value in ema_state.items():
            model_value = model_state[key].detach()
            if ema_value.dtype.is_floating_point:
                ema_value.mul_(self.decay).add_(model_value, alpha=1.0 - self.decay)
            else:
                ema_value.copy_(model_value)


def smooth_one_hot(labels: torch.Tensor, num_classes: int, smoothing: float) -> torch.Tensor:
    off_value = smoothing / max(num_classes - 1, 1)
    on_value = 1.0 - smoothing
    targets = torch.full((labels.size(0), num_classes), off_value, device=labels.device, dtype=torch.float32)
    targets.scatter_(1, labels.unsqueeze(1), on_value)
    return targets


def mixup_targets(
    images: torch.Tensor,
    labels: torch.Tensor,
    alpha: float,
    probability: float,
    num_classes: int,
    smoothing: float,
) -> tuple[torch.Tensor, torch.Tensor]:
    targets = smooth_one_hot(labels, num_classes, smoothing)
    if alpha <= 0 or torch.rand(1).item() > probability:
        return images, targets

    lam = np.random.beta(alpha, alpha)
    indices = torch.randperm(images.size(0), device=images.device)
    mixed_images = images * lam + images[indices] * (1.0 - lam)
    mixed_targets = targets * lam + targets[indices] * (1.0 - lam)
    return mixed_images, mixed_targets


def soft_cross_entropy(logits: torch.Tensor, soft_targets: torch.Tensor) -> torch.Tensor:
    log_probs = F.log_softmax(logits, dim=1)
    return -(soft_targets * log_probs).sum(dim=1).mean()


def compute_normalization_stats(images: np.ndarray) -> tuple[float, float]:
    mean = float(images.mean())
    std = float(images.std())
    return mean, max(std, 1e-6)


def load_data(config: Config) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    train_df = pd.read_csv(config.train_csv)
    test_df = pd.read_csv(config.test_csv)

    labels = train_df["label"].to_numpy(dtype=np.int64)
    train_images = train_df.drop(columns=["label"]).to_numpy(dtype=np.float32)
    test_images = test_df.to_numpy(dtype=np.float32)

    train_images = train_images.reshape(-1, 1, config.image_size, config.image_size) / 255.0
    test_images = test_images.reshape(-1, 1, config.image_size, config.image_size) / 255.0
    return train_images, labels, test_images


def build_stratified_folds(labels: np.ndarray, num_folds: int, seed: int) -> list[tuple[np.ndarray, np.ndarray]]:
    rng = np.random.default_rng(seed)
    fold_buckets: list[list[int]] = [[] for _ in range(num_folds)]

    for class_id in np.unique(labels):
        class_indices = np.where(labels == class_id)[0]
        rng.shuffle(class_indices)
        for fold_index, split in enumerate(np.array_split(class_indices, num_folds)):
            fold_buckets[fold_index].extend(split.tolist())

    folds: list[tuple[np.ndarray, np.ndarray]] = []
    all_indices = np.arange(len(labels))
    for fold_index in range(num_folds):
        val_indices = np.array(sorted(fold_buckets[fold_index]), dtype=np.int64)
        train_mask = np.ones(len(labels), dtype=bool)
        train_mask[val_indices] = False
        train_indices = all_indices[train_mask]
        rng.shuffle(train_indices)
        folds.append((train_indices, val_indices))
    return folds


def build_loader_kwargs(config: Config) -> dict:
    kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if config.num_workers > 0:
        kwargs["persistent_workers"] = True
        kwargs["prefetch_factor"] = 2
    return kwargs


def build_train_val_loaders(
    train_images: np.ndarray,
    train_labels: np.ndarray,
    val_images: np.ndarray,
    val_labels: np.ndarray,
    mean: float,
    std: float,
    config: Config,
) -> tuple[DataLoader, DataLoader]:
    train_transform = DigitAugmenter(
        probability=config.aug_probability,
        max_rotation_degrees=config.max_rotation_degrees,
        max_translation_ratio=config.max_translation_ratio,
        scale_min=config.scale_min,
        scale_max=config.scale_max,
        noise_std=config.noise_std,
        erase_probability=config.erase_probability,
    )
    loader_kwargs = build_loader_kwargs(config)

    train_dataset = DigitDataset(
        images=train_images,
        labels=train_labels,
        transform=train_transform,
        mean=mean,
        std=std,
    )
    val_dataset = DigitDataset(
        images=val_images,
        labels=val_labels,
        mean=mean,
        std=std,
    )

    train_loader = DataLoader(
        train_dataset,
        batch_size=config.batch_size,
        shuffle=True,
        drop_last=False,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_dataset,
        batch_size=config.batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def build_predict_loader(
    images: np.ndarray,
    mean: float,
    std: float,
    batch_size: int,
    config: Config,
    transform: Optional[Callable[[torch.Tensor], torch.Tensor]] = None,
) -> DataLoader:
    loader_kwargs = build_loader_kwargs(config)
    dataset = DigitDataset(images=images, mean=mean, std=std, transform=transform)
    return DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        drop_last=False,
        **loader_kwargs,
    )


def maybe_compile_model(model: nn.Module, config: Config) -> nn.Module:
    if config.compile_model and hasattr(torch, "compile"):
        return torch.compile(model)
    return model


def create_model(device: torch.device, config: Config) -> nn.Module:
    model = MaxScoreDigitNet(num_classes=config.num_classes).to(device)
    model = model.to(memory_format=torch.channels_last)
    return model


def train_one_epoch(
    model: nn.Module,
    ema_model: ModelEMA,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    scheduler: Optional[torch.optim.lr_scheduler.LRScheduler],
    scaler: Optional[torch.cuda.amp.GradScaler],
    device: torch.device,
    config: Config,
) -> tuple[float, float, float]:
    model.train()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    use_amp = config.use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)
        mixed_images, soft_targets = mixup_targets(
            images=images,
            labels=labels,
            alpha=config.mixup_alpha,
            probability=config.mixup_probability,
            num_classes=config.num_classes,
            smoothing=config.label_smoothing,
        )

        optimizer.zero_grad(set_to_none=True)
        with get_autocast_context(device, use_amp):
            logits = model(mixed_images)
            loss = soft_cross_entropy(logits, soft_targets)

        if scaler is not None:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=config.grad_clip_norm)
            optimizer.step()

        ema_model.update(model)
        if scheduler is not None:
            scheduler.step()

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    avg_loss = total_loss / total_samples
    avg_acc = total_correct / total_samples
    learning_rate = optimizer.param_groups[0]["lr"]
    return avg_loss, avg_acc, learning_rate


@torch.no_grad()
def evaluate(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> tuple[float, float]:
    model.eval()
    total_loss = 0.0
    total_correct = 0
    total_samples = 0
    amp_enabled = use_amp and device.type == "cuda"

    for images, labels in loader:
        images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        labels = labels.to(device, non_blocking=True)

        with get_autocast_context(device, amp_enabled):
            logits = model(images)
            loss = F.cross_entropy(logits, labels)

        total_loss += loss.item() * labels.size(0)
        total_correct += (logits.argmax(dim=1) == labels).sum().item()
        total_samples += labels.size(0)

    return total_loss / total_samples, total_correct / total_samples


@torch.no_grad()
def predict_probabilities(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
) -> np.ndarray:
    model.eval()
    amp_enabled = use_amp and device.type == "cuda"
    outputs: list[np.ndarray] = []

    for images in loader:
        images = images.to(device, non_blocking=True).contiguous(memory_format=torch.channels_last)
        with get_autocast_context(device, amp_enabled):
            logits = model(images)
            probs = torch.softmax(logits, dim=1)
        outputs.append(probs.cpu().numpy())

    return np.concatenate(outputs, axis=0)


def build_tta_transforms(config: Config) -> list[Callable[[torch.Tensor], torch.Tensor]]:
    if not config.use_tta:
        return [IdentityTransform()]

    shift = config.tta_shift_ratio
    rotation = config.tta_rotation_degrees
    transforms: list[Callable[[torch.Tensor], torch.Tensor]] = [
        IdentityTransform(),
        FixedAffineTransform(tx_ratio=shift),
        FixedAffineTransform(tx_ratio=-shift),
        FixedAffineTransform(ty_ratio=shift),
        FixedAffineTransform(ty_ratio=-shift),
        FixedAffineTransform(rotation_degrees=rotation),
        FixedAffineTransform(rotation_degrees=-rotation),
    ]
    for scale in config.tta_scales:
        if abs(scale - 1.0) > 1e-8:
            transforms.append(FixedAffineTransform(scale=scale))
    return transforms


@torch.no_grad()
def predict_with_tta(
    model: nn.Module,
    images: np.ndarray,
    mean: float,
    std: float,
    device: torch.device,
    config: Config,
) -> np.ndarray:
    transforms = build_tta_transforms(config)
    probability_sum = np.zeros((len(images), config.num_classes), dtype=np.float32)

    for transform in transforms:
        loader = build_predict_loader(
            images=images,
            mean=mean,
            std=std,
            batch_size=config.batch_size,
            config=config,
            transform=transform,
        )
        probability_sum += predict_probabilities(
            model=model,
            loader=loader,
            device=device,
            use_amp=config.use_amp,
        )

    return probability_sum / len(transforms)


def save_submission(predictions: np.ndarray, output_path: Path) -> None:
    pd.DataFrame(
        {
            "ImageId": np.arange(1, len(predictions) + 1),
            "Label": predictions,
        }
    ).to_csv(output_path, index=False)


def save_history(history: list[dict[str, float]], output_path: Path) -> None:
    pd.DataFrame(history).to_csv(output_path, index=False)


def save_oof(predictions: np.ndarray, labels: np.ndarray, output_path: Path) -> None:
    pd.DataFrame(
        {
            "Index": np.arange(len(predictions)),
            "TrueLabel": labels,
            "PredLabel": predictions,
        }
    ).to_csv(output_path, index=False)


def save_config(config: Config, output_path: Path) -> None:
    output_path.write_text(json.dumps(asdict(config), indent=2, ensure_ascii=False), encoding="utf-8")


def train_one_run(
    run_seed: int,
    fold_index: int,
    train_indices: np.ndarray,
    val_indices: np.ndarray,
    all_train_images: np.ndarray,
    all_labels: np.ndarray,
    test_images: np.ndarray,
    output_dir: Path,
    device: torch.device,
    config: Config,
) -> tuple[np.ndarray, np.ndarray, float, list[dict[str, float]]]:
    set_seed(run_seed + fold_index, deterministic=config.deterministic)

    train_images = all_train_images[train_indices]
    train_labels = all_labels[train_indices]
    val_images = all_train_images[val_indices]
    val_labels = all_labels[val_indices]

    mean, std = compute_normalization_stats(train_images)
    train_loader, val_loader = build_train_val_loaders(
        train_images=train_images,
        train_labels=train_labels,
        val_images=val_images,
        val_labels=val_labels,
        mean=mean,
        std=std,
        config=config,
    )

    model = create_model(device, config)
    ema_model = ModelEMA(model, decay=config.ema_decay)
    model = maybe_compile_model(model, config)
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=config.max_learning_rate,
        weight_decay=config.weight_decay,
    )
    scheduler = torch.optim.lr_scheduler.OneCycleLR(
        optimizer,
        max_lr=config.max_learning_rate,
        epochs=config.epochs,
        steps_per_epoch=len(train_loader),
        pct_start=0.15,
        anneal_strategy="cos",
        div_factor=20.0,
        final_div_factor=100.0,
    )
    scaler = torch.cuda.amp.GradScaler() if config.use_amp and device.type == "cuda" else None
    early_stopping = EarlyStopping(
        patience=config.early_stopping_patience,
        min_delta=config.early_stopping_delta,
    )

    checkpoint_path = output_dir / f"{config.checkpoint_prefix}{run_seed}_fold{fold_index + 1}.pt"
    best_val_acc = -float("inf")
    history: list[dict[str, float]] = []

    for epoch in range(1, config.epochs + 1):
        train_loss, train_acc, learning_rate = train_one_epoch(
            model=model,
            ema_model=ema_model,
            loader=train_loader,
            optimizer=optimizer,
            scheduler=scheduler,
            scaler=scaler,
            device=device,
            config=config,
        )
        val_loss, val_acc = evaluate(
            model=ema_model.module,
            loader=val_loader,
            device=device,
            use_amp=config.use_amp,
        )

        history.append(
            {
                "seed": float(run_seed),
                "fold": float(fold_index + 1),
                "epoch": float(epoch),
                "learning_rate": learning_rate,
                "train_loss": train_loss,
                "train_accuracy": train_acc,
                "val_loss": val_loss,
                "val_accuracy": val_acc,
            }
        )

        print(
            f"Seed [{run_seed}] Fold [{fold_index + 1}/{config.num_folds}] "
            f"Epoch [{epoch}/{config.epochs}] "
            f"lr={learning_rate:.6f} "
            f"train_loss={train_loss:.4f} "
            f"train_acc={train_acc:.4f} "
            f"val_loss={val_loss:.4f} "
            f"val_acc={val_acc:.4f}"
        )

        if val_acc > best_val_acc:
            best_val_acc = val_acc
            torch.save(
                {
                    "ema_state_dict": ema_model.module.state_dict(),
                    "best_val_acc": best_val_acc,
                    "seed": run_seed,
                    "fold": fold_index + 1,
                    "normalization_mean": mean,
                    "normalization_std": std,
                    "config": asdict(config),
                },
                checkpoint_path,
            )
            print(f"Saved checkpoint to: {checkpoint_path}")

        if early_stopping.step(val_acc):
            print(f"Early stopping triggered for seed {run_seed}, fold {fold_index + 1}, epoch {epoch}.")
            break

    checkpoint = torch.load(checkpoint_path, map_location=device)
    ema_model.module.load_state_dict(checkpoint["ema_state_dict"])
    mean = float(checkpoint["normalization_mean"])
    std = float(checkpoint["normalization_std"])

    val_loader = build_predict_loader(
        images=val_images,
        mean=mean,
        std=std,
        batch_size=config.batch_size,
        config=config,
        transform=None,
    )
    val_probabilities = predict_probabilities(
        model=ema_model.module,
        loader=val_loader,
        device=device,
        use_amp=config.use_amp,
    )
    test_probabilities = predict_with_tta(
        model=ema_model.module,
        images=test_images,
        mean=mean,
        std=std,
        device=device,
        config=config,
    )

    return val_probabilities, test_probabilities, best_val_acc, history


def main() -> None:
    config = Config()
    output_dir = Path(config.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    set_seed(config.seeds[0], deterministic=config.deterministic)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    print(f"Using device: {device}")

    all_train_images, all_labels, test_images = load_data(config)

    oof_probability_sum = np.zeros((len(all_labels), config.num_classes), dtype=np.float32)
    oof_counts = np.zeros(len(all_labels), dtype=np.float32)
    test_probability_sum = np.zeros((len(test_images), config.num_classes), dtype=np.float32)
    ensemble_weight_sum = 0.0
    all_history: list[dict[str, float]] = []
    run_scores: list[float] = []

    for run_seed in config.seeds:
        folds = build_stratified_folds(
            labels=all_labels,
            num_folds=config.num_folds,
            seed=run_seed,
        )
        for fold_index, (train_indices, val_indices) in enumerate(folds):
            val_probabilities, test_probabilities, best_val_acc, history = train_one_run(
                run_seed=run_seed,
                fold_index=fold_index,
                train_indices=train_indices,
                val_indices=val_indices,
                all_train_images=all_train_images,
                all_labels=all_labels,
                test_images=test_images,
                output_dir=output_dir,
                device=device,
                config=config,
            )

            run_weight = float(max(best_val_acc, 1e-6) ** config.ensemble_weight_power)
            oof_probability_sum[val_indices] += val_probabilities * run_weight
            oof_counts[val_indices] += run_weight
            test_probability_sum += test_probabilities * run_weight
            ensemble_weight_sum += run_weight
            run_scores.append(best_val_acc)
            all_history.extend(history)

    oof_counts = np.maximum(oof_counts, 1e-6)
    oof_probabilities = oof_probability_sum / oof_counts[:, None]
    final_test_probabilities = test_probability_sum / max(ensemble_weight_sum, 1e-6)

    oof_predictions = oof_probabilities.argmax(axis=1)
    test_predictions = final_test_probabilities.argmax(axis=1)
    oof_accuracy = float((oof_predictions == all_labels).mean())

    save_submission(test_predictions, output_dir / config.submission_name)
    save_history(all_history, output_dir / config.history_name)
    save_oof(oof_predictions, all_labels, output_dir / config.oof_name)
    save_config(config, output_dir / config.config_name)

    print(f"Run validation accuracies: {[round(score, 4) for score in run_scores]}")
    print(f"Weighted OOF accuracy: {oof_accuracy:.4f}")
    print(f"Submission saved to: {output_dir / config.submission_name}")


if __name__ == "__main__":
    main()
