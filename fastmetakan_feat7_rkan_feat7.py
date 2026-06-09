"""
EfficientNet-B3 hybrid model:

1. Replace the last spatial convolution inside the features[7] with
   FastMetaKANConv.
2. Wrap that modified feature[7] with a residualKAN branch.
"""

from __future__ import annotations

import dataclasses
import gc
import os
import random
import warnings
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns
import torch
import torch.nn.functional as F
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import train_test_split
from torch import nn
from torch.amp import GradScaler, autocast
from torch.utils.data import DataLoader, Subset
from torchvision import datasets, transforms
from torchvision.models import EfficientNet_B3_Weights, efficientnet_b3
from tqdm.auto import tqdm


os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

MODULE_DIR = Path(__file__).resolve().parents[1]
if str(MODULE_DIR) not in sys.path:
    sys.path.insert(0, str(MODULE_DIR))


from helper.metafastkan.metafastconvkan import FastMetaKANConv2DLayer, HyperNetwork
from helper.residualkan.effnetb3_rkan import RKAN_Block


@dataclasses.dataclass
class Config:
    data_dir: Path = Path("data/teaLeafBD")
    save_dir: Path = Path("checkpoints/fastmetakan_feat7_rkan_feat7")
    image_size: int = 300
    random_seed: int = 42
    num_workers: int = 0
    persistent_workers: bool = False
    train_batch_size: int = 32
    eval_batch_size: int = 32
    val_size: float = 0.2
    epochs: int = 20
    lr: float = 1e-4
    weight_decay: float = 1e-4
    label_smoothing: float = 0.1
    amp: bool = True
    classifier_dropout: float = 0.3
    pretrained: bool = True
    
    metaconv_grid_size: int = 3
    metaconv_embedding_dim: int = 1
    metaconv_hidden_dim: int = 32
    metaconv_dropout: float = 0.0
    metaconv_dropout_hyper: float = 0.0
    metaconv_grid_range: tuple[float, float] = (-1.0, 1.0)
    metaconv_lr_h: float = 1e-4
    metaconv_lr_e: float = 1e-3
    
    rkan_reduce_ratio: int = 2
    rkan_zero_init_residual: bool = True
    
    epsilon: float = 0.0
    adv_prob: float = 0.5
    resume: bool = True
    resume_path: Path | None = None


IMAGE_MEAN = [0.485, 0.456, 0.406]
IMAGE_STD = [0.229, 0.224, 0.225]


def seed_everything(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def build_transforms(image_size: int):
    train_transform = transforms.Compose(
        [
            transforms.RandomResizedCrop(image_size, scale=(0.7, 1.0)),
            transforms.RandomHorizontalFlip(),
            transforms.RandomRotation(20),
            transforms.ColorJitter(
                brightness=0.2,
                contrast=0.2,
                saturation=0.2,
                hue=0.05,
            ),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    val_transform = transforms.Compose(
        [
            transforms.Resize((image_size, image_size)),
            transforms.ToTensor(),
            transforms.Normalize(mean=IMAGE_MEAN, std=IMAGE_STD),
        ]
    )
    return train_transform, val_transform


def build_train_val_datasets(config: Config):
    if not config.data_dir.exists():
        raise FileNotFoundError(f"Khong tim thay thu muc du lieu tai: {config.data_dir}")

    train_transform, val_transform = build_transforms(config.image_size)
    train_dataset = datasets.ImageFolder(root=config.data_dir, transform=train_transform)
    val_dataset = datasets.ImageFolder(root=config.data_dir, transform=val_transform)
    class_names = train_dataset.classes
    targets = np.array(train_dataset.targets)
    indices = np.arange(len(targets))
    train_idx, val_idx = train_test_split(
        indices,
        test_size=config.val_size,
        shuffle=True,
        stratify=targets,
        random_state=config.random_seed,
    )
    return train_dataset, val_dataset, class_names, targets, train_idx, val_idx


def compute_class_weights(targets: np.ndarray, num_classes: int) -> torch.Tensor:
    class_counts = np.bincount(targets, minlength=num_classes)
    class_weights = len(targets) / (num_classes * np.maximum(class_counts, 1))
    return torch.tensor(class_weights, dtype=torch.float32)


def build_split_loaders(
    train_dataset,
    val_dataset,
    train_idx: np.ndarray,
    val_idx: np.ndarray,
    config: Config,
):
    train_subset = Subset(train_dataset, train_idx.tolist())
    val_subset = Subset(val_dataset, val_idx.tolist())

    loader_kwargs = {
        "num_workers": config.num_workers,
        "pin_memory": torch.cuda.is_available(),
    }
    if config.num_workers > 0:
        loader_kwargs["persistent_workers"] = config.persistent_workers

    train_loader = DataLoader(
        train_subset,
        batch_size=config.train_batch_size,
        shuffle=True,
        **loader_kwargs,
    )
    val_loader = DataLoader(
        val_subset,
        batch_size=config.eval_batch_size,
        shuffle=False,
        **loader_kwargs,
    )
    return train_loader, val_loader


def get_classifier_in_features(classifier: nn.Module) -> int:
    if hasattr(classifier, "in_features"):
        return classifier.in_features
    if isinstance(classifier, nn.Sequential):
        for module in reversed(classifier):
            if hasattr(module, "in_features"):
                return module.in_features
    raise TypeError(f"Khong tim thay in_features trong classifier: {classifier}")


class MetaFastConvKAN(nn.Module):
    """
    Conv2d-compatible wrapper around FastMetaKANConv2DLayer.

    FastMetaKANConv2DLayer expects convolution weights generated by a hypernet
    at forward time, so this wrapper owns the embeddings/hypernet and exposes a
    normal ``forward(x)`` interface for EfficientNet replacement.
    """

    def __init__(
        self,
        conv: nn.Conv2d,
        *,
        grid_size: int,
        embedding_dim: int,
        hidden_dim: int,
        dropout: float,
        dropout_hyper: float,
        grid_range: tuple[float, float],
    ) -> None:
        super().__init__()
        self.in_channels = conv.in_channels
        self.out_channels = conv.out_channels
        self.kernel_size = _pair(conv.kernel_size)
        self.stride = _pair(conv.stride)
        self.padding = _pair(conv.padding)
        self.dilation = _pair(conv.dilation)
        self.groups = conv.groups
        self.padding_mode = conv.padding_mode
        self.grid_size = grid_size

        if self.kernel_size[0] != self.kernel_size[1]:
            raise ValueError("MetaFastConvKAN only supports square kernels")
        if conv.bias is not None:
            warnings.warn(
                "MetaFastConvKAN ignores Conv2d bias terms; bias is not copied.",
                UserWarning,
            )

        if self.padding_mode != "zeros":
            self._conv_padding = (0, 0)
            self._reversed_padding_repeated_twice = tuple(
                value for value in reversed(self.padding) for _ in range(2)
            )
        else:
            self._conv_padding = self.padding
            self._reversed_padding_repeated_twice = None

        self.in_per_group = self.in_channels // self.groups
        self.out_per_group = self.out_channels // self.groups
        self.kernel_side = self.kernel_size[0]
        self.layer = FastMetaKANConv2DLayer(
            self.in_channels,
            self.out_channels,
            kernel_size=self.kernel_side,
            groups=self.groups,
            padding=self._conv_padding,
            stride=self.stride,
            dilation=self.dilation,
            grid_size=grid_size,
            base_activation=nn.SiLU,
            grid_range=list(grid_range),
            dropout=dropout,
            norm_layer=nn.InstanceNorm2d,
            affine=True,
        )
        self.hyper_net = HyperNetwork(
            input_dim=embedding_dim,
            hidden_dim=hidden_dim,
            output_dim=grid_size + 1,
            dropout_hyper=dropout_hyper,
        )

        n_connections = (
            self.out_channels
            * self.in_per_group
            * self.kernel_side
            * self.kernel_side
        )
        self.embeddings = nn.Parameter(
            torch.randn(n_connections, embedding_dim)
        )
        nn.init.xavier_uniform_(self.embeddings)

    def _make_layer_weight(self) -> torch.Tensor:
        weights = self.hyper_net(self.embeddings)
        weights = weights.view(
            self.out_channels,
            self.in_per_group,
            self.kernel_side,
            self.kernel_side,
            self.grid_size + 1,
        )
        spline_weight = weights[..., : self.grid_size]
        spline_weight = spline_weight.permute(0, 1, 4, 2, 3).reshape(
            self.out_channels,
            self.in_per_group * self.grid_size,
            self.kernel_side,
            self.kernel_side,
        )
        base_weight = weights[..., self.grid_size]
        return torch.cat([spline_weight, base_weight], dim=1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if self.padding_mode != "zeros":
            x = F.pad(x, self._reversed_padding_repeated_twice, mode=self.padding_mode)

        layer_weight = self._make_layer_weight()
        base_weight = layer_weight[:, -self.in_per_group :, :, :]
        base_output = F.conv2d(
            self.layer.base_activation(x),
            base_weight,
            stride=self.stride,
            padding=self._conv_padding,
            dilation=self.dilation,
            groups=self.groups,
        )

        spline_input = x
        if self.layer.dropout is not None:
            spline_input = self.layer.dropout(spline_input)
        normalized_groups = [
            self.layer.layer_norm[group_idx](x_group)
            for group_idx, x_group in enumerate(
                torch.split(spline_input, self.in_per_group, dim=1)
            )
        ]
        normalized = torch.cat(normalized_groups, dim=1)
        spline_basis = self.layer.rbf(normalized)
        spline_basis = spline_basis.moveaxis(-1, 2).flatten(1, 2)
        spline_weight = layer_weight[:, : -self.in_per_group, :, :]
        spline_output = F.conv2d(
            spline_basis,
            spline_weight,
            stride=self.stride,
            padding=self._conv_padding,
            dilation=self.dilation,
            groups=self.groups,
        )

        return base_output + spline_output


def _pair(x) -> tuple[int, int]:
    if isinstance(x, tuple):
        return int(x[0]), int(x[1])
    return int(x), int(x)


def _conv2d_to_metafastkan(conv: nn.Conv2d, config: Config) -> MetaFastConvKAN:
    return MetaFastConvKAN(
        conv,
        grid_size=config.metaconv_grid_size,
        embedding_dim=config.metaconv_embedding_dim,
        hidden_dim=config.metaconv_hidden_dim,
        dropout=config.metaconv_dropout,
        dropout_hyper=config.metaconv_dropout_hyper,
        grid_range=config.metaconv_grid_range,
    )


def _is_spatial_conv(conv: nn.Conv2d) -> bool:
    return tuple(conv.kernel_size) != (1, 1)

def _is_depthwise_spatial_conv(conv: nn.Conv2d) -> bool:
    return _is_spatial_conv(conv) and conv.groups == conv.in_channels and conv.in_channels == conv.out_channels


def _get_child_module(module: nn.Module, child_name: str) -> nn.Module:
    return module[int(child_name)] if child_name.isdigit() else getattr(module, child_name)


def _set_child_module(module: nn.Module, child_name: str, new_child: nn.Module) -> None:
    if child_name.isdigit():
        module[int(child_name)] = new_child
    else:
        setattr(module, child_name, new_child)


def replace_depthwise_conv_in_feature_with_metafastkan(
    model: nn.Module,
    config: Config,
    feature_index: int,
    depthwise_index: int = -1,
) -> nn.Module:
    if feature_index < 0 or feature_index >= len(model.features):
        raise IndexError(
            f"feature_index={feature_index} nam ngoai model.features "
            f"co {len(model.features)} phan tu"
        )

    feature = model.features[feature_index]
    depthwise_conv_paths = [
        module_name
        for module_name, module in feature.named_modules()
        if isinstance(module, nn.Conv2d) and _is_depthwise_spatial_conv(module)
    ] # ["0.block.1.0", "1.block.1.0", "2.block.1.0", "3.block.1.0", "4.block.1.0", "5.block.1.0", "6.block.1.0"]
    
    if not depthwise_conv_paths:
        raise RuntimeError(
            f"Khong tim thay depthwise spatial conv trong features[{feature_index}] "
            "de thay the bang MetaFastConvKAN"
        )

    try:
        module_path = depthwise_conv_paths[depthwise_index]
        #module_path = "1.block.1.0" stand for feature[1].block[1][0]
        # 2th MBConv in feature 
        # .block: core of MBConv
        # .1: Depthwise conv in MBConv (0: the first conv is the expansion conv, 1: the depthwise conv, 2: Squeeze-and-Excitation, 3: the Pointwise conv)
        # .0: first layer in the depthwise conv, which is the actual nn.Conv2d to replace (the second layer is BatchNorm) 
    except IndexError as exc:
        raise IndexError(
            f"depthwise_index={depthwise_index} nam ngoai danh sach "
            f"{len(depthwise_conv_paths)} depthwise conv trong features[{feature_index}]"
        ) from exc

    parent = feature
    path_parts = module_path.split(".") # ["1", "block", "1", "0"]
    for child_name in path_parts[:-1]: # ["1", "block", "1"]
        parent = _get_child_module(parent, child_name)
        
    #parent = feature[1].block[1] 

    last_child_name = path_parts[-1] # "0"
    conv = _get_child_module(parent, last_child_name)
    # conv = feature[1].block[1][0] 
    
    if not isinstance(conv, nn.Conv2d):
        raise TypeError(f"Expected nn.Conv2d at path {module_path}, got {type(conv).__name__}")

    print(
        "Replacing EfficientNet-B3 depthwise conv with MetaFastConvKAN: "
        f"features.{feature_index}.{module_path} | "
        f"depthwise_index={depthwise_index} | "
        f"in_channels={conv.in_channels}, "
        f"out_channels={conv.out_channels}, "
        f"kernel_size={conv.kernel_size}, "
        f"stride={conv.stride}, "
        f"groups={conv.groups}",
        flush=True,
    )
    warnings.warn(
        "Selected Conv2d is depthwise. MetaFastConvKAN will preserve groups, "
        "but per-group normalization can make training slower.",
        UserWarning,
    )

    _set_child_module(parent, last_child_name, _conv2d_to_metafastkan(conv, config))
    return model


def build_model(num_labels: int, config: Config) -> nn.Module:
    weights = EfficientNet_B3_Weights.IMAGENET1K_V1 if config.pretrained else None
    try:
        model = efficientnet_b3(weights=weights)
    except Exception as exc:
        if not config.pretrained:
            raise
        warnings.warn(
            "Khong tai duoc pretrained EfficientNet-B3 weights, "
            f"se fallback sang weights=None. Chi tiet: {exc}",
            UserWarning,
        )
        model = efficientnet_b3(weights=None)

    
    for depthwise_index in [1, 0]:
        model = replace_depthwise_conv_in_feature_with_metafastkan(
            model,
            config,
            feature_index=7,
            depthwise_index=depthwise_index,
        )
    
    old_features = model.features
    final_stage = nn.Sequential(
        old_features[7],
    )
    
    final_stage_rkan = RKAN_Block(
        stage=final_stage,
        in_channels=232,
        out_channels=384,
        stride=1,
        reduce_ratio=config.rkan_reduce_ratio,
        is_last_stage=True,
        zero_init_residual=config.rkan_zero_init_residual,
    )
    model.features = nn.Sequential(
        old_features[0],
        old_features[1],
        old_features[2],
        old_features[3],
        old_features[4],
        old_features[5],
        old_features[6],
        final_stage_rkan,
        old_features[8],
    )

    in_features = get_classifier_in_features(model.classifier)
    model.classifier = nn.Sequential(
        nn.Dropout(p=config.classifier_dropout, inplace=True),
        nn.Linear(in_features, num_labels),
    )
    
    return model


def build_optimizer(model: nn.Module, config: Config):
    hypernet_params = []
    embedding_params = []
    for module in model.modules():
        if isinstance(module, MetaFastConvKAN):
            hypernet_params.extend(module.hyper_net.parameters())
            embedding_params.append(module.embeddings)

    metaconv_param_ids = {id(param) for param in hypernet_params + embedding_params}
    backbone_params = [
        param
        for param in model.parameters()
        if param.requires_grad and id(param) not in metaconv_param_ids
    ]

    return torch.optim.AdamW(
        [
            {
                "params": backbone_params,
                "lr": config.lr,
                "weight_decay": config.weight_decay,
            },
            {
                "params": hypernet_params,
                "lr": config.metaconv_lr_h,
                "weight_decay": config.weight_decay,
            },
            {
                "params": embedding_params,
                "lr": config.metaconv_lr_e,
                "weight_decay": config.weight_decay,
            },
        ]
    )

def fgsm_perturbation(
    model: nn.Module,
    images: torch.Tensor,
    targets: torch.Tensor,
    criterion: nn.Module,
    epsilon: float,
) -> torch.Tensor:
    if epsilon == 0.0:
        return images

    adv_images = images.detach().clone().requires_grad_(True)
    adv_logits = model(adv_images)
    adv_loss = criterion(adv_logits, targets)
    sign_grad = torch.autograd.grad(adv_loss, adv_images, only_inputs=True)[0].sign()
    perturbed = (adv_images + epsilon * sign_grad).detach()

    for c, (mean, std) in enumerate(zip(IMAGE_MEAN, IMAGE_STD)):
        lo = (0.0 - mean) / std
        hi = (1.0 - mean) / std
        perturbed[:, c].clamp_(lo, hi)

    return perturbed


def train_one_epoch(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    criterion_adv: nn.Module,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    use_amp: bool,
    scaler: GradScaler,
    epsilon: float,
    adv_prob: float,
):
    model.train()
    total_loss = 0.0
    all_targets = []
    all_preds = []
    progress = tqdm(loader, leave=False)

    for images, targets in progress:
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if epsilon > 0.0 and random.random() < adv_prob:
            with torch.enable_grad():
                images = fgsm_perturbation(model, images, targets, criterion_adv, epsilon)

        optimizer.zero_grad(set_to_none=True)
        with autocast(device_type=device.type, enabled=use_amp):
            logits = model(images)
            loss = criterion(logits, targets)

        scaler.scale(loss).backward()
        scaler.step(optimizer)
        scaler.update()

        preds = logits.argmax(dim=1)
        total_loss += loss.item() * images.size(0)
        all_targets.extend(targets.detach().cpu().numpy())
        all_preds.extend(preds.detach().cpu().numpy())
        progress.set_postfix(loss=f"{loss.item():.4f}")

    loss_avg = total_loss / len(loader.dataset)
    acc = accuracy_score(all_targets, all_preds)
    macro_f1 = f1_score(all_targets, all_preds, average="macro")
    return loss_avg, acc, macro_f1


def predict_on_loader(
    model: nn.Module,
    loader: DataLoader,
    device: torch.device,
    use_amp: bool,
):
    model.eval()
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)

            preds = logits.argmax(dim=1)
            all_targets.extend(targets.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())

    return np.array(all_targets), np.array(all_preds)


def evaluate_on_loader(
    model: nn.Module,
    loader: DataLoader,
    criterion: nn.Module,
    device: torch.device,
    use_amp: bool,
):
    model.eval()
    total_loss = 0.0
    all_targets = []
    all_preds = []

    with torch.no_grad():
        for images, targets in loader:
            images = images.to(device, non_blocking=True)
            targets = targets.to(device, non_blocking=True)

            with autocast(device_type=device.type, enabled=use_amp):
                logits = model(images)
                loss = criterion(logits, targets)

            preds = logits.argmax(dim=1)
            total_loss += loss.item() * images.size(0)
            all_targets.extend(targets.detach().cpu().numpy())
            all_preds.extend(preds.detach().cpu().numpy())

    loss_avg = total_loss / len(loader.dataset)
    return loss_avg, np.array(all_targets), np.array(all_preds)


def evaluate_detailed(y_true, y_pred, class_names):
    accuracy = accuracy_score(y_true, y_pred)
    macro_f1 = f1_score(y_true, y_pred, average="macro")
    weighted_f1 = f1_score(y_true, y_pred, average="weighted")
    precision, recall, f1, support = precision_recall_fscore_support(
        y_true,
        y_pred,
        labels=np.arange(len(class_names)),
        average=None,
        zero_division=0,
    )

    metrics_df = pd.DataFrame(
        {
            "label": class_names,
            "precision": precision,
            "recall": recall,
            "f1_score": f1,
            "support": support,
        }
    )

    cm = confusion_matrix(y_true, y_pred, labels=np.arange(len(class_names)))
    cm_df = pd.DataFrame(cm, index=class_names, columns=class_names)
    report = classification_report(
        y_true,
        y_pred,
        target_names=class_names,
        zero_division=0,
    )
    return accuracy, macro_f1, weighted_f1, metrics_df, cm_df, report


def save_training_curves(
    history: dict[str, list[float]],
    acc_curve_path: Path,
    loss_curve_path: Path,
    title_prefix: str,
) -> None:
    if not history:
        return

    epochs = range(1, len(history["train_acc"]) + 1)

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, [a * 100 for a in history["train_acc"]], label="Train Acc")
    plt.plot(epochs, [a * 100 for a in history["val_acc"]], label="Val Acc")
    plt.xlabel("Epoch")
    plt.ylabel("Accuracy (%)")
    plt.title(f"{title_prefix} Accuracy Across Epochs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(acc_curve_path, dpi=150)
    plt.close()

    plt.figure(figsize=(8, 5))
    plt.plot(epochs, history["train_loss"], label="Train Loss")
    val_losses = history.get("val_loss", [])
    if val_losses:
        if len(val_losses) == len(history["train_loss"]):
            val_loss_epochs = epochs
        else:
            val_loss_epochs = range(
                len(history["train_loss"]) - len(val_losses) + 1,
                len(history["train_loss"]) + 1,
            )
        plt.plot(val_loss_epochs, val_losses, label="Val Loss")
    plt.xlabel("Epoch")
    plt.ylabel("Loss")
    plt.title(f"{title_prefix} Loss Across Epochs")
    plt.legend()
    plt.grid(True)
    plt.tight_layout()
    plt.savefig(loss_curve_path, dpi=150)
    plt.close()


def save_train_val_outputs(
    config: Config,
    summary_df: pd.DataFrame,
    metrics_df: pd.DataFrame,
    cm_df: pd.DataFrame,
    history: dict[str, list[float]],
    prediction_df: pd.DataFrame,
) -> None:
    config.save_dir.mkdir(parents=True, exist_ok=True)

    summary_path = config.save_dir / "train_val_summary.csv"
    metrics_path = config.save_dir / "train_val_per_label_metrics.csv"
    cm_path = config.save_dir / "train_val_confusion_matrix.csv"
    prediction_path = config.save_dir / "train_val_predictions.csv"
    figure_path = config.save_dir / "train_val_confusion_matrix.png"
    acc_curve_path = config.save_dir / "train_val_accuracy.png"
    loss_curve_path = config.save_dir / "train_val_loss.png"

    summary_df.to_csv(summary_path, index=False)
    metrics_df.to_csv(metrics_path, index=False)
    cm_df.to_csv(cm_path)
    prediction_df.to_csv(prediction_path, index=False)

    plt.figure(figsize=(10, 8))
    sns.heatmap(cm_df, annot=True, fmt="d", cmap="Blues")
    plt.title(
        "Confusion Matrix - EfficientNetB3 LastFastMetaKAN + RKAN + Linear FC "
        f"Train/Val Split (epsilon={config.epsilon})"
    )
    plt.ylabel("True label")
    plt.xlabel("Predicted label")
    plt.tight_layout()
    plt.savefig(figure_path, dpi=200)
    plt.close()

    save_training_curves(history, acc_curve_path, loss_curve_path, "Train/Val")

    print(f"Saved summary to: {summary_path}")
    print(f"Saved per-label metrics to: {metrics_path}")
    print(f"Saved confusion matrix to: {cm_path}")
    print(f"Saved predictions to: {prediction_path}")
    print(f"Saved confusion matrix figure to: {figure_path}")
    if history:
        print(f"Saved accuracy curve to: {acc_curve_path}")
        print(f"Saved loss curve to: {loss_curve_path}")


def load_checkpoint(path: Path, device: torch.device) -> dict:
    try:
        return torch.load(path, map_location=device, weights_only=False)
    except TypeError:
        return torch.load(path, map_location=device)


def save_checkpoint(checkpoint: dict, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = path.with_suffix(path.suffix + ".tmp")
    torch.save(checkpoint, tmp_path)
    os.replace(tmp_path, path)


def main(config: Config | None = None) -> None:
    config = config or Config()
    seed_everything(config.random_seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    use_amp = config.amp and device.type == "cuda"

    train_dataset, val_dataset, class_names, targets, train_idx, val_idx = (
        build_train_val_datasets(config)
    )
    config.save_dir.mkdir(parents=True, exist_ok=True)

    print(f"Device: {device}")
    print(f"Classes ({len(class_names)}): {class_names}")
    print(
        f"Total samples: {len(targets)} | Train: {len(train_idx)} | "
        f"Val: {len(val_idx)} | Val ratio: {config.val_size} | Epochs: {config.epochs}"
    )
    print(f"Epsilon: {config.epsilon} | Adv prob: {config.adv_prob}")
    print(
        f"DataLoader config: num_workers={config.num_workers}, "
        f"persistent_workers={config.persistent_workers}"
    )
    print(
        "Last-stage FastMetaKANConv features[7] + RKAN features[7] config: "
        f"grid_size={config.metaconv_grid_size}, "
        f"embedding_dim={config.metaconv_embedding_dim}, "
        f"hidden_dim={config.metaconv_hidden_dim}, "
        f"dropout={config.metaconv_dropout}, "
        f"pretrained={config.pretrained}, "
        f"rkan_reduce_ratio={config.rkan_reduce_ratio}, "
        f"rkan_zero_init_residual={config.rkan_zero_init_residual}"
    )
    print(f"Linear FC config: classifier_dropout={config.classifier_dropout}")

    train_loader, val_loader = build_split_loaders(
        train_dataset,
        val_dataset,
        train_idx,
        val_idx,
        config,
    )
    class_weights = compute_class_weights(targets[train_idx], len(class_names))

    model = build_model(num_labels=len(class_names), config=config).to(device)
    criterion = nn.CrossEntropyLoss(
        weight=class_weights.to(device),
        label_smoothing=config.label_smoothing,
    )
    criterion_adv = nn.CrossEntropyLoss()
    optimizer = build_optimizer(model, config)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer,
        T_max=max(config.epochs, 1),
    )
    scaler = GradScaler(device=device.type, enabled=use_amp)

    best_ckpt_path = (
        config.save_dir
        / "best_last_fastmetakan_rkan_linearfc_efficientnetb3_train_val.pt"
    )
    last_ckpt_path = (
        config.save_dir
        / "last_last_fastmetakan_rkan_linearfc_efficientnetb3_train_val.pt"
    )
    best_macro_f1 = -1.0
    history: dict[str, list[float]] = {
        "train_loss": [],
        "val_loss": [],
        "train_acc": [],
        "val_acc": [],
        "val_macro_f1": [],
    }
    start_epoch = 1

    if config.resume_path is not None:
        resume_path = config.resume_path
    elif last_ckpt_path.exists():
        resume_path = last_ckpt_path
    else:
        resume_path = best_ckpt_path

    if config.resume:
        if resume_path.exists():
            if config.resume_path is None and resume_path == best_ckpt_path:
                print(
                    "Last checkpoint not found; falling back to best checkpoint. "
                    "Optimizer and scheduler state may not be available."
                )

            checkpoint = load_checkpoint(resume_path, device)
            model.load_state_dict(checkpoint["model_state_dict"])
            start_epoch = int(checkpoint.get("epoch", 0)) + 1
            best_macro_f1 = float(
                checkpoint.get("best_macro_f1", checkpoint.get("val_macro_f1", -1.0))
            )
            history = checkpoint.get("history", history)
            history.setdefault("train_loss", [])
            history.setdefault("val_loss", [])
            history.setdefault("train_acc", [])
            history.setdefault("val_acc", [])
            history.setdefault("val_macro_f1", [])

            if "optimizer_state_dict" in checkpoint:
                optimizer.load_state_dict(checkpoint["optimizer_state_dict"])
            else:
                print(
                    "Resume checkpoint does not contain optimizer state; "
                    "continuing with a freshly initialized optimizer."
                )

            if "scheduler_state_dict" in checkpoint:
                scheduler.load_state_dict(checkpoint["scheduler_state_dict"])
            else:
                print(
                    "Resume checkpoint does not contain scheduler state; "
                    "continuing with a freshly initialized scheduler."
                )

            if "scaler_state_dict" in checkpoint:
                scaler.load_state_dict(checkpoint["scaler_state_dict"])

            print(
                f"Resuming from checkpoint: {resume_path} | "
                f"last finished epoch: {start_epoch - 1} | "
                f"next epoch: {start_epoch}/{config.epochs}"
            )
        elif config.resume_path is not None:
            print(f"Resume checkpoint not found, starting from scratch: {resume_path}")

    for epoch in range(start_epoch, config.epochs + 1):
        train_loss, train_acc, train_macro_f1 = train_one_epoch(
            model,
            train_loader,
            criterion,
            criterion_adv,
            optimizer,
            device,
            use_amp,
            scaler,
            epsilon=config.epsilon,
            adv_prob=config.adv_prob,
        )
        val_loss, y_val_true, y_val_pred = evaluate_on_loader(
            model,
            val_loader,
            criterion,
            device,
            use_amp,
        )
        val_acc = accuracy_score(y_val_true, y_val_pred)
        val_macro_f1 = f1_score(y_val_true, y_val_pred, average="macro")
        scheduler.step()

        history["train_loss"].append(train_loss)
        history["val_loss"].append(val_loss)
        history["train_acc"].append(train_acc)
        history["val_acc"].append(val_acc)
        history["val_macro_f1"].append(val_macro_f1)

        print(
            f"Epoch {epoch}/{config.epochs} - "
            f"train_loss: {train_loss:.4f} - "
            f"train_acc: {train_acc * 100:.2f}% - "
            f"train_macro_f1: {train_macro_f1:.4f} - "
            f"val_loss: {val_loss:.4f} - "
            f"val_acc: {val_acc * 100:.2f}% - "
            f"val_macro_f1: {val_macro_f1:.4f}"
        )

        is_best = val_macro_f1 > best_macro_f1
        if is_best:
            best_macro_f1 = val_macro_f1

        checkpoint_payload = {
            "epoch": epoch,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "scaler_state_dict": scaler.state_dict(),
            "best_macro_f1": float(best_macro_f1),
            "history": history,
            "train_loss": float(train_loss),
            "val_loss": float(val_loss),
            "train_acc": float(train_acc),
            "train_macro_f1": float(train_macro_f1),
            "val_acc": float(val_acc),
            "val_macro_f1": float(val_macro_f1),
            "train_size": int(len(train_idx)),
            "val_size": int(len(val_idx)),
            "class_names": class_names,
            "epsilon": config.epsilon,
            "val_size_ratio": config.val_size,
            "last_conv_metafastkan_config": {
                "grid_size": config.metaconv_grid_size,
                "embedding_dim": config.metaconv_embedding_dim,
                "hidden_dim": config.metaconv_hidden_dim,
                "dropout": config.metaconv_dropout,
                "dropout_hyper": config.metaconv_dropout_hyper,
                "grid_range": list(config.metaconv_grid_range),
                "hypernet_lr": config.metaconv_lr_h,
                "embedding_lr": config.metaconv_lr_e,
                "pretrained": config.pretrained,
            },
            "last_stage_rkan_config": {
                "in_channels": 232,
                "out_channels": 384,
                "stride": 1,
                "reduce_ratio": config.rkan_reduce_ratio,
                "zero_init_residual": config.rkan_zero_init_residual,
            },
            "fc_linear_config": {
                "classifier_dropout": config.classifier_dropout,
            },
        }

        if is_best:
            save_checkpoint(checkpoint_payload, best_ckpt_path)
            print(f"--> Saved best checkpoint to: {best_ckpt_path}")

        save_checkpoint(checkpoint_payload, last_ckpt_path)
        print(f"--> Saved last checkpoint to: {last_ckpt_path}")

    checkpoint = load_checkpoint(best_ckpt_path, device)
    model.load_state_dict(checkpoint["model_state_dict"])
    val_loss, y_true, y_pred = evaluate_on_loader(
        model,
        val_loader,
        criterion,
        device,
        use_amp,
    )
    accuracy, macro_f1, weighted_f1, metrics_df, cm_df, report = evaluate_detailed(
        y_true,
        y_pred,
        class_names,
    )

    summary_df = pd.DataFrame(
        [
            {
                "best_epoch": int(checkpoint["epoch"]),
                "train_size": int(len(train_idx)),
                "val_size": int(len(val_idx)),
                "val_ratio": float(config.val_size),
                "val_loss": float(val_loss),
                "accuracy": float(accuracy),
                "macro_f1": float(macro_f1),
                "weighted_f1": float(weighted_f1),
            }
        ]
    )
    prediction_df = pd.DataFrame(
        {
            "sample_index": val_idx,
            "true_index": y_true,
            "pred_index": y_pred,
            "true_label": [class_names[idx] for idx in y_true],
            "pred_label": [class_names[idx] for idx in y_pred],
        }
    )

    print("\nTrain/validation split evaluation summary:\n")
    print(summary_df.round(4).to_string(index=False))
    print(f"\nValidation Loss: {val_loss:.4f}")
    print(f"\nValidation Accuracy: {accuracy * 100:.2f}%")
    print(f"Validation Macro-F1: {macro_f1:.4f}")
    print(f"Validation Weighted-F1: {weighted_f1:.4f}")
    print("\nClassification report:\n")
    print(report)
    print("\nPer-label metrics:\n")
    print(metrics_df.round(4).to_string(index=False))

    save_train_val_outputs(
        config,
        summary_df,
        metrics_df,
        cm_df,
        history,
        prediction_df,
    )

    del train_loader, val_loader, model, optimizer, scheduler, scaler, criterion, criterion_adv
    gc.collect()
    if device.type == "cuda":
        torch.cuda.empty_cache()


if __name__ == "__main__":
    main()
