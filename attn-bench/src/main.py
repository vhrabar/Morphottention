#!/usr/bin/env python3

import argparse

import torch
from torch import nn

from src.configs import DATASETS, RUNTIMES
from src.data import get_loader
from src.utils import apply_overrides, build_model, build_optimizer, build_scheduler, resolve_runtime, train


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--epochs", type=int, default=None)
    parser.add_argument("--runtime", choices=sorted(RUNTIMES))
    parser.add_argument("--dataset", choices=DATASETS)
    parser.add_argument("--data-root", default=None, help="directory holding the datasets (default: ./data)")
    parser.add_argument("--attention", choices=("default", "morpho"), default=None, help="attention implementation")
    parser.add_argument(
        "--score", default=None, help="Morphottention score, e.g. shared or weighted_l1, implies --attention morpho"
    )
    parser.add_argument("--cube-m", type=int, default=None, help="Morphottention cube width per head, 1 to 128")
    parser.add_argument("--scale", type=float, default=None, help="Morphottention softmax scale")
    parser.add_argument(
        "--causal", action=argparse.BooleanOptionalAction, default=None, help="only attend to earlier tokens"
    )
    parser.add_argument(
        "--mask-diag",
        action=argparse.BooleanOptionalAction,
        default=None,
        help="keep tokens from attending to themselves",
    )
    args = parser.parse_args()

    runtime = apply_overrides(resolve_runtime(args), args)

    if torch.cuda.is_available():
        cuda_index = torch.cuda.current_device()
        device = torch.device("cuda", cuda_index)
        print("GPU available:")
        print(f"GPU: {torch.cuda.get_device_name(cuda_index)}")
        print(f"CC: {torch.cuda.get_device_capability(cuda_index)}")
        print(f"VRAM: {torch.cuda.get_device_properties(cuda_index).total_memory / 1024**3:.2f} GiB")
    else:
        print("GPU error!")
        exit(1)

    print(f"Attention: {runtime.model.attention}")
    model = build_model(runtime)
    model.to(device)

    train_loader, val_loader = (
        get_loader(runtime.data, "train", device),
        get_loader(runtime.data, "val", device),
    )
    optimizer = build_optimizer(model, runtime.optim)
    scheduler = build_scheduler(optimizer, runtime.train, len(train_loader))
    criterion = nn.CrossEntropyLoss(label_smoothing=runtime.optim.label_smoothing)
    scaler = torch.amp.GradScaler(device="cuda", enabled=True)

    train(runtime, model, train_loader, val_loader, optimizer, scheduler, scaler, criterion, device)


if __name__ == "__main__":
    main()
