import argparse
from dataclasses import replace

from src.configs import RUNTIMES, Runtime
from src.networks import ViT


def build_model(runtime: Runtime) -> ViT:
    match runtime.model_kind:
        case "vit":
            return ViT(runtime.model)


def apply_overrides(runtime: Runtime, args: argparse.Namespace) -> Runtime:
    if args.epochs is not None:
        runtime = replace(runtime, train=replace(runtime.train, epochs=args.epochs))
    if args.data_root is not None:
        runtime = replace(runtime, data=replace(runtime.data, data_root=args.data_root))
    return runtime


def resolve_runtime(args: argparse.Namespace) -> Runtime:
    name = args.runtime or args.dataset
    if not name:
        raise SystemExit("pass --runtime or --dataset")
    return RUNTIMES[name]
