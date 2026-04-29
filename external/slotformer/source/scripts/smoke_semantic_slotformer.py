"""DDP smoke test for SemanticSlotFormer.

This intentionally avoids wandb, validation, videos, and checkpoint saving. It
only verifies that DDP workers can import modules, build the dataloaders/model,
load a checkpoint, and run one train step.
"""

import argparse
import importlib
import os
import sys

import torch

from nerv.training import BaseDataModule


def _load_weight(model, weight):
    if not weight:
        return
    print(f"[smoke] loading weight: {weight}", flush=True)
    ckp = torch.load(weight, map_location="cpu")
    state_dict = ckp["state_dict"] if "state_dict" in ckp else ckp
    model.load_state_dict(state_dict)


def main(args):
    print(f"[smoke] start local_rank={args.local_rank}", flush=True)
    task = importlib.import_module(f"slotformer.{args.task}")
    build_dataset = task.build_dataset
    build_model = task.build_model
    build_method = task.build_method

    if args.params.endswith(".py"):
        args.params = args.params[:-3]
    sys.path.append(os.path.dirname(args.params))
    params = importlib.import_module(os.path.basename(args.params))
    params = params.SlotFormerParams()
    params.ddp = args.ddp
    params.num_workers = args.num_workers
    params.san_check_val_step = 0

    if args.cudnn:
        torch.backends.cudnn.benchmark = True

    print("[smoke] building dataset", flush=True)
    datasets = build_dataset(params)
    train_set, val_set = datasets[0], datasets[1]
    collate_fn = datasets[2] if len(datasets) == 3 else None
    datamodule = BaseDataModule(
        params,
        train_set=train_set,
        val_set=val_set,
        use_ddp=params.ddp,
        collate_fn=collate_fn,
    )

    print("[smoke] building model", flush=True)
    model = build_model(params)
    _load_weight(model, args.weight)

    print("[smoke] building method / initializing DDP", flush=True)
    method = build_method(
        model=model,
        datamodule=datamodule,
        params=params,
        ckp_path=args.ckp_path,
        local_rank=args.local_rank,
        use_ddp=args.ddp,
        use_fp16=args.fp16,
    )

    print("[smoke] fetching one batch", flush=True)
    batch = next(iter(method.train_loader))
    batch = {k: v.to(method.device) for k, v in batch.items()}

    print("[smoke] running one train step", flush=True)
    method.train()
    out = method._training_step(batch)
    loss = out["loss"].detach().item()
    if method.use_ddp:
        torch.distributed.barrier()
    print(f"[smoke] success local_rank={args.local_rank} loss={loss:.6g}",
          flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--task", default="video_prediction")
    parser.add_argument("--params", required=True)
    parser.add_argument("--weight", default="")
    parser.add_argument("--ckp_path", required=True)
    parser.add_argument("--fp16", action="store_true")
    parser.add_argument("--ddp", action="store_true")
    parser.add_argument("--cudnn", action="store_true")
    parser.add_argument("--num_workers", type=int, default=0)
    parser.add_argument(
        "--local_rank", "--local-rank",
        dest="local_rank",
        type=int,
        default=int(os.environ.get("LOCAL_RANK", 0)),
    )
    main(parser.parse_args())
