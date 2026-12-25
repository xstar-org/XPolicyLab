"""Supervised LoRA for the released Ora BF16 direct-action checkpoint."""

import argparse
import json
import os
import random
from pathlib import Path

import h5py
import torch
import torch.distributed as dist
import torch.nn.functional as F

from .data import example
from .obs_adapter import Format


def adapt(model, rank):
    from peft import LoraConfig, get_peft_model

    cfg = LoraConfig(
        r=rank,
        lora_alpha=2 * rank,
        lora_dropout=0.0,
        bias="none",
        target_modules=r".*language_model\.layers\.\d+\.(?:self_attn\.(?:q_proj|k_proj|v_proj|o_proj)|linear_attn\.(?:in_proj_qkv|out_proj))",
    )
    return get_peft_model(model, cfg)


def loss_for(model, fmt, features, labels, device):
    inputs = {k: v.to(device) for k, v in features.items()}
    logits = model(**inputs, use_cache=False).logits
    scores = logits[..., fmt.start : fmt.start + fmt.size].float()
    return F.cross_entropy(scores.flatten(0, 1), labels.flatten().to(device))


def train(args):
    from transformers import Qwen3_5ForConditionalGeneration

    rank = int(os.environ.get("LOCAL_RANK", "0"))
    world = int(os.environ.get("WORLD_SIZE", "1"))
    torch.cuda.set_device(rank)
    if world > 1:
        dist.init_process_group(args.backend)
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed + rank)
    fmt = Format(args.base)
    records = [
        r
        for r in json.loads(args.index.read_text())
        if r["frames"] > fmt.steps * args.turns
    ]
    if not records:
        raise ValueError("No episode contains a complete training window")
    device = torch.device("cuda", rank)
    backbone = Qwen3_5ForConditionalGeneration.from_pretrained(
        args.base,
        dtype=torch.bfloat16,
        local_files_only=True,
        device_map={"": device},
        attn_implementation="sdpa",
    )
    backbone.gradient_checkpointing_enable(
        gradient_checkpointing_kwargs={"use_reentrant": False}
    )
    adapter = adapt(backbone, args.rank).train()
    model = (
        adapter
        if world == 1
        else torch.nn.parallel.DistributedDataParallel(adapter, device_ids=[rank])
    )
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    for step in range(args.steps):
        r = rng.choice(records)
        start = rng.randrange(r["frames"] - fmt.steps * args.turns)
        with h5py.File(r["file"], "r") as f:
            inputs, labels = example(fmt, f, start, args.turns)
        optimizer.zero_grad(set_to_none=True)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            loss = loss_for(model, fmt, inputs, labels, device)
        loss.backward()
        norm = torch.nn.utils.clip_grad_norm_(params, 1.0, error_if_nonfinite=True)
        optimizer.step()
        if rank == 0 and (step % 10 == 0 or step + 1 == args.steps):
            print(
                json.dumps(
                    {"step": step + 1, "loss": loss.item(), "grad_norm": norm.item()}
                ),
                flush=True,
            )
    if rank == 0:
        adapter.save_pretrained(args.output, save_embedding_layers=False)
        (args.output / "recipe.json").write_text(
            json.dumps(vars(args), default=str, indent=2)
        )
    if world > 1:
        dist.barrier()
        dist.destroy_process_group()


if __name__ == "__main__":
    p = argparse.ArgumentParser()
    for name in ["base", "index", "output"]:
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--backend", choices=["nccl", "gloo"], default="nccl")
    p.add_argument("--seed", type=int, default=1)
    p.add_argument("--rank", type=int, default=8)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--turns", type=int, default=3)
    p.add_argument("--steps", type=int, default=500)
    args = p.parse_args()
    if min(args.turns, args.rank, args.steps) <= 0 or args.lr <= 0:
        p.error("rank, learning rate, steps and turns must be positive")
    if args.output.exists() and any(args.output.iterdir()):
        p.error("select a new adapter output directory")
    args.base = args.base.resolve()
    train(args)
