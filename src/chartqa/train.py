import argparse
import json
import sys
from pathlib import Path

from chartqa.infrastructure.artifacts import require
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--config", type=Path, required=True)
    parser.add_argument("--execute", action="store_true")
    parser.add_argument("--resume", type=Path)
    parser.add_argument("--adapter", help="SFT adapter for GRPO")
    args = parser.parse_args()
    cfg = resolve(args.config)
    exp, ds, train = cfg["experiment"], cfg["dataset"], cfg["training"]
    kind = exp["training"]
    require(kind in {"sft", "grpo"}, "Unknown training stage")
    if args.adapter:
        require(kind == "grpo", "--adapter is for GRPO")
        exp["adapter"] = args.adapter if args.adapter in cfg["model"]["adapters"] else str(Path(args.adapter).resolve())
    if args.resume:
        for rank in range(exp["gpus"]):
            rng = "rng_state.pth" if exp["gpus"] == 1 else f"rng_state_{rank}.pth"
            require((args.resume / rng).is_file(), f"Missing RNG state for rank {rank}")
        for name in ("trainer_state.json", "optimizer.pt", "scheduler.pt", "adapter_model.safetensors"):
            require((args.resume / name).is_file(), "Incomplete checkpoint: " + name)
        train["swift"]["resume_from_checkpoint"] = str(args.resume.resolve())
    dest = directory(args.config.stem)
    cmd = [sys.executable, "-m", "torch.distributed.run", "--standalone", "--nproc_per_node", str(exp["gpus"]),
           "--module", f"chartqa.training.{kind}.worker"]
    cwd = ROOT / ds["root"]
    env = environment(cfg["model"])
    if kind == "sft":
        flags = dict(train["swift"], model=cfg["model"]["base"], dataset=str(cwd / ds["train"]),
                     val_dataset=str(cwd / ds["dev"]), output_dir=str(dest / "checkpoints"))
        require(flags["tuner_type"] == "lora" and not flags.get("merge_lora"), "Only adapter training supported")
        env.update(CHARTQA_STOP=str(exp.get("stop", train["stop"])), CHARTQA_LOSS=train["loss"],
                   CHARTQA_ROWS=json.dumps(ds["rows"]), CHARTQA_VISION=str(ds["vision"]),
                   CHARTQA_LENGTH=str(flags["max_length"]), SWIFT_MEDIA_ALLOWED_DIRS=str(cwd))
        if train.get("token_map"):
            env["CHARTQA_PHASE5_TOKEN_MAP"] = str(ROOT / train["token_map"])
        for key, value in flags.items():
            cmd.extend(["--" + key, str(value).lower() if isinstance(value, bool) else str(value)])
    else:
        cmd.extend([str(ROOT / ds["grpo_root"]), str(dest), exp["track"]])
        env["CHARTQA_CONFIG"] = str(dest / "config.json")
        cwd = ROOT
    if not args.execute:
        print(json.dumps(dict(config=cfg, command=cmd), indent=2))
        return
    launch(cfg, cmd, cwd, env, dest)


if __name__ == "__main__":
    main()
