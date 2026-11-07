"""Single entrypoint for the whole pipeline.

    uv run intent-router all            # every stage, in order
    uv run intent-router <stage> [...]  # one stage

GPU stages (llm, train-*, learning-curve) honour an optional GPU_LOCK_CMD prefix when run via `all`;
on the author's shared laptop each was wrapped in `python D:/ml-portfolio/gpu_lock.py --who intent -- ...`.
"""

from __future__ import annotations

import argparse
import os
import shlex
import subprocess
import sys

os.environ.setdefault("OMP_NUM_THREADS", "4")
os.environ.setdefault("MKL_NUM_THREADS", "4")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

# Order matters: later stages read the reports / checkpoints written by earlier ones.
STAGES = [
    "data",
    "baseline",
    "llm",
    "train-full-distilroberta",
    "train-lora-distilroberta",
    "train-lora-roberta-large",
    "select",
    "learning-curve",
    "learning-curve-baseline",
    "calibrate",
    "export",
    "register",
    "summary",
    "figures",
]
GPU_STAGES = {
    "llm",
    "train-full-distilroberta",
    "train-lora-distilroberta",
    "train-lora-roberta-large",
    "learning-curve",
}


def run_stage(stage: str, args: argparse.Namespace) -> None:
    if stage == "data":
        from intent_router.data import prepare

        print(prepare())
    elif stage == "baseline":
        from intent_router.baseline import run

        run()
    elif stage == "llm":
        from intent_router.llm_zeroshot import run

        run(max_test=args.llm_max_test)
    elif stage.startswith("train-"):
        from intent_router.train_encoder import PRESETS, train

        train(PRESETS[stage.removeprefix("train-")])
    elif stage == "select":
        from intent_router.selection import select_best

        select_best()
    elif stage == "learning-curve":
        from intent_router.learning_curve import run_encoder

        run_encoder()
    elif stage == "learning-curve-baseline":
        from intent_router.learning_curve import run_baseline_and_merge

        run_baseline_and_merge()
    elif stage == "calibrate":
        from intent_router.routing import run

        run()
    elif stage == "export":
        from intent_router.optimize import run

        run()
    elif stage == "register":
        from intent_router.registry import run

        run()
    elif stage == "summary":
        from intent_router.summary import run

        run()
    elif stage == "figures":
        from intent_router.figures import run

        run()
    else:
        raise SystemExit(f"unknown stage {stage}; choose from {STAGES} or 'all'")


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="intent-router")
    ap.add_argument("stage", choices=[*STAGES, "all"])
    ap.add_argument(
        "--llm-max-test",
        type=int,
        default=None,
        help="score a fixed stratified test sample of this size instead of all 3,080 rows",
    )
    args = ap.parse_args(argv)
    if args.stage != "all":
        run_stage(args.stage, args)
        return
    lock = shlex.split(os.environ.get("GPU_LOCK_CMD", ""))
    for stage in STAGES:
        print(f"\n===== stage: {stage} =====", flush=True)
        cmd = [sys.executable, "-m", "intent_router.pipeline", stage]
        if args.llm_max_test and stage == "llm":
            cmd += ["--llm-max-test", str(args.llm_max_test)]
        if stage in GPU_STAGES:
            cmd = lock + cmd
        subprocess.run(cmd, check=True)


if __name__ == "__main__":
    main()
