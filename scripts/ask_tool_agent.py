"""Single-image inference with a frozen V3 H3 draft and a two-action GRPO adapter."""
import argparse
from pathlib import Path
import sys

from chartqa.data.chart_records import PROMPT
from chartqa.infrastructure.artifacts import read_json, require, sha, write_json
from chartqa.infrastructure.runtime import ROOT, directory, environment, launch, resolve
from chartqa.models.registry import adapter_path
from chartqa.tools.router import parsed


def ask(dest):
    import torch
    from chartqa.inference import create
    from chartqa.training.grpo.tool_policy import Policy, canonical, eligible, observe, prompt
    from chartqa.tools.adaptive import route
    cfg = read_json(dest / "config.json")
    exp = cfg["experiment"]
    question = exp["question"]
    agent = Path(exp["policy"])
    question_for_policy = canonical(question) if read_json(agent / "config.json")["experiment"]["neutral"] else question
    adapter = agent / "checkpoint-50"
    require(sha(adapter / "adapter_model.safetensors") == read_json(agent / "training.json")["adapter"], "policy drift")
    image = Path(exp["image"])
    require(sha(image) == exp["image_sha256"], "image changed")
    row = dict(images=[str(image)], messages=[dict(role="user", content=f"<image>\n{question}\n{PROMPT}")])
    draft = create(cfg).generate([row], adapter_path(cfg, "H3"))[0]["completion"]
    result = dict(draft=draft, called=False, accepted=False, decision=route(draft, question))
    final = draft
    if eligible(draft) and (not exp["guard"] or result["decision"] == "calculate"):
        policy = Policy(cfg["model"]["base"], adapter, False)
        with torch.no_grad():
            p = policy.logp([prompt(question_for_policy, draft)]).exp()[0, 1].item()
            result["call_prob"] = p
            if p >= .5:
                obs, candidate = observe(question_for_policy, draft)
                p2 = policy.logp([prompt(question_for_policy, draft, obs)]).exp()[0, 1].item()
                result.update(called=True, observation=obs, accept_prob=p2, accepted=p2 >= .5)
                if p2 >= .5:
                    final = candidate
    result["answer"] = parsed(final)["answer"]
    write_json(dest / "answer.json", result)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("image", type=Path)
    parser.add_argument("question")
    parser.add_argument("--policy", type=Path, required=True, help="verified training run directory")
    parser.add_argument("--unguarded", action="store_true")
    args = parser.parse_args()
    require(read_json(args.policy / "result.json")["exit_code"] == 0, "incomplete policy")
    require(0 < len(args.question) <= 1200 and "<|" not in args.question and "<image>" not in args.question,
            "invalid question")
    cfg = resolve("configs/experiments/reproduced.yaml")
    cfg["experiment"].update(image=str(args.image.resolve()), question=args.question, guard=not args.unguarded,
                             policy=str(args.policy.resolve()), image_sha256=sha(args.image))
    dest = directory("ask_agent")
    env = environment(cfg["model"])
    env["SWIFT_MEDIA_ALLOWED_DIRS"] = str(args.image.resolve().parent)
    try:
        launch(cfg, [sys.executable, str(Path(__file__).resolve()), "--worker", str(dest)], ROOT, env, dest)
    finally:
        if (dest / "answer.json").exists():
            print((dest / "answer.json").read_text())


if __name__ == "__main__":
    ask(Path(sys.argv[2])) if sys.argv[1:2] == ["--worker"] else main()
