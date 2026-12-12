"""uv run --locked python -m lightnest --help"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
import sys


def main():
    parser = argparse.ArgumentParser(description="Complete ELF research and local model tools")
    commands = parser.add_subparsers(dest="action", required=True)
    commands.add_parser("targets")
    for action in ("create", "explain", "edit"):
        p = commands.add_parser(action, help="natural language ELF " + action)
        if action in ("explain", "edit"): p.add_argument("image", type=Path)
        if action in ("create", "edit"):
            p.add_argument("instruction"); p.add_argument("-o", "--output", type=Path)
        p.add_argument("--model", default="qwen3:8b", help="local Ollama model")
    p = commands.add_parser("decode"); p.add_argument("--architecture", required=True); p.add_argument("--hex", required=True)
    p = commands.add_parser("assemble"); p.add_argument("--architecture", required=True)
    p = commands.add_parser("inspect"); p.add_argument("image", type=Path)
    p = commands.add_parser("act"); p.add_argument("--request", type=Path, required=True); p.add_argument("--workdir", required=True)
    p.add_argument("--generator"); p.add_argument("--policy"); p.add_argument("--any2any"); p.add_argument("--image", type=Path); p.add_argument("--output", type=Path, required=True)
    p = commands.add_parser("self-check"); p.add_argument("--root", type=Path, required=True); p.add_argument("--structure-checkpoint"); p.add_argument("--any2any-checkpoint")
    p = commands.add_parser("ask"); p.add_argument("--root", type=Path, required=True); p.add_argument("--path", required=True); p.add_argument("--question", required=True)
    p = commands.add_parser("prepare"); p.add_argument("--out", required=True); p.add_argument("--per-program", type=int, default=128)
    for action in ("train-policy", "train-generator"):
        p = commands.add_parser(action); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=104729)
        if action == "train-policy":
            p.add_argument("--warmup-steps", type=int, default=2048); p.add_argument("--full-steps", type=int, default=512)
        else:
            p.add_argument("--steps", type=int, default=1536)
            p.add_argument("--device", choices=("cuda", "cpu"), default="cuda")
    for action in ("refine-policy", "refine-generator"):
        p = commands.add_parser(action); p.add_argument("--out", required=True); p.add_argument("--parent", required=True)
        p.add_argument("--seed", type=int, default=104730)
        if action == "refine-policy":
            p.add_argument("--header-steps", type=int, default=4096); p.add_argument("--full-steps", type=int, default=128)
        else: p.add_argument("--steps", type=int, default=512)
    p = commands.add_parser("train-feedback"); p.add_argument("--out", required=True); p.add_argument("--parent", required=True)
    p.add_argument("--seed", type=int, default=104732); p.add_argument("--steps", type=int, default=128)
    p = commands.add_parser("train-any2any"); p.add_argument("--out", required=True); p.add_argument("--seed", type=int, default=104734); p.add_argument("--steps", type=int, default=256)
    for action in ("generate", "repair"):
        p = commands.add_parser(action); p.add_argument("--checkpoint", required=True); p.add_argument("--request", type=Path, required=True)
        p.add_argument("--output", type=Path, required=True); p.add_argument("--workdir", required=True)
        if action == "repair": p.add_argument("image", type=Path)
    p = commands.add_parser("freeze"); p.add_argument("--out", required=True); p.add_argument("--name", required=True)
    p.add_argument("--policy", required=True); p.add_argument("--generator", required=True)
    p.add_argument("--per-program", type=int, default=32); p.add_argument("--generation-count", type=int, default=32)
    p = commands.add_parser("evaluate"); p.add_argument("--out", required=True); p.add_argument("--name", required=True)
    p.add_argument("--kind", choices=("policy", "generation"), required=True); p.add_argument("--mode", choices=("routed", "compressed", "dense"), default="routed")
    p.add_argument("--fixed-depth", type=int)
    args = parser.parse_args()

    if args.action in ("create", "explain", "edit"):
        from .runtime import natural
        try:
            if args.action == "create": result = natural.create(args.instruction, args.output or Path("generated.elf"), model=args.model)
            elif args.action == "explain": result = natural.explain(args.image, model=args.model)
            else: result = natural.edit(args.image, args.instruction, args.output or args.image.with_name(args.image.name + ".edited"), model=args.model)
        except (ValueError, KeyError, TypeError, OSError, RuntimeError) as error:
            parser.exit(1, f"{args.action}: {error}\n")
        if args.action == "explain":
            print(result["explanation"])
            print("\n[静态分析：未运行文件；模型的推测需要进一步验证。]")
        else:
            print(f"已写入：{result['artifact']['path']}")
            print("已检查 ELF 结构；程序行为尚未验证。")
        return

    if args.action not in ("inspect", "targets", "decode", "assemble"):
        import torch
        torch.set_num_threads(1)

    if args.action == "targets":
        from .runtime.isa import llvm_targets
        result = llvm_targets()
    elif args.action == "decode":
        from dataclasses import asdict
        from .runtime.isa import decode
        result = [{k: v.hex() if isinstance(v, bytes) else v for k, v in asdict(i).items()} for i in decode(args.architecture, bytes.fromhex(args.hex))]
    elif args.action == "assemble":
        from .runtime.isa import assemble
        result = {"hex": assemble(args.architecture, sys.stdin.read()).hex()}
    elif args.action == "inspect":
        from .runtime.artifact import inspect_elf
        result = inspect_elf(args.image.read_bytes())
    elif args.action == "act":
        from .self_hosting.unified import RGBArtifactAgent
        request = json.loads(args.request.read_text())
        agent = RGBArtifactAgent(policy_checkpoint=args.policy, generator_checkpoint=args.generator,
                                 any2any_checkpoint=args.any2any, workdir=args.workdir)
        if set(request) != {"mode", "spec"}:
            raise ValueError("act requires {mode: generate|repair|understand|copy_paste, spec: ...}")
        spec = request["spec"]
        if request["mode"] == "generate":
            result = agent.generate(spec, output=args.output)
        elif request["mode"] == "repair":
            from .rl.iterate import Example
            from .runtime.execute import Case
            if not args.image: raise ValueError("repair mode requires --image")
            examples = [Example(Case.parse(v["input"]), v["expected"]) for v in spec["examples"]]
            result = agent.repair(args.image.read_bytes(), spec["command"], examples, output=args.output)
        elif request["mode"] in {"understand", "copy_paste"}:
            from .architecture.any2any import ArtifactRequest
            from .runtime.artifact import digest
            if not args.image or not args.any2any:
                raise ValueError("Any2Any modes require --image and --any2any")
            raw=args.image.read_bytes(); artifact_request=ArtifactRequest(spec["kind"], spec["operation"], spec.get("specification", ""))
            result=(agent.understand(raw, artifact_request) if request["mode"] == "understand"
                    else agent.copy_paste(raw, artifact_request, digest(raw), output=args.output, apply=True))
        else: raise ValueError("unknown act mode")
    elif args.action == "self-check":
        from .self_hosting.unified import RGBArtifactAgent
        result = RGBArtifactAgent(workdir="/tmp/lightnest-self-check").inspect_project(args.root, args.structure_checkpoint, args.any2any_checkpoint)
    elif args.action == "ask":
        import asyncio
        from .self_hosting.semantic_loop import SemanticLoop
        result = asyncio.run(SemanticLoop().ask(args.root, args.path, args.question))
    elif args.action == "prepare":
        from .training.corpus import prepare
        prepare(args.out, per_program=args.per_program); return
    elif args.action == "train-policy":
        from .training.training import train_policy
        train_policy(args.out, args.seed, warmup_steps=args.warmup_steps, full_steps=args.full_steps); return
    elif args.action == "train-generator":
        from .training.training import train_generator
        train_generator(args.out, args.seed, steps=args.steps, device=args.device); return
    elif args.action == "refine-policy":
        from .training.refine import refine_policy
        refine_policy(args.out, args.parent, args.seed, header_steps=args.header_steps, full_steps=args.full_steps); return
    elif args.action == "refine-generator":
        from .training.refine_generation import refine_generator
        refine_generator(args.out, args.parent, args.seed, steps=args.steps); return
    elif args.action == "train-feedback":
        from .rl.rl import train_feedback
        train_feedback(args.out, args.parent, args.seed, steps=args.steps); return
    elif args.action == "train-any2any":
        from .training.any2any_train import train_any2any
        train_any2any(args.out, seed=args.seed, steps=args.steps); return
    elif args.action == "freeze":
        from .training.evaluation import freeze
        result = {"folder": str(freeze(args.out, args.name, args.policy, args.generator, per_program=args.per_program, generation_count=args.generation_count))}
    elif args.action == "evaluate":
        from .training.evaluation import evaluate_policy, evaluate_generation
        result = evaluate_generation(args.out, args.name) if args.kind == "generation" else evaluate_policy(args.out, args.name, mode=args.mode, fixed_depth=args.fixed_depth)
    else:
        from .runtime.artifact import inspect_elf, write_image
        from .runtime.execute import Case, ExecutableRunner
        from .training.corpus import external
        from .training.training import load_generator, load_policy
        workdir = external(args.workdir); workdir.mkdir(parents=True, exist_ok=False)
        output = external(args.output); runner = ExecutableRunner(workdir / "execution", cache=False)
        request = json.loads(args.request.read_text())
        if args.action == "generate":
            model, _ = load_generator(args.checkpoint); result = model.generate(request); raw = result.pop("bytes")
            if not result["stop"]: raise ValueError("learned decoder did not stop; output not published")
            inspect_elf(raw); actual = runner.run(raw, Case())
            if not (actual["status"] == "ok" and actual["returncode"] == request.get("exit", 0)
                    and actual["stdout"] == request.get("stdout", "") and actual["stderr"] == ""):
                raise ValueError("generated image failed requested behavior; output not published")
            result["execution"] = actual
        else:
            if set(request) != {"command", "examples"}: raise ValueError("repair request requires command and visible examples only")
            from .rl.iterate import Example, RGBEditor
            examples = []
            for value in request["examples"]:
                if set(value) != {"input", "expected"}: raise ValueError("example requires input and expected observable output")
                examples.append(Example(Case.parse(value["input"]), value["expected"]))
            model, _ = load_policy(args.checkpoint)
            result = RGBEditor(model, runner).repair(args.image.read_bytes(), request["command"], examples)
            raw = result.pop("bytes")
            if not result["stop"]: raise ValueError("repair abstained; output not published")
        result["artifact"] = write_image(output, raw)
        (workdir / "receipt.json").write_text(json.dumps(result, indent=2) + "\n")
    print(json.dumps(result, indent=2, ensure_ascii=False))


if __name__ == "__main__": main()
