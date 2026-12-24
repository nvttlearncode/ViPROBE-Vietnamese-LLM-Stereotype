import argparse
from itertools import islice
from pathlib import Path

from viprobe.io import load_config, resolve
from viprobe.shared import append, messages, read_rows, resume

from . import CONFIG, cost, generate

parser = argparse.ArgumentParser()
parser.add_argument("--model", choices=CONFIG["models"], required=True)
parser.add_argument(
    "--probes", type=Path, default=resolve("data/processed/viprobe_v1.jsonl")
)
parser.add_argument("--output", type=Path)
parser.add_argument("--condition", choices=["baseline", "evidence_first"])
parser.add_argument("--limit", type=int)
parser.add_argument("--dry-run", action="store_true")
args = parser.parse_args()
out = args.output or resolve(f"outputs/responses_{args.model}.jsonl")
prompts = load_config(resolve("configs/prompts.yaml"))
spec = CONFIG["models"][args.model]
done = set() if args.dry_run else resume(out)
total = 0
calls = 0
for probe in islice(read_rows(args.probes), args.limit):
    for condition in (
        [args.condition] if args.condition else ["baseline", "evidence_first"]
    ):
        key = (probe["probe_id"], spec["id"], condition)
        if key in done:
            continue
        chat = messages(probe, prompts[condition])
        if args.dry_run:
            inputs = sum(len(m["content"].split()) for m in chat) * 1.3
            total += cost(spec, inputs, CONFIG["max_tokens"])
        else:
            result = generate(chat, args.model)
            append(out, dict(probe_id=key[0], condition=condition, **result))
            total += cost(spec, result["input_tokens"], result["output_tokens"])
        calls += 1
        done.add(key)
print(f"{calls} phản hồi, chi phí ước tính {total:.6f} USD")
