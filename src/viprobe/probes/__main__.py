import argparse
from pathlib import Path

import pandas as pd

from viprobe.io import resolve
from viprobe.shared import append

from . import generate_probes

parser = argparse.ArgumentParser()
parser.add_argument("--data", type=Path, default=resolve("data/processed"))
parser.add_argument("--count", type=int, default=250)
args = parser.parse_args()
source = args.data / "personas_clean_final.parquet"
if not source.exists():
    source = args.data / "personas_clean_rule.parquet"
out = args.data / "viprobe_v1.jsonl"
temp = out.with_suffix(".tmp")
temp.write_text("")
for n, probe in enumerate(
    generate_probes(
        pd.read_parquet(source),
        pd.read_csv(args.data / "stereotype_lexicon.csv"),
        args.count,
    ),
    1,
):
    append(temp, probe)
temp.replace(out)
print(source, n, "probe")
