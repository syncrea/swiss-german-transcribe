"""One Markdown page with everything measured on a model, next to the unchanged base model.

    uv run python -m sgt.report runs/<name>/final

Reads what scripts/finish.sh wrote: `results.json` (GPU) and `llamacpp.jsonl` (processor), and the transcripts.
"""

import json
import sys
from pathlib import Path

from sgt.pack import read_list

BASELINE = Path("runs/base")


def table(head: list[str], rows: list[list]) -> str:
    """A Markdown table."""
    lines = [head, ["---"] * len(head), *rows]
    return "\n".join("| " + " | ".join(str(cell) for cell in line) + " |" for line in lines)


def change(before: float, after: float) -> str:
    """The difference in points, with its sign."""
    return f"{after - before:+.2f}"


def report(folder: Path) -> str:
    """The page's text."""
    base, new = (json.loads((f / "results.json").read_text()) for f in (BASELINE, folder))

    def line(name: str) -> list:
        before, after = base[name], new[name]
        rates = before["error_rate"], after["error_rate"]
        return [name, before["metric"], *rates, change(*rates), after["empty"], after["unfinished"]]

    head = ["Set", "Metric", "Base", "This model", "Change", "Empty", "Never ended"]
    parts = [f"# Results of `{folder}`", "## Swiss German"]
    parts.append(table(head, [line(name) for name in new if name.startswith("asgdts")]))
    before, after = base["asgdts-5238"]["regions"], new["asgdts-5238"]["regions"]
    order = sorted(after, key=after.get)
    parts += [
        "## By region (5,238 clips)",
        table(
            ["Region", "Base", "This model", "Change"],
            [[r, before[r], after[r], change(before[r], after[r])] for r in order],
        ),
    ]
    parts += ["## Other languages (FLEURS, 100 clips each)"]
    parts.append(table(head, [line(name) for name in new if name.startswith("fleurs")]))
    runs = [json.loads(text) for text in (folder / "llamacpp.jsonl").read_text().splitlines()]
    parts += [
        "## llama.cpp on the processor, 4 threads",
        table(
            ["Quantization", "Clips", "WER", "Times real time", "Peak memory (MB)"],
            [
                [r["quantization"], r["clips"], r["wer"], r["times_real_time"], r["peak_memory_mb"]]
                for r in runs
            ],
        ),
    ]
    old = {row["id"]: row["hypothesis"] for row in read_list(BASELINE / "asgdts-34.jsonl")}
    parts.append("## The 34 clips")
    for row in sorted(read_list(folder / "asgdts-34.jsonl"), key=lambda r: r["region"]):
        parts.append(
            f"**{row['region']}** {row['text']}\n- base: {old[row['id']]}\n- this model: {row['hypothesis']}"
        )
    return "\n\n".join(parts) + "\n"


if __name__ == "__main__":
    target = Path(sys.argv[1])
    (target / "report.md").write_text(report(target), encoding="utf-8")
    print(target / "report.md")
