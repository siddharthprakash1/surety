"""H3 report for one supervisor run, with another run on the same rows for comparison.

    uv run python scripts/h3_report.py --h3 runs/h3_groq_120b.jsonl --baseline artifacts/m1/h3_0.1b.jsonl \
        --out results/m1/h3_groq_120b.md
"""
import argparse
import json
from pathlib import Path

from surety.eval.analyze import h3_fallback, h3_table, load_collection

SETUP = ("model", "reasoning", "params", "json_mode", "max_tokens", "eps")


def section(title: str, rows: list[dict]) -> str:
    setup = {k: v for k in SETUP if (v := rows[0].get(k)) is not None} if rows else {}
    return (f"## {title}\n\nsetup: {json.dumps(setup) if setup else 'not recorded in the rows'}\n\n"
            f"{h3_table(rows)}\n{h3_fallback(rows)}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--h3", type=Path, required=True)
    ap.add_argument("--baseline", type=Path, help="another H3 run, restricted to this run's ids")
    ap.add_argument("--out", type=Path, required=True)
    a = ap.parse_args()
    rows = load_collection(a.h3)
    parts = [f"# H3: {a.h3.stem}", section(a.h3.name, rows)]
    if a.baseline:
        ids = {r["id"] for r in rows}
        parts.append(section(f"{a.baseline.name} on the same ids", [r for r in load_collection(a.baseline) if r["id"] in ids]))
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text("\n\n".join(parts) + "\n", encoding="utf-8")
    print(f"wrote {a.out}")


if __name__ == "__main__":
    main()
