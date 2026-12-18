"""Re-score saved LittleBit-Core-Bench reports (no model needed): CIs, strict scoring, paired comparisons.

Examples:
  python scripts/rescore.py benchmarks/results/v10_fp32.json --strict
  python scripts/rescore.py benchmarks/results/v10_fp32.json --compare benchmarks/results/v9_distill300m.json --strict
  python scripts/rescore.py benchmarks/results/*.json --table
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from src.bench_stats import format_ci, paired_compare, score_summary  # noqa: E402


def _load(p: Path) -> dict:
    return json.loads(p.read_text(encoding="utf-8"))


def _print_summary(label: str, s: dict) -> None:
    print(f"  [{s['scoring']:<7}] core {s['core_score']:5.1f} {format_ci(s['core_ci95'])}")
    for name, pv in s["pillars"].items():
        val = "  N/A" if pv["score"] is None else f"{pv['score']:5.1f} {format_ci(pv['ci95'])}"
        print(f"      {name:<18}: {val}")
    print(
        "      sub: "
        + ", ".join(f"{k}={v['acc']}% {format_ci(v['ci95'])}" for k, v in s["subcategories"].items())
    )


def _print_paired(c: dict) -> None:
    lo, hi = c["core_delta_ci95"]
    verdict = "SIGNIFICANT" if c["significant_at_0.05"] else "not significant"
    print(
        f"  [{c['scoring']:<7}] {c['cur_label']} vs {c['base_label']}: delta {c['core_delta']:+.1f} "
        f"[{lo:+.1f}, {hi:+.1f}], p={c['p_bootstrap']:.3f} -> {verdict}"
    )
    if c["low_overlap_warning"]:
        print(
            f"      WARNING: only {c['shared_items']}/{c['cur_items']} items shared "
            f"(pillars with none: {c['pillars_without_shared_items'] or 'none'})"
        )
    for name, pr in c["pillars"].items():
        if pr is None:
            print(f"      {name:<18}: N/A in one report")
        else:
            print(
                f"      {name:<18}: only-cur={pr['cur_only']:>3} only-base={pr['base_only']:>3} "
                f"McNemar p={pr['mcnemar_p']:.3f}"
            )


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("reports", type=Path, nargs="+")
    ap.add_argument("--compare", type=Path, default=None, help="Baseline report for a paired comparison")
    ap.add_argument("--strict", action="store_true")
    ap.add_argument("--n-boot", type=int, default=2000)
    ap.add_argument("--table", action="store_true", help="One-line-per-report markdown table")
    ap.add_argument("--out", type=Path, default=None, help="Write all summaries as JSON (source reports are never modified)")
    args = ap.parse_args()

    base = _load(args.compare) if args.compare else None
    out: list[dict] = []
    rows: list[str] = []
    for path in args.reports:
        rep = _load(path)
        if rep.get("is_dummy"):
            continue
        entry = {"file": str(path), "label": rep["label"], "default": score_summary(rep, n_boot=args.n_boot)}
        if args.strict:
            entry["strict"] = score_summary(rep, strict=True, n_boot=args.n_boot)
        if base is not None and path.resolve() != args.compare.resolve():
            entry["paired_default"] = paired_compare(rep, base, n_boot=args.n_boot)
            if args.strict:
                entry["paired_strict"] = paired_compare(rep, base, strict=True, n_boot=args.n_boot)
        out.append(entry)

        if args.table:
            d = entry["default"]
            st = entry.get("strict")
            strict_cell = f" | {st['core_score']:.1f} {format_ci(st['core_ci95'])}" if st else ""
            rows.append(f"| {rep['label']} | {rep['core_score']:.1f} | {d['core_score']:.1f} {format_ci(d['core_ci95'])}{strict_cell} |")
        else:
            print(f"\n=== {rep['label']} ({path.name}) — stored core {rep['core_score']} ===")
            _print_summary(rep["label"], entry["default"])
            if "strict" in entry:
                _print_summary(rep["label"], entry["strict"])
            if "paired_default" in entry:
                _print_paired(entry["paired_default"])
            if "paired_strict" in entry:
                _print_paired(entry["paired_strict"])

    if args.table:
        hdr = "| Model | Stored Core | Core (95% CI)" + (" | Strict Core (95% CI)" if args.strict else "") + " |"
        sep = "| :--- | :---: | :---:" + (" | :---:" if args.strict else "") + " |"
        print("\n".join([hdr, sep, *rows]))

    if args.out is not None:
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text(json.dumps(out, indent=2), encoding="utf-8")
        print(f"\nSaved re-score summaries to {args.out}")


if __name__ == "__main__":
    main()
