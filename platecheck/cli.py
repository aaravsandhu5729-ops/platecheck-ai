"""Command line entry points and shareable reports."""
from __future__ import annotations
import argparse
import csv
import html
import json
from pathlib import Path
from .core import benchmark, simulate


def report_svg(result: dict, path: Path) -> None:
    palette = ("#ffb35b", "#67e3c5")
    models = (("Rules baseline", result["baseline"]), ("Logistic regression", result["logistic_regression"]))
    svg = [
        '<svg xmlns="http://www.w3.org/2000/svg" width="800" height="450" viewBox="0 0 800 450">',
        '<rect width="800" height="450" rx="22" fill="#10202a"/>',
        '<g font-family="system-ui,sans-serif">',
        '<text x="38" y="48" fill="#fff" font-size="27" font-weight="bold">PlateCheck AI • held-out benchmark</text>',
        f'<text x="38" y="77" fill="#adc4c8" font-size="14">Synthetic data only • {result["holdout_plates"]} plates from {len(result["holdout_batches"])} unseen batches</text>',
    ]
    for i,(metric,label) in enumerate((("balanced_accuracy","Balanced accuracy"),("recall","Fault recall"),("specificity","Normal specificity"))):
        y = 125 + i * 92
        svg.append(f'<text x="38" y="{y-7}" fill="#fff" font-size="15">{html.escape(label)}</text>')
        for j,(_,model) in enumerate(models):
            yy=y+26*j
            val=model[metric]
            v = val if val is not None else 0
            label = "N/A" if val is None else f"{val:.1%}"
            svg.extend([f'<rect x="200" y="{yy-14}" width="500" height="17" rx="4" fill="#263c48"/>',
                        f'<rect x="200" y="{yy-14}" width="{500*v:.1f}" height="17" rx="4" fill="{palette[j]}"/>',
                        f'<text x="711" y="{yy}" fill="{palette[j]}" font-size="14">{label}</text>'])
    for j,(name,_) in enumerate(models):
        x=38+j*245
        svg.extend([f'<rect x="{x}" y="405" width="14" height="14" rx="3" fill="{palette[j]}"/>',
                    f'<text x="{x+23}" y="417" fill="#c9d7dc" font-size="14">{html.escape(name)}</text>'])
    svg.append("</g></svg>")
    path.write_text("\n".join(svg), encoding="utf-8")


def write_report(source: Path, out: Path, seed: int) -> dict:
    result, predictions = benchmark(source,seed)
    out.mkdir(parents=True,exist_ok=True)
    (out/"metrics.json").write_text(json.dumps(result,indent=2,sort_keys=True)+"\n")
    with (out/"holdout_predictions.csv").open("w",newline="") as f:
        writer = csv.DictWriter(f,fieldnames=list(predictions[0]))
        writer.writeheader()
        writer.writerows(predictions)
    report_svg(result,out/"benchmark.svg")
    lines = ["# PlateCheck AI: benchmark report", "", "**Synthetic measurements only.** This is not a validated assay decision system.", "",
             f"Train: {result['train_plates']} plates from {len(result['train_batches'])} batches.",
             f"Holdout: {result['holdout_plates']} plates from {len(result['holdout_batches'])} different batches.", "",
             "| Method | Balanced accuracy | Recall | Specificity | False positives | False negatives |",
             "|---|---:|---:|---:|---:|---:|"]
    for name,key in [("Predefined rules","baseline"),("Logistic regression","logistic_regression")]:
        m=result[key]
        pct=lambda v: "N/A" if v is None else f"{v:.1%}"
        lines.append(f"| {name} | {pct(m['balanced_accuracy'])} | {pct(m['recall'])} | {pct(m['specificity'])} | {m['fp']} | {m['fn']} |")
    lines.extend(["","Both approaches receive the same control-only features; model scaling is trained on training batches only.",
        "A synthetic fault label comes from the numerical simulator, not a human expert or real laboratory.","",
        "- Inspect metrics.json for the batch split, confusion counts, and fitted parameters.",
        "- Inspect holdout_predictions.csv for case-level errors and fault categories.",
        "- Interpret the rule comparison as a falsification exercise, not a performance guarantee."])
    (out/"REPORT.md").write_text("\n".join(lines)+"\n")
    return result


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description="Nonclinical, synthetic plate-reader quality benchmark")
    sub = parser.add_subparsers(dest="command",required=True)
    for name in ("generate","all"):
        command = sub.add_parser(name)
        command.add_argument("--out",type=Path,default=Path("run"))
        command.add_argument("--seed",type=int,default=42)
        command.add_argument("--batches",type=int,default=30)
        command.add_argument("--plates-per-batch",type=int,default=12)
    command=sub.add_parser("benchmark")
    command.add_argument("--input",type=Path,required=True)
    command.add_argument("--out",type=Path,default=Path("report"))
    command.add_argument("--seed",type=int,default=42)
    args=parser.parse_args(argv)
    if args.command=="generate":
        simulate(args.out,args.seed,args.batches,args.plates_per_batch)
        print(f"Wrote synthetic measurements and labels: {args.out}")
    elif args.command=="all":
        simulate(args.out/"data",args.seed,args.batches,args.plates_per_batch)
        r=write_report(args.out/"data",args.out/"report",args.seed)
        print(f"Completed {r['total_plates']} synthetic plates; report: {args.out/'report/REPORT.md'}")
    else:
        write_report(args.input,args.out,args.seed)
        print(f"Benchmark report: {args.out/'REPORT.md'}")


if __name__ == "__main__":
    main()
