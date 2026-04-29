#!/usr/bin/env python3
"""Merge results from parallel M5v2 workers into a single report."""

import argparse
import json
import numpy as np
from pathlib import Path

IMAGE_RES = 512


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--output_dir", required=True)
    args = p.parse_args()

    out = Path(args.output_dir)
    all_results = []
    for f in sorted(out.glob("worker*_results.json")):
        data = json.loads(f.read_text())
        all_results.extend(data)
        print(f"Loaded {len(data)} results from {f.name}")

    if not all_results:
        print("No results found!")
        return

    print(f"\nTotal: {len(all_results)} anchor-runs across "
          f"{len(set(r['sample'] for r in all_results))} videos")

    # Table
    print(f"\n{'Video':<12} {'Anch':>5} {'Nod':>4} {'Mov':>4} "
          f"{'L2@5':>7} {'Dir@5':>6} {'L2@10':>7} {'Dir@10':>6} {'Moved':>6}")
    print("-" * 75)
    for r in sorted(all_results, key=lambda x: (x["sample"], x["anchor"])):
        a5, a10 = r["agg_5"], r["agg_10"]
        print(f"{r['sample'][:12]:<12} {r['anchor']:>5} {r['nodes']:>4} "
              f"{r['moving_at_start']:>4} {a5['l2']:>7.4f} {a5['dir']*100:>5.0f}% "
              f"{a10['l2']:>7.4f} {a10['dir']*100:>5.0f}% "
              f"{'Y' if r['moved'] else 'N':>6}")

    # Per-anchor
    anchors = sorted(set(r["anchor"] for r in all_results))
    print("\nPer-anchor aggregate:")
    for anc in anchors:
        ar = [r for r in all_results if r["anchor"] == anc]
        l5 = [r["agg_5"]["l2"] for r in ar if r["agg_5"]["l2"] >= 0]
        d5 = [r["agg_5"]["dir"] for r in ar if r["agg_5"]["dir"] >= 0]
        l10 = [r["agg_10"]["l2"] for r in ar if r["agg_10"]["l2"] >= 0]
        d10 = [r["agg_10"]["dir"] for r in ar if r["agg_10"]["dir"] >= 0]
        nm = sum(1 for r in ar if r["moved"])
        print(f"  Anchor {anc}: @5 L2={np.mean(l5):.4f}({np.mean(l5)*IMAGE_RES:.0f}px) "
              f"dir={np.mean(d5)*100:.0f}% | "
              f"@10 L2={np.mean(l10):.4f}({np.mean(l10)*IMAGE_RES:.0f}px) "
              f"dir={np.mean(d10)*100:.0f}% | moved={nm}/{len(ar)}")

    # Per-step
    max_s = max(r["steps"] for r in all_results)
    print(f"\nPer-step error growth:")
    print(f"  {'Step':>4} {'L2':>8} {'px':>8} {'Dir%':>8}")
    for s in range(1, max_s + 1):
        l2s = [r["per_step"][str(s)]["l2"] for r in all_results
               if str(s) in r.get("per_step", {})]
        ds = [r["per_step"][str(s)]["dir"] for r in all_results
              if str(s) in r.get("per_step", {})]
        if l2s:
            print(f"  {s:>4} {np.mean(l2s):>8.4f} {np.mean(l2s)*IMAGE_RES:>7.1f} "
                  f"{np.mean(ds)*100:>7.1f}%")

    # Overall
    ns = sum(1 for r in all_results if not r["moved"])
    all_l5 = [r["agg_5"]["l2"] for r in all_results if r["agg_5"]["l2"] >= 0]
    all_d5 = [r["agg_5"]["dir"] for r in all_results if r["agg_5"]["dir"] >= 0]
    all_l10 = [r["agg_10"]["l2"] for r in all_results if r["agg_10"]["l2"] >= 0]
    all_d10 = [r["agg_10"]["dir"] for r in all_results if r["agg_10"]["dir"] >= 0]
    print(f"\nOVERALL ({len(all_results)} runs, {len(set(r['sample'] for r in all_results))} videos):")
    print(f"  @5  steps: L2={np.mean(all_l5):.4f} ({np.mean(all_l5)*IMAGE_RES:.1f}px)  "
          f"Dir={np.mean(all_d5)*100:.1f}%")
    print(f"  @10 steps: L2={np.mean(all_l10):.4f} ({np.mean(all_l10)*IMAGE_RES:.1f}px)  "
          f"Dir={np.mean(all_d10)*100:.1f}%")
    print(f"  Static rate: {ns}/{len(all_results)} ({ns/len(all_results)*100:.0f}%)")

    merged = {
        "num_videos": len(set(r["sample"] for r in all_results)),
        "num_runs": len(all_results),
        "overall_l2_5": float(np.mean(all_l5)),
        "overall_dir_5": float(np.mean(all_d5)),
        "overall_l2_10": float(np.mean(all_l10)),
        "overall_dir_10": float(np.mean(all_d10)),
        "static_rate": ns / len(all_results),
        "results": all_results,
    }
    mpath = out / "merged_summary.json"
    mpath.write_text(json.dumps(merged, indent=2, default=str))
    print(f"\nMerged summary: {mpath}")


if __name__ == "__main__":
    main()
