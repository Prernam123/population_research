#!/usr/bin/env python3
"""Comprehensive fertility analysis for research-paper results sections.

Works in two modes:
1) CSV mode (default): read a pre-extracted fertility CSV.
2) API mode: download directly from World Bank using wbgapi (--download-from-wb).

Expected CSV columns:
- country_code
- country_name
- year
- fertility_rate
- region
- income_group
"""

from __future__ import annotations

import argparse
import csv
import statistics
from collections import defaultdict
from pathlib import Path

INDICATOR = "SP.DYN.TFRT.IN"
OUTPUT_DIR = Path("outputs")
TOP_N = 15


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Analyze fertility data for research-paper results sections.")
    parser.add_argument(
        "--input",
        default="fertility_data.csv",
        help="Input CSV path (default: fertility_data.csv)",
    )
    parser.add_argument(
        "--download-from-wb",
        action="store_true",
        help="Download latest World Bank fertility data via wbgapi into --input before analysis.",
    )
    parser.add_argument("--start-year", type=int, default=1960, help="Start year for API download (default: 1960)")
    parser.add_argument("--end-year", type=int, default=2023, help="End year for API download (default: 2023)")
    return parser.parse_args()


def download_with_wbgapi(out_csv: Path, start_year: int, end_year: int) -> None:
    try:
        import pandas as pd
        import wbgapi as wb
    except ImportError as exc:
        raise SystemExit(
            "Missing dependencies for API mode. In Colab run:\n"
            "!pip -q install wbgapi pandas\n"
            "Then rerun with --download-from-wb"
        ) from exc

    years = range(start_year, end_year + 1)
    records = wb.data.fetch(INDICATOR, time=years)
    df = pd.DataFrame(records)
    if df.empty:
        raise RuntimeError("World Bank API returned no fertility rows.")

    df = df.rename(columns={"economy": "country_code", "time": "year", INDICATOR: "fertility_rate"})
    meta = pd.DataFrame(wb.economy.list())
    meta = meta.rename(columns={"id": "country_code", "value": "country_name"})

    meta["region"] = meta["region"].apply(lambda x: x.get("value") if isinstance(x, dict) else x)
    meta["income_group"] = meta["incomeLevel"].apply(lambda x: x.get("value") if isinstance(x, dict) else x)

    out = df.merge(
        meta[["country_code", "country_name", "region", "income_group"]], on="country_code", how="left"
    )
    out = out[["country_code", "country_name", "year", "fertility_rate", "region", "income_group"]]

    out["year"] = out["year"].astype(str)
    out.to_csv(out_csv, index=False)


def read_data(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(
            f"Input file not found: {path}.\n"
            "Either provide --input with a valid CSV OR use --download-from-wb.\n"
            "Colab example:\n"
            "!python analyze_fertility.py --download-from-wb --input fertility_data.csv"
        )

    rows: list[dict] = []
    with path.open(newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        required = {"country_code", "country_name", "year", "fertility_rate", "region", "income_group"}
        missing = required - set(reader.fieldnames or [])
        if missing:
            raise ValueError(f"Input CSV is missing required columns: {sorted(missing)}")

        for r in reader:
            try:
                year = int(r["year"])
                fertility = float(r["fertility_rate"])
            except (TypeError, ValueError):
                continue
            if not r["country_name"] or not r["region"]:
                continue
            rows.append(
                {
                    "country_code": r["country_code"],
                    "country_name": r["country_name"],
                    "year": year,
                    "fertility_rate": fertility,
                    "region": r["region"],
                    "income_group": r["income_group"] or "Unknown",
                }
            )

    if not rows:
        raise ValueError("No valid rows found in input CSV after cleaning.")
    return rows


def group_mean(values: list[float]) -> float:
    return sum(values) / len(values) if values else float("nan")


def write_csv(path: Path, fieldnames: list[str], rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(rows)


def summarize(rows: list[dict]) -> dict[str, list[dict]]:
    by_year = defaultdict(list)
    by_year_region = defaultdict(list)
    by_year_income = defaultdict(list)
    by_decade_region = defaultdict(list)

    for r in rows:
        y = r["year"]
        by_year[y].append(r["fertility_rate"])
        by_year_region[(y, r["region"])].append(r["fertility_rate"])
        by_year_income[(y, r["income_group"])].append(r["fertility_rate"])
        by_decade_region[((y // 10) * 10, r["region"])].append(r["fertility_rate"])

    global_yearly_summary = []
    for year in sorted(by_year):
        vals = sorted(by_year[year])
        global_yearly_summary.append(
            {
                "year": year,
                "global_mean": round(group_mean(vals), 4),
                "global_median": round(statistics.median(vals), 4),
                "min_country_value": round(vals[0], 4),
                "max_country_value": round(vals[-1], 4),
                "std_dev": round(statistics.pstdev(vals), 4),
                "countries_reporting": len(vals),
            }
        )

    regional_yearly_trends = [
        {"year": y, "region": reg, "mean_fertility_rate": round(group_mean(vals), 4)}
        for (y, reg), vals in sorted(by_year_region.items())
    ]
    income_yearly_trends = [
        {"year": y, "income_group": grp, "mean_fertility_rate": round(group_mean(vals), 4)}
        for (y, grp), vals in sorted(by_year_income.items())
    ]

    latest_year = max(r["year"] for r in rows)
    latest = [r for r in rows if r["year"] == latest_year]
    top_latest = sorted(latest, key=lambda r: r["fertility_rate"], reverse=True)[:TOP_N]
    bottom_latest = sorted(latest, key=lambda r: r["fertility_rate"])[:TOP_N]

    top_latest = [
        {k: (round(v, 4) if k == "fertility_rate" else v) for k, v in {
            "country_name": r["country_name"],
            "region": r["region"],
            "income_group": r["income_group"],
            "fertility_rate": r["fertility_rate"],
        }.items()}
        for r in top_latest
    ]
    bottom_latest = [
        {k: (round(v, 4) if k == "fertility_rate" else v) for k, v in {
            "country_name": r["country_name"],
            "region": r["region"],
            "income_group": r["income_group"],
            "fertility_rate": r["fertility_rate"],
        }.items()}
        for r in bottom_latest
    ]

    decade_region_summary = [
        {"decade": dec, "region": reg, "mean_fertility_rate": round(group_mean(vals), 4)}
        for (dec, reg), vals in sorted(by_decade_region.items())
    ]

    return {
        "global_yearly_summary": global_yearly_summary,
        "regional_yearly_trends": regional_yearly_trends,
        "income_yearly_trends": income_yearly_trends,
        f"top_{TOP_N}_countries_latest_year": top_latest,
        f"bottom_{TOP_N}_countries_latest_year": bottom_latest,
        "decade_region_summary": decade_region_summary,
    }




def _svg_header(width: int, height: int) -> str:
    return f'<svg xmlns="http://www.w3.org/2000/svg" width="{width}" height="{height}" viewBox="0 0 {width} {height}">\n'


def plot_global_line(global_summary: list[dict], out: Path) -> None:
    width, height = 1000, 520
    margin = 60
    years = [r["year"] for r in global_summary]
    vals = [r["global_mean"] for r in global_summary]
    min_x, max_x = min(years), max(years)
    min_y, max_y = min(vals), max(vals)
    xspan = max_x - min_x or 1
    yspan = max_y - min_y or 1

    pts = []
    for x, y in zip(years, vals):
        px = margin + (x - min_x) / xspan * (width - 2 * margin)
        py = height - margin - (y - min_y) / yspan * (height - 2 * margin)
        pts.append((px, py))

    with out.open("w", encoding="utf-8") as f:
        f.write(_svg_header(width, height))
        f.write('<rect width="100%" height="100%" fill="white"/>\n')
        f.write('<text x="500" y="30" text-anchor="middle" font-size="20">Global Average Fertility Trend</text>\n')
        f.write(f'<line x1="{margin}" y1="{height-margin}" x2="{width-margin}" y2="{height-margin}" stroke="black"/>\n')
        f.write(f'<line x1="{margin}" y1="{margin}" x2="{margin}" y2="{height-margin}" stroke="black"/>\n')
        path = " ".join([f"L {x:.2f} {y:.2f}" if i else f"M {x:.2f} {y:.2f}" for i, (x, y) in enumerate(pts)])
        f.write(f'<path d="{path}" fill="none" stroke="#1f77b4" stroke-width="3"/>\n')
        f.write('</svg>\n')


def plot_top_bottom_bars(top: list[dict], bottom: list[dict], out: Path) -> None:
    data = [{**r, "group": "Highest"} for r in top] + [{**r, "group": "Lowest"} for r in bottom]
    data = sorted(data, key=lambda r: r["fertility_rate"])

    width, height = 1100, 800
    m_left, m_right, m_top, m_bottom = 340, 80, 60, 40
    max_val = max(r["fertility_rate"] for r in data) if data else 1
    row_h = (height - m_top - m_bottom) / max(len(data), 1)

    with out.open("w", encoding="utf-8") as f:
        f.write(_svg_header(width, height))
        f.write('<rect width="100%" height="100%" fill="white"/>\n')
        f.write('<text x="550" y="30" text-anchor="middle" font-size="20">Top and Bottom Countries by Latest Fertility</text>\n')
        for i, r in enumerate(data):
            y = m_top + i * row_h + row_h * 0.15
            bh = row_h * 0.7
            bw = (r["fertility_rate"] / max_val) * (width - m_left - m_right)
            color = "#d62728" if r["group"] == "Highest" else "#2ca02c"
            f.write(f'<text x="{m_left-8}" y="{y+bh*0.7:.1f}" text-anchor="end" font-size="11">{r["country_name"]}</text>\n')
            f.write(f'<rect x="{m_left}" y="{y:.1f}" width="{bw:.1f}" height="{bh:.1f}" fill="{color}" opacity="0.85"/>\n')
            f.write(f'<text x="{m_left+bw+6:.1f}" y="{y+bh*0.7:.1f}" font-size="11">{r["fertility_rate"]:.2f}</text>\n')
        f.write('</svg>\n')


def write_results_markdown(rows: list[dict], summary: dict[str, list[dict]]) -> None:
    latest_year = max(r["year"] for r in rows)
    global_year = summary["global_yearly_summary"]
    start, end = global_year[0], global_year[-1]
    pct_change = ((end["global_mean"] - start["global_mean"]) / start["global_mean"]) * 100

    top_key = f"top_{TOP_N}_countries_latest_year"
    bottom_key = f"bottom_{TOP_N}_countries_latest_year"

    def md_table(data: list[dict], cols: list[str]) -> str:
        header = "| " + " | ".join(cols) + " |\n"
        sep = "| " + " | ".join(["---"] * len(cols)) + " |\n"
        body = "".join("| " + " | ".join(str(r[c]) for c in cols) + " |\n" for r in data)
        return header + sep + body

    text = (
        "# Results and Experimental Section Draft\n\n"
        "## Data and Scope\n"
        f"- Dataset: World Bank fertility indicator `{INDICATOR}` extracted via wbgapi.\n"
        f"- Coverage in uploaded file: {start['year']} to {latest_year}.\n"
        f"- Valid country-year rows analyzed: {len(rows)}.\n\n"
        "## Core Findings\n"
        f"1. Global average fertility changed from **{start['global_mean']:.2f}** to **{end['global_mean']:.2f}** ({pct_change:.1f}% change).\n"
        "2. Regional trends indicate heterogeneity in demographic transition speed.\n"
        "3. Latest-year cross-country spread remains large, supporting region/income disaggregation.\n\n"
        "## Highest Fertility Countries (Latest Year)\n"
        + md_table(summary[top_key][:10], ["country_name", "region", "income_group", "fertility_rate"])
        + "\n## Lowest Fertility Countries (Latest Year)\n"
        + md_table(summary[bottom_key][:10], ["country_name", "region", "income_group", "fertility_rate"])
    )
    (OUTPUT_DIR / "results_experiment_section.md").write_text(text, encoding="utf-8")


def main() -> None:
    args = parse_args()
    OUTPUT_DIR.mkdir(exist_ok=True)
    input_path = Path(args.input)

    if args.download_from_wb:
        download_with_wbgapi(input_path, args.start_year, args.end_year)

    rows = read_data(input_path)
    summary = summarize(rows)

    for name, data in summary.items():
        if data:
            write_csv(OUTPUT_DIR / f"{name}.csv", list(data[0].keys()), data)

    plot_global_line(summary["global_yearly_summary"], OUTPUT_DIR / "fig_global_trend.svg")
    plot_top_bottom_bars(
        summary[f"top_{TOP_N}_countries_latest_year"],
        summary[f"bottom_{TOP_N}_countries_latest_year"],
        OUTPUT_DIR / "fig_top_bottom_latest.svg",
    )
    write_results_markdown(rows, summary)
    print(f"Analysis complete. Outputs written to: {OUTPUT_DIR.resolve()}")


if __name__ == "__main__":
    main()
