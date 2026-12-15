"""Shared style, data and output for the two camera-ready figures."""

import csv
from pathlib import Path

import matplotlib as mpl

mpl.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
COLORS = {
    "CARE-OPD": "#D62828",
    "DiffusionOPD": "#1F6FEB",
    "DanceOPD": "#7209B7",
    "Flow-OPD": "#2E9E44",
}


def setup(font="STIXGeneral"):
    mpl.rcdefaults()
    mpl.rcParams.update(
        {
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "font.family": font,
            "mathtext.fontset": "stix",
            "font.size": 9.0,
        }
    )


def scores():
    with (HERE / "scores.csv").open(encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        names = next(rows)[1:]
        data = {k.removesuffix(" pt2"): np.array(v, dtype=float) for k, *v in rows}
    return names, data


def save(fig, name, dpi=200, **options):
    OUT.mkdir(exist_ok=True)
    for fmt in ("pdf", "png"):
        fig.savefig(
            OUT / f"{name}.{fmt}", dpi=dpi if fmt == "pdf" else 200, facecolor="white", **options
        )
    plt.close(fig)
    print(f"Saved {name}.pdf and {name}.png in {OUT}")
