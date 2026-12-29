"""
Four figures on energy data, from sight lines to a tested claim.

    python examples/energy_gallery.py

Figures go to examples/images. The first three read two small public files from
https://github.com/kylejones200/datasets. Set TS2NET_DATA to a local copy of that
repository to work offline. The fourth draws the stored results of
benchmarks/science/energy.py. The guide is docs/energy.rst.
"""

from __future__ import annotations

import os
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.figure import Figure

from ts2net import HVG, NVG
from ts2net.stats import hvg_expected_edges, visibility_test

HERE = Path(__file__).resolve().parent
RESULTS = HERE.parent / "benchmarks" / "science" / "results"
DATA = os.environ.get(
    "TS2NET_DATA", "https://raw.githubusercontent.com/kylejones200/datasets/main"
)
BLUE, ORANGE, GREY = "#1F5FA8", "#C8551B", "#767676"
STYLE = {
    "font.size": 9,
    "axes.titlesize": 9,
    "axes.labelsize": 9,
    "axes.titlelocation": "left",
    "axes.spines.top": False,
    "axes.spines.right": False,
    "legend.fontsize": 8,
    "legend.frameon": False,
    "xtick.labelsize": 7.5,
    "ytick.labelsize": 7.5,
    "savefig.dpi": 200,
    "savefig.bbox": "tight",
}
FUELS = {
    "coal thousand megawatthours": "Coal",
    "natural gas thousand megawatthours": "Natural gas",
    "nuclear thousand megawatthours": "Nuclear",
    "conventional hydroelectric thousand megawatthours": "Hydro",
    "wind thousand megawatthours": "Wind",
    "all solar thousand megawatthours": "Solar",
}


def ercot_load() -> pd.DataFrame:
    """Demand-side resource load, about every 15 minutes, 24 Dec 2024 on."""
    return pd.read_csv(
        f"{DATA}/power/ercot-load/ercot_load_data.csv", parse_dates=["date"]
    )


def us_generation() -> pd.DataFrame:
    """Monthly U.S. net generation by fuel, oldest month first."""
    table = pd.read_csv(
        f"{DATA}/power/eia-net-generation-us-monthly/"
        "Net_generation_United_States_all_sectors_monthly.csv",
        skiprows=4,
    )
    table["Month"] = pd.to_datetime(table["Month"], format="%b %Y")
    return table.sort_values("Month").set_index("Month").rename(columns=FUELS)


def cycle(series: pd.Series) -> pd.Series:
    """Log values without a centred one-year average and the mean of each month."""
    logs = np.log(series.astype(float))
    weights = np.r_[0.5, np.ones(11), 0.5] / 12
    left = (logs - logs.rolling(13, center=True).apply(weights.dot, raw=True)).dropna()
    return left - left.groupby(left.index.month).transform("mean")


def sight_lines() -> Figure:
    """The two visibility rules on the same six hours of load."""
    load = ercot_load().iloc[64:88]
    hour = (load.date - load.date.iloc[0]).dt.total_seconds().to_numpy() / 3600
    y = load["values"].to_numpy()
    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 2.8), sharey=True, layout="constrained"
    )

    level = HVG().build(y)
    straight = NVG().build(y, t=load.date)
    for i, j in np.asarray(level.edges):
        height = min(y[i], y[j])
        axes[0].plot([hour[i], hour[j]], [height, height], color=BLUE, lw=0.8)
    for i, j in np.asarray(straight.edges):
        axes[1].plot(hour[[i, j]], y[[i, j]], color=ORANGE, lw=0.6)
    for ax, graph, name in (
        (axes[0], level, "Horizontal visibility"),
        (axes[1], straight, "Natural visibility"),
    ):
        ax.vlines(hour, 0, y, color="#C9C9C9", lw=2.5, zorder=0)
        ax.plot(hour, y, "o", color="black", ms=3)
        ax.set_title(f"{name}, {graph.n_edges} links")
        ax.set_xlabel("Hours from the first reading")
        ax.set_ylim(y.min() - 8, y.max() + 5)
    axes[0].set_ylabel("Load (MW)")
    return fig


def rounding() -> Figure:
    """How far coarser recording alone lowers the mean degree."""
    load = ercot_load()["values"].to_numpy()
    steps = [0.1, 1, 2, 5, 10, 20, 50]
    seen, by_chance = [], []
    for step in steps:
        x = np.round(load / step) * step
        seen.append(2 * HVG().build(x).n_edges / len(x))
        by_chance.append(2 * hvg_expected_edges(x) / len(x))

    fig, ax = plt.subplots(figsize=(5.4, 3.2), layout="constrained")
    ax.axhline(4, color=GREY, lw=1, ls="--")
    ax.plot(steps, by_chance, "s-", color=GREY, ms=5)
    ax.plot(steps, seen, "o-", color=BLUE, ms=5, lw=2)
    ax.set_xscale("log")
    ax.set_xticks([0.1, 1, 10, 50], ["0.1", "1", "10", "50"])
    ax.minorticks_off()
    ax.set_xlim(0.08, 65)
    ax.set_ylim(1.9, 4.25)
    ax.set_xlabel("Load recorded to the nearest (MW)")
    ax.set_ylabel("Mean links per reading")
    ax.text(65, 4.05, "textbook value, no repeats", color="#5A5A5A", ha="right", size=8)
    ax.text(
        3.2, 3.55, "same values in random order", color="#5A5A5A", ha="right", size=8
    )
    ax.text(1.6, 2.6, "ERCOT load", color=BLUE, ha="right", size=8)
    ax.set_title("Coarse meters lower the mean degree by themselves")
    return fig


def fuels() -> tuple[Figure, pd.DataFrame]:
    """Is monthly generation, trend and season removed, more than linear noise?"""
    table = us_generation()
    rows = []
    for fuel in FUELS.values():
        x = cycle(table[fuel][table[fuel] > 0]).to_numpy()
        test = visibility_test(
            x, features=["irreversibility"], n_surrogates=999, seed=0
        )
        rows.append(
            {
                "fuel": fuel,
                "months": len(x),
                "observed": test.observed[0],
                "null_mean": test.null_mean[0],
                "null_std": test.null_std[0],
                "p": test.p_value[0],
            }
        )
    out = pd.DataFrame(rows).sort_values("p", ascending=False, ignore_index=True)

    fig, ax = plt.subplots(figsize=(5.8, 2.9), layout="constrained")
    place = np.arange(len(out))
    ax.errorbar(
        out.null_mean,
        place,
        xerr=2 * out.null_std,
        fmt="s",
        ms=5,
        color=GREY,
        mfc="white",
        label="linear copies, mean and 2 sd",
    )
    ax.plot(out.observed, place, "o", color=BLUE, ms=6, label="U.S. generation")
    ax.set_yticks(place, out.fuel)
    ax.set_xlim(left=0)
    ax.set_xlabel("Irreversibility of the visibility graph")
    ax.tick_params(axis="y", length=0)
    side = ax.secondary_yaxis("right")
    side.set_yticks(place, [f"p = {p:.3f}" for p in out.p])
    side.tick_params(length=0)
    side.spines["right"].set_visible(False)
    fig.legend(loc="outside upper left", ncols=2)
    return fig, out


def study() -> Figure:
    """Share of single plants flagged at 5%, beside linear copies of them."""
    table = pd.read_csv(RESULTS / "energy_fuels.csv").iloc[::-1].reset_index(drop=True)

    def interval(share: pd.Series) -> np.ndarray:
        z, n = 1.96, table.series
        middle = (share + z**2 / (2 * n)) / (1 + z**2 / n)
        half = z / (1 + z**2 / n) * np.sqrt(share * (1 - share) / n + z**2 / (4 * n**2))
        return 100 * np.clip(
            np.array([share - middle + half, middle + half - share]), 0, 1
        )

    fig, axes = plt.subplots(
        1, 2, figsize=(7.2, 3.3), sharey=True, layout="constrained"
    )
    place = np.arange(len(table))
    for ax, name, color, title in (
        (axes[0], "irreversibility", BLUE, "Visibility graph"),
        (axes[1], "asymmetry", ORANGE, "Skew of monthly steps"),
    ):
        ax.axvline(5, color=GREY, lw=1, ls="--")
        for column, shift, look in (
            (f"control_{name}", -0.17, {"color": GREY, "mfc": "white"}),
            (name, 0.13, {"color": color}),
        ):
            ax.errorbar(
                100 * table[column],
                place + shift,
                xerr=interval(table[column]),
                fmt="o",
                ms=5,
                lw=1.2,
                label="linear copies" if shift < 0 else "plants",
                **look,
            )
        ax.set_xlim(0, 60)
        ax.set_title(title)
        ax.set_xlabel("Flagged at 5% (%)")
    axes[0].set_yticks(
        place, [f"{g} ({n})" for g, n in zip(table.group, table.series, strict=True)]
    )
    axes[0].tick_params(axis="y", length=0)
    handles, _ = axes[0].get_legend_handles_labels()
    more, _ = axes[1].get_legend_handles_labels()
    fig.legend(
        [handles[1], more[1], handles[0]],
        ["plants, graph", "plants, skew", "linear copies of them"],
        loc="outside lower center",
        ncols=3,
    )
    return fig


def main() -> None:
    images = HERE / "images"
    images.mkdir(exist_ok=True)
    with plt.rc_context(STYLE):
        by_fuel, table = fuels()
        for name, fig in (
            ("energy_sight_lines", sight_lines()),
            ("energy_rounding", rounding()),
            ("energy_fuels", by_fuel),
            ("energy_study", study()),
        ):
            fig.savefig(images / f"{name}.png")
            plt.close(fig)
    print(table.round(4).to_string(index=False))

    load = ercot_load()
    x = load["values"].to_numpy()
    print(
        "NVG links, readings taken as evenly spaced", NVG(limit=len(x)).build(x).n_edges
    )
    print("NVG links, recorded times", NVG(limit=len(x)).build(x, t=load.date).n_edges)


if __name__ == "__main__":
    main()
