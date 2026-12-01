"""Regenerate the README figure from the archived paired benchmark runs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
COLORS = ("#56677e", "#087c71")


def read_report(name):
    return json.loads((REFERENCE / name).read_text())


def panel(ax, groups, values, ticks, ceiling, fmt):
    for index, (pair, color) in enumerate(zip(values, COLORS)):
        centers = [group + (index - 0.5) * 0.32 for group in range(len(groups))]
        bars = ax.bar(centers, pair, width=0.29, color=color, zorder=3)
        ax.bar_label(bars, labels=[fmt.format(x) for x in pair], padding=4,
                     fontsize=11, fontweight="bold", color=color)
    ax.set(xticks=range(len(groups)), xticklabels=groups, yticks=ticks,
           ylim=(0, ceiling), xlim=(-0.53, 1.53))
    ax.grid(axis="y", color="#dedfe0", linewidth=0.8)
    ax.tick_params(length=0, pad=7, labelcolor="#364352")
    ax.spines[:].set_visible(False)


def main():
    bench = read_report("libero-long.json")
    plus = read_report("libero-plus-long.json")["overall"]
    timing = read_report("h20-latency.json")
    latency = []
    for policy in ("flow_matching", "meanflow"):
        ms = timing["policies"][policy]["raw_observation_to_chunk_ms"]
        latency.append((ms["p50_ms"], ms["p95_ms"]))
    success = [
        (100 * bench["baseline"]["successes"] / bench["trials"],
         100 * plus["flow_matching_successes"] / plus["trials"]),
        (100 * bench["successes"] / bench["trials"],
         100 * plus["meanflow_successes"] / plus["trials"]),
    ]

    fig, (left, right) = plt.subplots(1, 2, figsize=(10.2, 4.2), facecolor="white")
    fig.subplots_adjust(left=0.065, right=0.98, bottom=0.21, top=0.74, wspace=0.23)
    fig.legend(handles=[Patch(color=color, label=label) for color, label in zip(
        COLORS, ("Released VLANeXt-B-Long · 5 head calls", "MeanFlow · 1 head call"))],
        loc="upper center", bbox_to_anchor=(0.5, 1.0), ncol=2, frameon=False)
    left.set_title("Observation-to-action latency (ms)", loc="left", fontweight="bold", pad=12)
    right.set_title("Task success (%)", loc="left", fontweight="bold", pad=12)
    panel(left, ["Median", "95th percentile"], latency, range(0, 201, 50), 235, "{:.1f}")
    panel(right, ["LIBERO-Long", "LIBERO-Plus Long"], success, range(0, 101, 25), 108, "{:.1f}")
    left.set_xlabel(f'{timing["gpu"]} · batch {timing["batch_size"]} · {timing["chunk_length"]} actions per chunk', labelpad=12)
    right.set_xlabel(f'{bench["trials"]:,} standard trials · {plus["trials"]:,} perturbation trials', labelpad=12)
    fig.savefig(REFERENCE / "libero-long-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
