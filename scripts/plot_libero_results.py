"""Regenerate the README figure from the archived paired benchmark runs."""
import json
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.patches import Patch


REFERENCE = Path(__file__).resolve().parents[1] / "reference"
POLICIES = (
    ("released", "Released VLANeXt-B-Long", "#56677e"),
    ("meanflow", "MeanFlow", "#087c71"),
    ("ppo", "MeanFlow + PPO", "#a55715"),
    ("grpo", "MeanFlow + GRPO", "#745497"),
)


def read_report(name):
    return json.loads((REFERENCE / name).read_text())


def panel(ax, groups, values, ticks, ceiling, fmt):
    for group, scores in enumerate(values):
        spacing = 0.84 / len(scores)
        for index, (score, (_, _, color)) in enumerate(zip(scores, POLICIES)):
            center = group + (index - (len(scores) - 1) / 2) * spacing
            bar = ax.bar(center, score, width=spacing * 0.9, color=color, zorder=3)
            ax.bar_label(bar, labels=[fmt.format(score)], padding=3,
                         fontsize=10, fontweight="bold", color=color)
    ax.set(xticks=range(len(groups)), xticklabels=groups, yticks=ticks,
           ylim=(0, ceiling), xlim=(-0.53, 1.53))
    ax.grid(axis="y", color="#dedfe0", linewidth=0.8)
    ax.tick_params(length=0, pad=7, labelcolor="#364352")
    ax.spines[:].set_visible(False)


def main():
    standard = read_report("libero-long.json")
    plus = read_report("libero-plus-long.json")["overall"]
    timing = read_report("h20-latency.json")
    latency = []
    for policy in ("flow_matching", "meanflow"):
        ms = timing["policies"][policy]["raw_observation_to_chunk_ms"]
        latency.append((ms["p50_ms"], ms["p95_ms"]))
    success = [
        [standard["baseline"]["success_percent"], standard["success_percent"],
         standard["rl_finetuning"]["scores"]["ppo"]["percent"],
         standard["rl_finetuning"]["scores"]["grpo"]["percent"]],
        [plus["flow_matching_percent"], plus["meanflow_percent"]],
    ]

    fig, (left, right) = plt.subplots(1, 2, figsize=(12, 4.4), facecolor="white",
                                      gridspec_kw={"width_ratios": [1, 1.65]})
    fig.subplots_adjust(left=0.05, right=0.99, bottom=0.2, top=0.77, wspace=0.18)
    fig.legend(handles=[Patch(color=color, label=label) for _, label, color in POLICIES],
               loc="upper center", ncol=4, frameon=False)
    left.set_title("Observation-to-action latency (ms)", loc="left", fontweight="bold", pad=12)
    right.set_title("Task success (%)", loc="left", fontweight="bold", pad=12)
    panel(left, ["Median", "95th percentile"], zip(*latency), range(0, 201, 50), 235, "{:.1f}")
    panel(right, ["LIBERO-Long", "LIBERO-Plus Long"], success, range(0, 101, 25), 108, "{:.2f}")
    left.set_xlabel(f'{timing["gpu"]} · batch {timing["batch_size"]} · {timing["chunk_length"]} actions per chunk', labelpad=12)
    right.set_xlabel(f'{standard["trials"]:,} standard trials · {plus["trials"]:,} perturbation trials', labelpad=12)
    fig.savefig(REFERENCE / "libero-long-comparison.png", dpi=180)
    plt.close(fig)


if __name__ == "__main__":
    main()
