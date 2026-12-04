"""Combine all metrics into one table and chart, and export a sheet for human rating.

  python src/report.py  -> results/summary.csv, results/comparison.png, results/human_rating.csv
"""
import glob, json, os, random
import pandas as pd
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def main():
    ms = [json.load(open(p)) for p in sorted(glob.glob("results/*_metrics.json"))]
    df = pd.DataFrame(ms)[["model", "split", "BLEU", "chrF", "exact_match_%", "object_kept_%",
                           "ending_match_%", "n", "train_minutes"]]
    df.to_csv("results/summary.csv", index=False)
    print(df.to_string(index=False))

    fig, axes = plt.subplots(1, 2, figsize=(10, 4), sharey=True)
    for ax, split in zip(axes, ["random", "unseen_obj"]):
        d = df[df.split == split]
        metrics = ["chrF", "exact_match_%", "object_kept_%"]
        w = 0.8 / max(len(d), 1)
        for k, (_, r) in enumerate(d.iterrows()):
            xs = [i + (k - (len(d) - 1) / 2) * w for i in range(len(metrics))]
            bars = ax.bar(xs, [r[m] for m in metrics], w,
                          label={"lstm": "LSTM (thesis model)", "mt5-small": "mT5-small (fine-tuned)"}.get(r["model"], r["model"]))
            ax.bar_label(bars, fmt="%.0f", fontsize=8)
        ax.set_xticks(range(len(metrics)), ["chrF", "Exact match %", "Object kept %"])
        ax.set_title({"random": "Random split (seen words)",
                      "unseen_obj": "Unseen-object split (new words)"}[split])
        ax.set_ylim(0, 105)
        ax.spines[["top", "right"]].set_visible(False)
    axes[1].legend(frameon=False, loc="upper right")
    fig.tight_layout()
    fig.savefig("results/comparison.png", dpi=150)

    # human rating sheet: 20 unseen-object test inputs, both models side by side, order hidden
    out = "results/human_rating.csv"
    files = {m: f"results/{m}_unseen_obj_predictions.jsonl" for m in ["lstm", "mt5"]}
    if all(os.path.exists(f) for f in files.values()) and not os.path.exists(out):
        P = {m: [json.loads(l) for l in open(f, encoding="utf-8")] for m, f in files.items()}
        rnd = random.Random(42)
        rows = []
        for i in rnd.sample(range(len(P["lstm"])), 20):
            pair = [("lstm", P["lstm"][i]["prediction"]), ("mt5", P["mt5"][i]["prediction"])]
            rnd.shuffle(pair)
            rows.append({"input": P["lstm"][i]["input"], "reference": P["lstm"][i]["references"][0],
                         "output_A": pair[0][1], "output_B": pair[1][1],
                         "A_is": pair[0][0], "B_is": pair[1][0],
                         "fluency_A_1to5": "", "fluency_B_1to5": "",
                         "meaning_A_1to5": "", "meaning_B_1to5": ""})
        pd.DataFrame(rows).to_csv(out, index=False)
        print("human rating sheet:", out, "(hide the A_is/B_is columns while rating)")


if __name__ == "__main__":
    main()
