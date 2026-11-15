"""
Generate publication/report-ready plots from the experiment CSV/JSON files already
committed in this repository. Run from the repository root:
    python scripts/plot_existing_experiments.py
Outputs are written to outputs/graphs_existing/.
"""
from pathlib import Path
import json
import pandas as pd
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "outputs" / "graphs_existing"
OUT.mkdir(parents=True, exist_ok=True)

baseline = pd.read_csv(ROOT / "outputs/baseline_history.csv")
nas_history = pd.read_csv(ROOT / "outputs/nas/best_nas_training_history.csv")
search = pd.read_csv(ROOT / "outputs/nas/search_history.csv")
base_metrics = json.loads((ROOT / "outputs/evaluation/metrics.json").read_text())
nas_metrics = pd.read_csv(ROOT / "outputs/evaluation/nas/nas_test_metrics.csv").iloc[0]
base_report = pd.read_fwf(ROOT / "outputs/evaluation/classification_report.txt", skiprows=1, skipfooter=3)
nas_report = pd.read_csv(ROOT / "outputs/evaluation/nas/nas_classification_report.csv", index_col=0)

def save(name):
    plt.tight_layout()
    plt.savefig(OUT / name, dpi=200, bbox_inches="tight")
    plt.close()

# 1. Baseline training and validation loss
plt.figure(figsize=(8, 5))
plt.plot(baseline.epoch, baseline.train_loss, marker="o", label="Training loss")
plt.plot(baseline.epoch, baseline.val_loss, marker="o", label="Validation loss")
plt.xlabel("Epoch"); plt.ylabel("Loss"); plt.title("Baseline CNN: loss by epoch")
plt.grid(alpha=.25); plt.legend()
save("01_baseline_loss.png")

# 2. Baseline macro-F1
plt.figure(figsize=(8, 5))
plt.plot(baseline.epoch, baseline.train_macro_f1, marker="o", label="Training macro-F1")
plt.plot(baseline.epoch, baseline.val_macro_f1, marker="o", label="Validation macro-F1")
plt.xlabel("Epoch"); plt.ylabel("Macro-F1"); plt.title("Baseline CNN: macro-F1 by epoch")
plt.ylim(0, 1); plt.grid(alpha=.25); plt.legend()
save("02_baseline_macro_f1.png")

# 3. NAS training loss
plt.figure(figsize=(8, 5))
plt.plot(nas_history.epoch, nas_history.train_loss, marker="o")
plt.xlabel("Epoch"); plt.ylabel("Training loss"); plt.title("Selected NAS CNN: training loss")
plt.grid(alpha=.25)
save("03_nas_training_loss.png")

# 4. NAS validation macro-F1
plt.figure(figsize=(8, 5))
plt.plot(nas_history.epoch, nas_history.val_macro_f1, marker="o")
best_idx = nas_history.val_macro_f1.idxmax()
plt.scatter([nas_history.loc[best_idx, "epoch"]], [nas_history.loc[best_idx, "val_macro_f1"]], zorder=3, label="Best validation epoch")
plt.xlabel("Epoch"); plt.ylabel("Validation macro-F1"); plt.title("Selected NAS CNN: validation macro-F1")
plt.ylim(0, 1); plt.grid(alpha=.25); plt.legend()
save("04_nas_validation_macro_f1.png")

# 5. GA fitness by generation (all candidates + mean/best)
summary = search.groupby("generation").fitness.agg(["mean", "max", "min"]).reset_index()
plt.figure(figsize=(8, 5))
for gen, group in search.groupby("generation"):
    plt.scatter([gen] * len(group), group.fitness, alpha=.65, label=f"Generation {gen} candidates")
plt.plot(summary.generation, summary["mean"], marker="o", linewidth=2, label="Generation mean")
plt.plot(summary.generation, summary["max"], marker="s", linewidth=2, label="Generation best")
plt.xlabel("Generation"); plt.ylabel("Validation macro-F1 fitness")
plt.title("Genetic algorithm search: fitness by generation")
plt.xticks(sorted(search.generation.unique())); plt.grid(alpha=.25); plt.legend()
save("05_ga_fitness_by_generation.png")

# 6. Candidate complexity vs fitness
plt.figure(figsize=(8, 5))
plt.scatter(search.parameters, search.fitness, c=search.generation, cmap="viridis", alpha=.8)
plt.xlabel("Trainable parameters"); plt.ylabel("Search fitness (validation macro-F1)")
plt.title("Candidate model complexity vs search fitness")
plt.colorbar(label="Generation"); plt.grid(alpha=.25)
save("06_parameters_vs_fitness.png")

# 7. Number of convolution blocks vs fitness
search["num_blocks"] = search.architecture.map(lambda x: json.loads(x)["num_blocks"])
block_stats = search.groupby("num_blocks").fitness.mean()
plt.figure(figsize=(8, 5))
plt.scatter(search.num_blocks, search.fitness, alpha=.65, label="Candidates")
plt.plot(block_stats.index, block_stats.values, marker="D", linewidth=2, label="Mean fitness")
plt.xlabel("Number of convolution blocks"); plt.ylabel("Search fitness")
plt.title("Search fitness by architecture depth")
plt.xticks(sorted(search.num_blocks.unique())); plt.grid(alpha=.25); plt.legend()
save("07_blocks_vs_fitness.png")

# 8. Final test metrics comparison
metric_names = ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]
base_vals = [base_metrics[k] for k in metric_names]
nas_vals = [nas_metrics[k] for k in metric_names]
x = range(len(metric_names)); width = .36
plt.figure(figsize=(10, 5))
plt.bar([i-width/2 for i in x], base_vals, width, label="Baseline CNN")
plt.bar([i+width/2 for i in x], nas_vals, width, label="NAS CNN")
plt.xticks(list(x), [m.replace("_", "\\n") for m in metric_names])
plt.ylabel("Score"); plt.ylim(0, 1); plt.title("Baseline vs NAS: held-out test metrics")
plt.grid(axis="y", alpha=.25); plt.legend()
save("08_test_metrics_comparison.png")

# 9. Per-class F1 comparison
classes = ["akiec", "bcc", "bkl", "df", "mel", "nv", "vasc"]
base_f1 = [.29, .40, .43, .15, .35, .72, .57]  # values from committed baseline report
nas_f1 = [float(nas_report.loc[c, "f1-score"]) for c in classes]
x = range(len(classes))
plt.figure(figsize=(9, 5))
plt.bar([i-width/2 for i in x], base_f1, width, label="Baseline CNN")
plt.bar([i+width/2 for i in x], nas_f1, width, label="NAS CNN")
plt.xticks(list(x), classes); plt.ylabel("F1-score"); plt.ylim(0, 1)
plt.title("Per-class F1 on held-out test set")
plt.grid(axis="y", alpha=.25); plt.legend()
save("09_per_class_f1_comparison.png")

# Machine-readable summary for reporting
summary.to_csv(OUT / "ga_generation_summary.csv", index=False)
print(f"Saved 9 plots and GA summary to: {OUT}")
