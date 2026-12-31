"""
Generate training curve plots from verified CSV logs.
Saves to plots/loss_curves.png.

Three panels:
  1. Stage 4 — Val loss by model size (384/6h vs 512/8h, Shakespeare)
  2. Stage 5 — Controlled Char vs BPE (BPC vs raw chars seen, stratified split)
  3. Stage 6 — GPT-2 baseline vs Modern GQA (AdamW) vs Modern GQA (Muon)
"""

import csv
from pathlib import Path
import matplotlib.pyplot as plt

ROOT = Path(__file__).resolve().parent.parent
RESULTS = ROOT / "results"
PLOTS = ROOT / "plots"
PLOTS.mkdir(exist_ok=True)


def load_xy(path, x_col, y_col, filter_col=None, filter_val=None):
    xs, ys = [], []
    with open(path) as f:
        for row in csv.DictReader(f):
            if filter_col and row[filter_col] != filter_val:
                continue
            xs.append(float(row[x_col]))
            ys.append(float(row[y_col]))
    return xs, ys


# Stage 4: model size
s_384, v_384 = load_xy(RESULTS / "loss_log_384_6h.csv", "step", "val_loss")
s_512, v_512 = load_xy(RESULTS / "loss_log_512_8h.csv", "step", "val_loss")

# Stage 5: controlled equal-chars comparison
c_chars, c_bpc = load_xy(RESULTS / "comparison_equal_chars.csv", "chars_seen", "val_bpc", "model", "char")
b_chars, b_bpc = load_xy(RESULTS / "comparison_equal_chars.csv", "chars_seen", "val_bpc", "model", "bpe")
c_m = [x / 1e6 for x in c_chars]
b_m = [x / 1e6 for x in b_chars]

# Stage 6: modern architecture + Muon ablation
g_steps, g_bpc = load_xy(RESULTS / "modern_benchmark.csv", "step", "val_bpc", "config", "baseline_gpt2")
a_steps, a_bpc = load_xy(RESULTS / "modern_benchmark.csv", "step", "val_bpc", "config", "modern_gqa_adamw")
m_steps, m_bpc = load_xy(RESULTS / "modern_benchmark.csv", "step", "val_bpc", "config", "modern_gqa_muon")

fig, (ax1, ax2, ax3) = plt.subplots(1, 3, figsize=(15.5, 4.6))
fig.patch.set_facecolor("white")

# Panel 1: Stage 4
ax1.plot(s_384, v_384, color="#d97706", lw=2, marker="o", markersize=3.5, label="384d / 6h (7.2M)")
ax1.plot(s_512, v_512, color="#7c3aed", lw=2, marker="s", markersize=3.5, label="512d / 8h (12.7M)")
ax1.set_title("Stage 4 — Size (Shakespeare)", fontsize=11, pad=8)
ax1.set_xlabel("Step")
ax1.set_ylabel("Val loss")
ax1.legend(fontsize=8.5)
ax1.grid(True, alpha=0.3)

# Panel 2: Stage 5 equal-chars
ax2.plot(c_m, c_bpc, color="#2563eb", lw=2, marker="o", markersize=3.5, label=f"Char ({c_bpc[-1]:.2f} BPC)")
ax2.plot(b_m, b_bpc, color="#16a34a", lw=2, marker="s", markersize=3.5, label=f"BPE ({b_bpc[-1]:.2f} BPC)")
ax2.set_title("Stage 5 — Char vs BPE (Equal Chars)", fontsize=11, pad=8)
ax2.set_xlabel("Characters seen (millions)")
ax2.set_ylabel("Val BPC (lower = better)")
ax2.legend(fontsize=8.5)
ax2.grid(True, alpha=0.3)
pct = 100.0 * (c_bpc[-1] - b_bpc[-1]) / c_bpc[-1]
ax2.text(
    0.04, 0.06,
    f"Stratified 90/10 split.\nBPE wins by {pct:.1f}% at 8.19M chars.",
    transform=ax2.transAxes, fontsize=7.5, color="#444",
    bbox=dict(boxstyle="round,pad=0.3", facecolor="#f9f9f9", edgecolor="#ddd"),
)

# Panel 3: Stage 6 modern + Muon
ax3.plot(g_steps, g_bpc, color="#64748b", lw=2, marker="o", markersize=3.5, label=f"GPT-2 baseline ({g_bpc[-1]:.2f})")
ax3.plot(a_steps, a_bpc, color="#0284c7", lw=2, marker="^", markersize=3.5, label=f"Modern GQA + AdamW ({a_bpc[-1]:.2f})")
ax3.plot(m_steps, m_bpc, color="#dc2626", lw=2, marker="s", markersize=3.5, label=f"Modern GQA + Muon ({m_bpc[-1]:.2f})")
ax3.set_title("Stage 6 — Architecture & Muon", fontsize=11, pad=8)
ax3.set_xlabel("Step")
ax3.set_ylabel("Val BPC (lower = better)")
ax3.legend(fontsize=8)
ax3.grid(True, alpha=0.3)

plt.tight_layout()
plt.savefig(PLOTS / "loss_curves.png", dpi=150, bbox_inches="tight", facecolor="white")
print("Saved: plots/loss_curves.png")
