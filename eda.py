"""
Preliminary figure for the SketchRNN project: EDA of Quick, Draw! (sketchrnn format).

Usage:
    pip install numpy matplotlib
    python quickdraw_eda.py --categories cat pig bicycle

Downloads each category's .npz (~5-10 MB each) into ./data/ the first time,
then saves fig_eda.png / fig_eda.pdf and prints a summary-statistics table.
"""
import argparse
import os
import urllib.request

import numpy as np
import matplotlib.pyplot as plt

URL = "https://storage.googleapis.com/quickdraw_dataset/sketchrnn/{}.npz"
# Fixed categorical order (identity colors stay with the category in every panel)
COLORS = ["#2a78d6", "#eb6834", "#1baf7a", "#eda100", "#e87ba4"]
INK, MUTED = "#222222", "#6b6b6b"


def load_category(cat, data_dir):
    path = os.path.join(data_dir, f"{cat}.npz")
    if not os.path.exists(path):
        os.makedirs(data_dir, exist_ok=True)
        print(f"Downloading {cat} ...")
        urllib.request.urlretrieve(URL.format(cat.replace(" ", "%20")), path)
    d = np.load(path, allow_pickle=True, encoding="latin1")
    return {split: d[split] for split in ("train", "valid", "test")}


def draw_sketch(ax, seq, color):
    """seq: (N, 3) stroke-3 array of (dx, dy, pen_lifted)."""
    xy = np.cumsum(seq[:, :2].astype(float), axis=0)
    start = 0
    for end in list(np.where(seq[:, 2] == 1)[0]) + [len(seq) - 1]:
        if end >= start:
            ax.plot(xy[start:end + 1, 0], -xy[start:end + 1, 1],
                    color=color, lw=1.4, solid_capstyle="round")
        start = end + 1
    ax.set_aspect("equal")
    ax.axis("off")


def style_axis(ax, xlabel, ylabel):
    ax.set_xlabel(xlabel, color=INK)
    ax.set_ylabel(ylabel, color=INK)
    for s in ("top", "right"):
        ax.spines[s].set_visible(False)
    for s in ("left", "bottom"):
        ax.spines[s].set_color("#c8c8c8")
    ax.tick_params(colors=MUTED, labelsize=8)
    ax.grid(axis="y", color="#ececec", lw=0.8)
    ax.set_axisbelow(True)


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--categories", nargs="+", default=["cat", "pig", "bicycle"])
    p.add_argument("--data_dir", default="data")
    p.add_argument("--n_examples", type=int, default=8)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--out", default="fig_eda")
    args = p.parse_args()
    rng = np.random.default_rng(args.seed)
    cats = args.categories[:5]

    data = {c: load_category(c, args.data_dir) for c in cats}
    train = {c: data[c]["train"] for c in cats}

    # ---------- statistics (training split only, to avoid leakage) ----------
    lengths = {c: np.array([len(s) for s in train[c]]) for c in cats}
    strokes = {c: np.array([int(s[:, 2].sum()) for s in train[c]]) for c in cats}
    all_offsets = np.concatenate([np.concatenate(train[c])[:, :2] for c in cats]).astype(float)
    all_lengths = np.concatenate(list(lengths.values()))
    n_max = int(np.percentile(all_lengths, 99))
    clip = float(np.percentile(np.abs(all_offsets), 99.9))
    scale = float(np.clip(all_offsets, -clip, clip).std())

    print(f"\nN_max (99th pct of length, all categories): {n_max}")
    print(f"Offset clip bound (99.9th pct |dx|,|dy|): {clip:.1f}   normalization std: {scale:.2f}\n")
    hdr = f"{'category':<12}{'train':>7}{'valid':>7}{'test':>6}{'med len':>9}{'p99 len':>9}" \
          f"{'kept@Nmax':>11}{'med strokes':>13}{'pen-up %':>10}{'EOS %':>8}{'EOS% padded':>13}"
    print(hdr)
    print("-" * len(hdr))
    for c in cats:
        L, S = lengths[c], strokes[c]
        pts = L.sum()
        kept = (L <= n_max).mean() * 100
        # pen-up = lift that is NOT the final point; EOS = exactly one per sketch
        pen_up = (S.sum() - len(L)) / pts * 100
        eos = len(L) / pts * 100
        eos_padded = (len(L) * (n_max + 1) - L.clip(max=n_max).sum()) / (len(L) * (n_max + 1)) * 100
        print(f"{c:<12}{len(train[c]):>7}{len(data[c]['valid']):>7}{len(data[c]['test']):>6}"
              f"{np.median(L):>9.0f}{np.percentile(L, 99):>9.0f}{kept:>10.1f}%"
              f"{np.median(S):>13.0f}{pen_up:>9.1f}%{eos:>7.2f}%{eos_padded:>12.1f}%")
    print("\n(EOS% padded = share of end-of-drawing tokens once sequences are padded to N_max.)")

    # ---------------------------- figure ----------------------------
    plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9})
    n_ex = args.n_examples
    fig = plt.figure(figsize=(11, 1.25 * len(cats) + 3.2), constrained_layout=True)
    top, bottom = fig.subfigures(2, 1, height_ratios=[1.25 * len(cats), 3.0])

    # (a) random training sketches per category
    axes = top.subplots(len(cats), n_ex)
    axes = np.atleast_2d(axes)
    top.suptitle("(a) Random training sketches", x=0.01, ha="left", color=INK, fontsize=10)
    for i, c in enumerate(cats):
        idx = rng.choice(len(train[c]), n_ex, replace=False)
        for j, k in enumerate(idx):
            draw_sketch(axes[i, j], train[c][k], COLORS[i])
        axes[i, 0].text(-0.08, 0.5, c, transform=axes[i, 0].transAxes,
                        ha="right", va="center", color=INK, fontsize=10)

    # (b) sequence length, (c) stroke count, (d) offset magnitude
    ax_len, ax_str, ax_off = bottom.subplots(1, 3)
    bins_len = np.arange(0, np.percentile(all_lengths, 99.9) + 5, 5)
    s_max = int(np.percentile(np.concatenate(list(strokes.values())), 99.5))
    bins_str = np.arange(0.5, s_max + 1.5, 1)
    for i, c in enumerate(cats):
        ax_len.hist(lengths[c], bins=bins_len, histtype="step", lw=2, color=COLORS[i],
                    density=True, label=c)
        ax_str.hist(strokes[c], bins=bins_str, histtype="step", lw=2, color=COLORS[i],
                    density=True, label=c)
    ax_len.axvline(n_max, color=INK, ls="--", lw=1)
    ax_len.text(n_max, ax_len.get_ylim()[1] * 0.95, f"  N_max = {n_max}\n  (99th pct)",
                va="top", color=INK, fontsize=8)
    style_axis(ax_len, "points per sketch", "density")
    ax_len.set_title("(b) Sequence length", loc="left", color=INK, fontsize=10)
    style_axis(ax_str, "strokes per sketch (pen lifts)", "density")
    ax_str.set_title("(c) Stroke count", loc="left", color=INK, fontsize=10)

    mag = np.abs(all_offsets).ravel()
    bins_off = np.logspace(0, np.log10(mag.max() + 1), 50)
    ax_off.hist(mag + 1, bins=bins_off, color="#2a78d6", alpha=0.85)
    ax_off.set_xscale("log")
    ax_off.set_yscale("log")
    ax_off.axvline(clip + 1, color=INK, ls="--", lw=1)
    ax_off.text(clip + 1, ax_off.get_ylim()[1] * 0.5, f"  clip = {clip:.0f}\n  (99.9th pct)",
                va="top", color=INK, fontsize=8)
    style_axis(ax_off, "|Δx|, |Δy| + 1 (log)", "count (log)")
    ax_off.set_title("(d) Pen-offset magnitude, all categories", loc="left", color=INK, fontsize=10)

    handles, labels = ax_len.get_legend_handles_labels()
    bottom.legend(handles, labels, loc="outside lower center", ncol=len(cats),
                  frameon=False, fontsize=9)

    for ext in ("png", "pdf"):
        fig.savefig(f"{args.out}.{ext}", dpi=200, bbox_inches="tight")
    print(f"\nSaved {args.out}.png and {args.out}.pdf")


if __name__ == "__main__":
    main()