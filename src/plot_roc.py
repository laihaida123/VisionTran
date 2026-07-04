#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Single-panel ROC Curve with Inset Zoom (standalone, for single-column IEEE layout).
"""

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from sklearn import metrics as sk_metrics

plt.rcParams.update({
    'font.family': 'sans-serif',
    'font.sans-serif': ['Arial', 'Helvetica', 'DejaVu Sans'],
    'font.size': 8,
    'axes.titlesize': 10,
    'axes.labelsize': 9,
    'xtick.labelsize': 8,
    'ytick.labelsize': 8,
    'legend.fontsize': 7,
    'axes.linewidth': 0.8,
    'xtick.major.width': 0.6,
    'ytick.major.width': 0.6,
    'lines.linewidth': 1.0,
    'figure.dpi': 150,
    'savefig.dpi': 300,
    'savefig.bbox': 'tight',
    'savefig.pad_inches': 0.02,
    'pdf.fonttype': 42,
    'ps.fonttype': 42,
    'axes.grid': False,
})

FOLD_COLORS = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F']


def _connect_inset(ax_main, ax_inset, main_corner, inset_corner,
                   edgecolor='black', linestyle='--', linewidth=0.8, alpha=0.7):
    con = ConnectionPatch(
        xyA=inset_corner, coordsA=ax_inset.transAxes,
        xyB=main_corner, coordsB=ax_main.transData,
        arrowstyle='-', edgecolor=edgecolor, linestyle=linestyle,
        linewidth=linewidth, alpha=alpha, zorder=5,
    )
    ax_main.add_artist(con)


def _style_inset(ax_inset):
    for spine in ax_inset.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color('black')
        spine.set_linestyle('-')
        spine.set_alpha(0.9)
    ax_inset.tick_params(length=2, width=0.4)


def _draw_zoom_box(ax_main, xlim, ylim,
                   edgecolor='black', linestyle='--', linewidth=0.8, alpha=0.7):
    rect = Rectangle(
        (xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
        fill=False, edgecolor=edgecolor, linestyle=linestyle,
        linewidth=linewidth, alpha=alpha, zorder=10,
    )
    ax_main.add_patch(rect)


def plot_roc(y_true, y_prob, output_dir, name_prefix='fig_roc'):
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    from sklearn.model_selection import StratifiedKFold
    N = len(y_true)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_test_idx = [test_idx for _, test_idx in skf.split(np.zeros(N), y_true)]

    fold_results = {}
    for f, idx in enumerate(fold_test_idx, start=1):
        yt = y_true[idx]
        yp = y_prob[idx]
        fpr, tpr, _ = sk_metrics.roc_curve(yt, yp)
        fold_results[f] = {
            'fpr': fpr, 'tpr': tpr,
            'roc_auc': sk_metrics.auc(fpr, tpr),
        }
        print(f"  Fold {f}: ROC-AUC={fold_results[f]['roc_auc']:.4f}")

    # ---------- Figure ----------
    fig, ax_roc = plt.subplots(1, 1, figsize=(3.4, 3.0))

    mean_fpr = np.linspace(0, 1, 200)
    tprs, aucs = [], []
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        tpr_i = np.interp(mean_fpr, r['fpr'], r['tpr'])
        tpr_i[0] = 0.0
        tprs.append(tpr_i)
        aucs.append(r['roc_auc'])

    mean_tpr = np.mean(tprs, axis=0)
    mean_tpr[-1] = 1.0
    std_tpr = np.std(tprs, axis=0)
    mean_auc, std_auc = np.mean(aucs), np.std(aucs)

    ax_roc.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0),
                        np.minimum(mean_tpr + std_tpr, 1),
                        color='gray', alpha=0.15, zorder=1)
    ax_roc.plot(mean_fpr, mean_tpr, color='gray', lw=0.6, alpha=0.4,
                label=r'Mean (AUC = {:.3f} $\pm$ {:.3f})'.format(mean_auc, std_auc),
                zorder=2)

    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_roc.plot(r['fpr'], r['tpr'], lw=0.7, color=FOLD_COLORS[fnum - 1],
                    label=f'Fold {fnum} ({r["roc_auc"]:.3f})', zorder=3)

    ax_roc.plot([0, 1], [0, 1], 'k--', lw=0.5, alpha=0.3)
    ax_roc.set_xlabel('False Positive Rate', fontsize=10, fontweight='bold')
    ax_roc.set_ylabel('True Positive Rate', fontsize=10, fontweight='bold')
    ax_roc.legend(loc='upper right', fontsize=5.5, handlelength=1.2,
                  framealpha=0.95, bbox_to_anchor=(1.0, 0.95))
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.01)
    ax_roc.spines['top'].set_visible(False)
    ax_roc.spines['right'].set_visible(False)

    # ---- inset ----
    ax_inset_roc = ax_roc.inset_axes([0.52, 0.10, 0.42, 0.42])
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_inset_roc.plot(r['fpr'], r['tpr'], lw=0.6,
                          color=FOLD_COLORS[fnum - 1], zorder=3)
    ax_inset_roc.plot(mean_fpr, mean_tpr, color='gray', lw=0.5, alpha=0.4, zorder=2)
    ax_inset_roc.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0),
                              np.minimum(mean_tpr + std_tpr, 1),
                              color='gray', alpha=0.15, zorder=1)

    inset_xlim = (0.10, 0.24)
    inset_ylim = (0.74, 0.93)
    ax_inset_roc.set_xlim(inset_xlim)
    ax_inset_roc.set_ylim(inset_ylim)
    ax_inset_roc.set_xticks([0.10, 0.15, 0.20])
    ax_inset_roc.set_xticklabels(['0.10', '0.15', '0.20'], fontsize=5.5)
    ax_inset_roc.set_yticks([0.80, 0.85, 0.90, 0.95])
    ax_inset_roc.set_yticklabels(['0.80', '0.85', '0.90', '0.95'], fontsize=5.5)
    _style_inset(ax_inset_roc)

    _draw_zoom_box(ax_roc, inset_xlim, inset_ylim)
    _connect_inset(ax_roc, ax_inset_roc,
                   main_corner=(inset_xlim[1], inset_ylim[0]),
                   inset_corner=(0, 1))

    for fmt in ['pdf', 'png']:
        fig.savefig(output_dir / f'{name_prefix}.{fmt}')
    plt.close(fig)
    print(f"  Saved: {output_dir / name_prefix}.pdf/png")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--predictions', type=str, required=True)
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--name', type=str, default='fig_roc')
    args = parser.parse_args()

    data = np.load(args.predictions)
    y_true = data['y_true'].astype(int)
    y_prob = data['y_prob'].astype(float)
    print(f"Loaded {len(y_true)} predictions "
          f"(pos={y_true.sum()}, neg={(y_true == 0).sum()})")
    plot_roc(y_true, y_prob, args.output_dir, name_prefix=args.name)
    print("Done!")


if __name__ == '__main__':
    main()