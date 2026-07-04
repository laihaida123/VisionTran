#!/usr/bin/env python
# -*- coding: utf-8 -*-
"""
Publication-Quality ROC and PR Curves with Inset Zoom for ViT-CGR.

Independent re-implementation (same visual idea as the circRNA-miRNA project's
inset-zoom figure) adapted to the ViT-CGR output format. Reads prediction
arrays saved by train_vit_xgboost.py / classifier_comparison.py and draws
ROC + PR curves with a dashed zoom box connected to a magnified inset.

Usage (run from repo root):
    python src/plot_roc_pr.py \
        --predictions ../results/5fold_vit/predictions.npz \
        --output_dir ../IEEE-conference-template-062824
"""

import argparse
from pathlib import Path

import numpy as np

import matplotlib
matplotlib.use('Agg')
import matplotlib.pyplot as plt
from matplotlib.patches import Rectangle, ConnectionPatch
from sklearn import metrics as sk_metrics

# ============================================================================
# Journal style (Nature / Scientific Reports)
# ============================================================================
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

# Nature Publishing Group color palette
NPG_COLORS = {
    'red': '#E64B35',
    'cyan': '#4DBBD5',
    'teal': '#00A087',
    'blue': '#3C5488',
    'salmon': '#F39B7F',
    'grey_blue': '#8491B4',
}

FOLD_COLORS = ['#E64B35', '#4DBBD5', '#00A087', '#3C5488', '#F39B7F']


def _connect_inset(ax_main, ax_inset, main_corner, inset_corner,
                   edgecolor='black', linestyle='--', linewidth=0.8, alpha=0.7):
    """Draw a single straight connection line between a corner of the zoom box
    (in main-axes data coordinates) and a corner of the inset (in inset axes
    fraction coordinates).  Mirrors the ConnectionPatch trick used by the
    classic ``mark_inset`` look."""
    con = ConnectionPatch(
        xyA=inset_corner, coordsA=ax_inset.transAxes,
        xyB=main_corner, coordsB=ax_main.transData,
        arrowstyle='-', edgecolor=edgecolor, linestyle=linestyle,
        linewidth=linewidth, alpha=alpha, zorder=5,
    )
    ax_main.add_artist(con)


def _style_inset(ax_inset):
    """Solid thin black border + small ticks for the inset."""
    for spine in ax_inset.spines.values():
        spine.set_linewidth(0.6)
        spine.set_color('black')
        spine.set_linestyle('-')
        spine.set_alpha(0.9)
    ax_inset.tick_params(length=2, width=0.4)


def _draw_zoom_box(ax_main, xlim, ylim,
                   edgecolor='black', linestyle='--', linewidth=0.8, alpha=0.7):
    """Dashed rectangle on the main axes marking the zoomed region."""
    rect = Rectangle(
        (xlim[0], ylim[0]), xlim[1] - xlim[0], ylim[1] - ylim[0],
        fill=False, edgecolor=edgecolor, linestyle=linestyle,
        linewidth=linewidth, alpha=alpha, zorder=10,
    )
    ax_main.add_patch(rect)


def plot_roc_pr(y_true, y_prob, output_dir, name_prefix='fig_roc_pr'):
    """Plot ROC + PR curves (overall + per-fold) with inset zoom.

    Parameters
    ----------
    y_true, y_prob : 1-D numpy arrays of length N (all 5 folds concatenated).
    output_dir : Path
    name_prefix : file stem for the saved PDF/PNG.
    """
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    # ------------------------------------------------------------------
    # Reconstruct the 5 test folds using the SAME split convention as the
    # training script (StratifiedKFold, 5 splits, shuffle, random_state=42).
    # y_true / y_prob are stored in original sample order, so we can recover
    # per-fold predictions by indexing with the fold test indices.
    # ------------------------------------------------------------------
    from sklearn.model_selection import StratifiedKFold
    N = len(y_true)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    fold_test_idx = [test_idx for _, test_idx in skf.split(np.zeros(N), y_true)]

    fold_results = {}
    for f, idx in enumerate(fold_test_idx, start=1):
        yt = y_true[idx]
        yp = y_prob[idx]
        fpr, tpr, _ = sk_metrics.roc_curve(yt, yp)
        precision, recall, _ = sk_metrics.precision_recall_curve(yt, yp)
        fold_results[f] = {
            'y_true': yt, 'y_prob': yp,
            'fpr': fpr, 'tpr': tpr,
            'roc_auc': sk_metrics.auc(fpr, tpr),
            'precision': precision, 'recall': recall,
            'pr_auc': sk_metrics.auc(recall, precision),
        }
        print(f"  Fold {f}: ROC-AUC={fold_results[f]['roc_auc']:.4f}, "
              f"PR-AUC={fold_results[f]['pr_auc']:.4f}")

    # ==================================================================
    # Figure: two panels side by side (combined)
    # ==================================================================
    fig, (ax_roc, ax_pr) = plt.subplots(
        1, 2, figsize=(6.8, 2.6), gridspec_kw={'wspace': 0.28})

    # ------------------------- ROC -------------------------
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

    # mean + std band (transparent, thin)
    ax_roc.fill_between(mean_fpr, np.maximum(mean_tpr - std_tpr, 0),
                        np.minimum(mean_tpr + std_tpr, 1),
                        color='gray', alpha=0.15, zorder=1)
    ax_roc.plot(mean_fpr, mean_tpr, color='gray', lw=0.6, alpha=0.4,
                label=r'Mean (AUC = {:.3f} $\pm$ {:.3f})'.format(mean_auc, std_auc),
                zorder=2)

    # per-fold curves
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_roc.plot(r['fpr'], r['tpr'], lw=0.7, color=FOLD_COLORS[fnum - 1],
                    label=f'Fold {fnum} ({r["roc_auc"]:.3f})', zorder=3)

    ax_roc.plot([0, 1], [0, 1], 'k--', lw=0.5, alpha=0.3)  # diagonal
    ax_roc.set_xlabel('False Positive Rate', fontsize=10, fontweight='bold')
    ax_roc.set_ylabel('True Positive Rate', fontsize=10, fontweight='bold')
    ax_roc.legend(loc='upper right', fontsize=5.5, handlelength=1.2,
                  framealpha=0.95, bbox_to_anchor=(1.0, 0.95))
    ax_roc.set_title('(a) ROC Curve', fontweight='bold', fontsize=11, pad=8)
    ax_roc.set_xlim(-0.01, 1.01)
    ax_roc.set_ylim(-0.01, 1.01)
    ax_roc.spines['top'].set_visible(False)
    ax_roc.spines['right'].set_visible(False)

    # ---- ROC inset: zoom on the bending region (low FPR, high TPR) ----
    ax_inset_roc = ax_roc.inset_axes([0.55, 0.10, 0.38, 0.40])
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_inset_roc.plot(r['fpr'], r['tpr'], lw=0.6,
                          color=FOLD_COLORS[fnum - 1], zorder=3)
    ax_inset_roc.plot(mean_fpr, mean_tpr, color='gray', lw=0.5, alpha=0.4,
                      zorder=2)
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

    # zoom box + single connector line (bottom-right of box -> top-left of inset)
    _draw_zoom_box(ax_roc, inset_xlim, inset_ylim)
    _connect_inset(ax_roc, ax_inset_roc,
                   main_corner=(inset_xlim[1], inset_ylim[0]),
                   inset_corner=(0, 1))

    # ------------------------- PR -------------------------
    mean_recall = np.linspace(0, 1, 200)
    precs, pr_aucs = [], []
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        prec_i = np.interp(mean_recall, r['recall'][::-1], r['precision'][::-1])
        precs.append(prec_i)
        pr_aucs.append(r['pr_auc'])

    mean_prec = np.mean(precs, axis=0)
    std_prec = np.std(precs, axis=0)
    mean_pr_auc, std_pr_auc = np.mean(pr_aucs), np.std(pr_aucs)
    baseline = y_true.sum() / len(y_true)

    ax_pr.fill_between(mean_recall, np.maximum(mean_prec - std_prec, 0),
                       np.minimum(mean_prec + std_prec, 1),
                       color='gray', alpha=0.15, zorder=1)
    ax_pr.plot(mean_recall, mean_prec, color='gray', lw=0.6, alpha=0.4,
               label=r'Mean (AP = {:.3f} $\pm$ {:.3f})'.format(mean_pr_auc, std_pr_auc),
               zorder=2)

    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_pr.plot(r['recall'], r['precision'], lw=0.7,
                   color=FOLD_COLORS[fnum - 1],
                   label=f'Fold {fnum} ({r["pr_auc"]:.3f})', zorder=3)

    ax_pr.axhline(baseline, color='gray', ls='--', lw=0.5, alpha=0.3,
                  label=f'No Skill ({baseline:.2f})')

    ax_pr.set_xlabel('Recall', fontsize=10, fontweight='bold')
    ax_pr.set_ylabel('Precision', fontsize=10, fontweight='bold')
    leg_pr = ax_pr.legend(loc='lower left', fontsize=5.5, handlelength=1.2,
                          framealpha=0.95, bbox_to_anchor=(0, 0.48),
                          labelspacing=0.3, handletextpad=0.5)
    leg_pr.get_frame().set_height(0.12)
    ax_pr.set_title('(b) Precision-Recall Curve', fontweight='bold',
                    fontsize=11, pad=8)
    ax_pr.set_xlim(-0.01, 1.01)
    ax_pr.set_ylim(0.50, 1.01)
    ax_pr.spines['top'].set_visible(False)
    ax_pr.spines['right'].set_visible(False)

    # ---- PR inset: zoom on the high-recall bend region ----
    ax_inset_pr = ax_pr.inset_axes([0.12, 0.08, 0.38, 0.40])
    for fnum in sorted(fold_results):
        r = fold_results[fnum]
        ax_inset_pr.plot(r['recall'], r['precision'], lw=0.6,
                         color=FOLD_COLORS[fnum - 1], zorder=3)
    ax_inset_pr.plot(mean_recall, mean_prec, color='gray', lw=0.5, alpha=0.4,
                     zorder=2)
    ax_inset_pr.fill_between(mean_recall, np.maximum(mean_prec - std_prec, 0),
                             np.minimum(mean_prec + std_prec, 1),
                             color='gray', alpha=0.15, zorder=1)

    inset_pr_xlim = (0.60, 0.98)
    inset_pr_ylim = (0.78, 0.99)
    ax_inset_pr.set_xlim(inset_pr_xlim)
    ax_inset_pr.set_ylim(inset_pr_ylim)
    ax_inset_pr.set_xticks([0.65, 0.75, 0.85, 0.95])
    ax_inset_pr.set_xticklabels(['0.65', '0.75', '0.85', '0.95'], fontsize=5.5)
    ax_inset_pr.set_yticks([0.80, 0.85, 0.90, 0.95])
    ax_inset_pr.set_yticklabels(['0.80', '0.85', '0.90', '0.95'], fontsize=5.5)
    _style_inset(ax_inset_pr)

    # zoom box + connector (bottom-left of box -> top-right of inset)
    _draw_zoom_box(ax_pr, inset_pr_xlim, inset_pr_ylim)
    _connect_inset(ax_pr, ax_inset_pr,
                   main_corner=(inset_pr_xlim[0], inset_pr_ylim[0]),
                   inset_corner=(1, 1))

    # ------------------------- save -------------------------
    for fmt in ['pdf', 'png']:
        fig.savefig(output_dir / f'{name_prefix}.{fmt}')
    plt.close(fig)
    print(f"  Saved: {output_dir / name_prefix}.pdf/png")


def main():
    parser = argparse.ArgumentParser(
        description='Generate ROC/PR curves with inset zoom for ViT-CGR')
    parser.add_argument('--predictions', type=str, required=True,
                        help='Path to predictions.npz (keys: y_true, y_prob)')
    parser.add_argument('--output_dir', type=str, required=True)
    parser.add_argument('--name', type=str, default='fig_roc_pr')
    args = parser.parse_args()

    data = np.load(args.predictions)
    y_true = data['y_true'].astype(int)
    y_prob = data['y_prob'].astype(float)

    print(f"Loaded {len(y_true)} predictions "
          f"(pos={y_true.sum()}, neg={(y_true == 0).sum()})")

    plot_roc_pr(y_true, y_prob, args.output_dir, name_prefix=args.name)
    print("Done!")


if __name__ == '__main__':
    main()