"""
Classifier comparison on pre-extracted ViT embeddings.

Trains XGBoost, Random Forest, and SVM on the same ViT embeddings
with 5-fold CV and compares results.

Usage:
    python classifier_comparison.py --embeddings ../results/5fold_vit/all_embeddings.npz --output_dir ../results/5fold_vit/comparison
"""

import numpy as np
import pandas as pd
import json
import time
from pathlib import Path
import argparse
import warnings
warnings.filterwarnings('ignore')

from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import (roc_auc_score, accuracy_score,
                             precision_score, recall_score, f1_score)

from sklearn.svm import SVC
from sklearn.ensemble import RandomForestClassifier
import xgboost as xgb


def train_and_evaluate(clf, clf_name, embeddings, labels, nfold=5):
    """Run stratified k-fold CV for a classifier."""
    skf = StratifiedKFold(n_splits=nfold, shuffle=True, random_state=42)
    N = len(labels)

    all_probs = np.zeros(N)
    all_preds = np.zeros(N)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(N), labels)):
        X_train, X_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        # For SVM, subsample training data if too large
        if clf_name == 'SVM' and len(X_train) > 10000:
            from sklearn.model_selection import train_test_split
            X_train, _, y_train, _ = train_test_split(
                X_train, y_train, train_size=10000,
                stratify=y_train, random_state=42)

        clf.fit(X_train, y_train)

        y_pred = clf.predict(X_test)
        y_prob = clf.predict_proba(X_test)[:, 1]

        all_preds[test_idx] = y_pred
        all_probs[test_idx] = y_prob

        metrics = {
            'fold': fold + 1,
            'auc': float(roc_auc_score(y_test, y_prob)),
            'accuracy': float(accuracy_score(y_test, y_pred)),
            'precision': float(precision_score(y_test, y_pred)),
            'recall': float(recall_score(y_test, y_pred)),
            'f1': float(f1_score(y_test, y_pred))
        }
        fold_metrics.append(metrics)
        print(f"  Fold {fold+1}: AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}, F1={metrics['f1']:.4f}")

    # Aggregate
    df = pd.DataFrame(fold_metrics)
    results = {
        'classifier': clf_name,
        'fold_metrics': fold_metrics,
        'mean_auc': float(df['auc'].mean()),
        'std_auc': float(df['auc'].std()),
        'mean_accuracy': float(df['accuracy'].mean()),
        'std_accuracy': float(df['accuracy'].std()),
        'mean_f1': float(df['f1'].mean()),
        'std_f1': float(df['f1'].std()),
    }
    return results, all_probs, all_preds


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument('--embeddings', type=str, required=True)
    parser.add_argument('--output_dir', type=str, default='../results/5fold_vit/comparison')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading embeddings...")
    data = np.load(args.embeddings)
    embeddings = data['embeddings']
    labels = data['labels']
    print(f"  Embeddings: {embeddings.shape}, Labels: {labels.shape}")

    # Define classifiers
    classifiers = {
        'XGBoost': xgb.XGBClassifier(
            n_estimators=500, max_depth=6, learning_rate=0.05,
            subsample=0.8, colsample_bytree=0.8,
            eval_metric='auc', random_state=42, n_jobs=8, verbosity=0,
            use_label_encoder=False
        ),
        'RandomForest': RandomForestClassifier(
            n_estimators=500, max_depth=12,
            min_samples_split=5, min_samples_leaf=2,
            n_jobs=8, random_state=42
        ),
        'SVM': SVC(
            kernel='rbf', C=1.0, gamma='scale',
            probability=True, random_state=42
        ),
    }

    all_results = {}
    comparison = []

    for clf_name, clf in classifiers.items():
        print(f"\n{'='*60}")
        print(f"Classifier: {clf_name}")
        print(f"{'='*60}")
        t0 = time.time()
        results, probs, preds = train_and_evaluate(clf, clf_name, embeddings, labels)
        t = time.time() - t0

        all_results[clf_name] = results

        print(f"\n  {clf_name} Results (5-fold CV):")
        print(f"  AUC:      {results['mean_auc']:.4f} ± {results['std_auc']:.4f}")
        print(f"  Accuracy: {results['mean_accuracy']:.4f} ± {results['std_accuracy']:.4f}")
        print(f"  F1:       {results['mean_f1']:.4f} ± {results['std_f1']:.4f}")
        print(f"  Time:     {t:.1f}s")

        comparison.append({
            'classifier': clf_name,
            'auc': f"{results['mean_auc']:.4f} ± {results['std_auc']:.4f}",
            'accuracy': f"{results['mean_accuracy']:.4f} ± {results['std_accuracy']:.4f}",
            'f1': f"{results['mean_f1']:.4f} ± {results['std_f1']:.4f}",
            'time_seconds': round(t, 1)
        })

        # Save per-classifier results
        np.savez(output_dir / f'{clf_name.lower()}_predictions.npz',
                 y_true=labels, y_pred=preds, y_prob=probs)

    # Save all results
    summary = {
        'task': 'Classifier Comparison on ViT Embeddings',
        'n_samples': len(labels),
        'embed_dim': embeddings.shape[1],
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S'),
        'comparison': comparison,
        'detailed': {k: {kk: vv for kk, vv in v.items() if kk != 'fold_metrics'}
                     for k, v in all_results.items()}
    }

    with open(output_dir / 'comparison_results.json', 'w') as f:
        json.dump(summary, f, indent=2)

    # Print comparison table
    print(f"\n{'='*60}")
    print("Classifier Comparison Summary")
    print(f"{'='*60}")
    print(f"{'Classifier':<15} {'AUC':<18} {'Accuracy':<18} {'F1':<18}")
    print("-" * 70)
    for row in comparison:
        print(f"{row['classifier']:<15} {row['auc']:<18} {row['accuracy']:<18} {row['f1']:<18}")


if __name__ == '__main__':
    main()