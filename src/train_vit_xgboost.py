"""
Train dual-branch Vision Transformer + XGBoost for circRNA-miRNA prediction.

Pipeline:
1. Load precomputed CGR data from .npz
2. Train dual-branch ViT to extract CLS embeddings
3. Use embeddings as features for XGBoost 5-fold CV
4. Evaluate and save results

Usage:
    python train_vit_xgboost.py --precomputed ../data/precomputed/all_data.npz --output_dir ../results/5fold_vit
"""

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader, SubsetRandomSampler
from pathlib import Path
import argparse
import sys
import json
import time
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import roc_auc_score, accuracy_score, precision_score, recall_score, f1_score, roc_curve
import xgboost as xgb
import warnings
warnings.filterwarnings('ignore')

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from core.vit_model import DualBranchViT


class CGRDataset(Dataset):
    """Dataset for precomputed CGR data."""
    def __init__(self, mirna, circ, labels):
        self.mirna = torch.FloatTensor(mirna)
        self.circ = torch.FloatTensor(circ)
        self.labels = torch.LongTensor(labels)

    def __len__(self):
        return len(self.labels)

    def __getitem__(self, idx):
        return self.mirna[idx], self.circ[idx], self.labels[idx]


def extract_embeddings(model, loader, device):
    """Extract CLS embeddings from ViT model."""
    model.eval()
    all_embeddings = []
    all_labels = []

    with torch.no_grad():
        for mirna, circ, labels in loader:
            mirna, circ = mirna.to(device), circ.to(device)
            emb = model(mirna, circ)
            all_embeddings.append(emb.cpu().numpy())
            all_labels.append(labels.numpy())

    embeddings = np.concatenate(all_embeddings, axis=0)
    labels = np.concatenate(all_labels, axis=0)
    return embeddings, labels


def train_epoch(model, loader, criterion, optimizer, device):
    """Train one epoch."""
    model.train()
    total_loss = 0
    correct = 0
    total = 0

    for mirna, circ, labels in loader:
        mirna, circ, labels = mirna.to(device), circ.to(device), labels.to(device)

        optimizer.zero_grad()
        emb = model(mirna, circ)

        # Use a linear classification head for auxiliary training
        # (to guide the CLS token to learn useful features)
        loss = criterion(emb, labels)

        loss.backward()
        optimizer.step()

        total_loss += loss.item()
        # Simple accuracy from embedding -> classifier
        preds = (emb[:, 0] > 0).long() if emb.shape[1] >= 1 else (emb.sum(dim=1) > 0).long()
        total += labels.size(0)

    return total_loss / len(loader)


class LinearProbe(nn.Module):
    """Temporary linear classifier for ViT training."""
    def __init__(self, input_dim):
        super().__init__()
        self.fc = nn.Linear(input_dim, 2)

    def forward(self, emb):
        return self.fc(emb)


def train_vit(precomputed_path, output_dir, kmer=6,
              embed_dim=256, depth=6, num_heads=8,
              batch_size=128, epochs=30, lr=1e-4,
              device='cuda', num_gpus=4):
    """Train ViT to extract embeddings."""

    print("=" * 60)
    print("Loading precomputed CGR data...")
    print("=" * 60)
    data = np.load(precomputed_path, mmap_mode='r')
    mirna = data['mirna']  # [N, 3, 64, 64]
    circ = data['circ']    # [N, 1, 64, 64]
    labels = data['labels']  # [N]
    print(f"  miRNA: {mirna.shape}")
    print(f"  circRNA: {circ.shape}")
    print(f"  Labels: {labels.shape}, pos={(labels==1).sum()}, neg={(labels==0).sum()}")

    N = len(labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    fold_results = []
    all_embeddings = None
    all_labels = None

    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(N), labels)):
        print(f"\n{'=' * 60}")
        print(f"Fold {fold + 1}/5")
        print(f"{'=' * 60}")

        # Split: train (90% of train_idx for training, 10% for val)
        train_labels = labels[train_idx]
        inner_skf = StratifiedKFold(n_splits=10, shuffle=True, random_state=42)
        inner_train_idx, val_idx = next(iter(inner_skf.split(np.zeros(len(train_idx)), train_labels)))
        inner_train_idx = train_idx[inner_train_idx]
        val_idx = train_idx[val_idx]

        print(f"  Train: {len(inner_train_idx)}, Val: {len(val_idx)}, Test: {len(test_idx)}")

        # Create datasets
        train_dataset = CGRDataset(mirna[inner_train_idx], circ[inner_train_idx], labels[inner_train_idx])
        val_dataset = CGRDataset(mirna[val_idx], circ[val_idx], labels[val_idx])
        test_dataset = CGRDataset(mirna[test_idx], circ[test_idx], labels[test_idx])

        train_loader = DataLoader(train_dataset, batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True)
        val_loader = DataLoader(val_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)
        test_loader = DataLoader(test_dataset, batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True)

        # Initialize model
        model = DualBranchViT(
            img_size=2**kmer, patch_size=8,
            embed_dim=embed_dim, depth=depth,
            num_heads=num_heads, drop=0.1
        )
        linear_probe = LinearProbe(embed_dim * 2)

        # Multi-GPU
        if torch.cuda.device_count() > 1 and num_gpus > 1:
            model = nn.DataParallel(model, device_ids=list(range(min(num_gpus, torch.cuda.device_count()))))
        model = model.to(device)
        linear_probe = linear_probe.to(device)

        # Optimizer
        optimizer = optim.AdamW(list(model.parameters()) + list(linear_probe.parameters()),
                                lr=lr, weight_decay=1e-4)
        criterion = nn.CrossEntropyLoss()
        scheduler = optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

        # Training loop
        best_val_loss = float('inf')
        best_model_state = None
        patience = 5
        patience_counter = 0

        for epoch in range(epochs):
            model.train()
            linear_probe.train()
            total_loss = 0

            for mirna_b, circ_b, label_b in train_loader:
                mirna_b, circ_b, label_b = mirna_b.to(device), circ_b.to(device), label_b.to(device)

                optimizer.zero_grad()
                emb = model(mirna_b, circ_b)
                if isinstance(model, nn.DataParallel):
                    emb = model.module(mirna_b, circ_b)
                else:
                    emb = model(mirna_b, circ_b)

                logits = linear_probe(emb)
                loss = criterion(logits, label_b)
                loss.backward()
                optimizer.step()
                total_loss += loss.item()

            # Validation
            model.eval()
            linear_probe.eval()
            val_loss = 0
            val_correct = 0
            val_total = 0

            with torch.no_grad():
                for mirna_b, circ_b, label_b in val_loader:
                    mirna_b, circ_b, label_b = mirna_b.to(device), circ_b.to(device), label_b.to(device)
                    if isinstance(model, nn.DataParallel):
                        emb = model.module(mirna_b, circ_b)
                    else:
                        emb = model(mirna_b, circ_b)
                    logits = linear_probe(emb)
                    val_loss += criterion(logits, label_b).item()
                    preds = logits.argmax(dim=1)
                    val_correct += (preds == label_b).sum().item()
                    val_total += label_b.size(0)

            val_loss /= len(val_loader)
            val_acc = val_correct / val_total
            scheduler.step()

            if (epoch + 1) % 5 == 0:
                print(f"  Epoch {epoch+1}/{epochs}: train_loss={total_loss/len(train_loader):.4f}, "
                      f"val_loss={val_loss:.4f}, val_acc={val_acc:.4f}")

            if val_loss < best_val_loss:
                best_val_loss = val_loss
                if isinstance(model, nn.DataParallel):
                    best_model_state = model.module.state_dict()
                else:
                    best_model_state = model.state_dict()
                patience_counter = 0
            else:
                patience_counter += 1
                if patience_counter >= patience:
                    print(f"  Early stopping at epoch {epoch+1}")
                    break

        # Load best model
        if isinstance(model, nn.DataParallel):
            model.module.load_state_dict(best_model_state)
        else:
            model.load_state_dict(best_model_state)

        # Extract embeddings for test set
        print("  Extracting embeddings...")
        test_emb, test_lbl = extract_embeddings(
            model.module if isinstance(model, nn.DataParallel) else model,
            test_loader, device
        )

        # Save embeddings for this fold
        if all_embeddings is None:
            all_embeddings = test_emb
            all_labels = test_lbl
        else:
            all_embeddings = np.vstack([all_embeddings, test_emb])
            all_labels = np.concatenate([all_labels, test_lbl])

        # Save fold model
        fold_dir = Path(output_dir) / f'fold_{fold+1}'
        fold_dir.mkdir(parents=True, exist_ok=True)
        torch.save({
            'model_state': best_model_state,
            'embed_dim': embed_dim,
            'kmer': kmer,
        }, fold_dir / 'vit_model.pt')

        # Save fold embeddings
        np.savez(fold_dir / 'embeddings.npz',
                 embeddings=test_emb, labels=test_lbl)

        print(f"  Fold {fold+1} embeddings: {test_emb.shape}")

    print(f"\n{'=' * 60}")
    print(f"All embeddings collected: {all_embeddings.shape}")
    print(f"{'=' * 60}")

    # Save all embeddings
    np.savez(Path(output_dir) / 'all_embeddings.npz',
             embeddings=all_embeddings, labels=all_labels)

    return all_embeddings, all_labels


def train_xgboost(embeddings, labels, output_dir, embed_dim=256, depth=6, num_heads=8):
    """Train XGBoost on ViT embeddings with 5-fold CV."""
    print("\n" + "=" * 60)
    print("XGBoost Classification on ViT Embeddings")
    print("=" * 60)

    N = len(labels)
    skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

    all_preds = np.zeros(N)
    all_probs = np.zeros(N)
    fold_metrics = []

    for fold, (train_idx, test_idx) in enumerate(skf.split(np.zeros(N), labels)):
        print(f"\nFold {fold + 1}/5")

        X_train, X_test = embeddings[train_idx], embeddings[test_idx]
        y_train, y_test = labels[train_idx], labels[test_idx]

        # Calculate scale_pos_weight
        neg_count = (y_train == 0).sum()
        pos_count = (y_train == 1).sum()
        scale_pos_weight = neg_count / max(pos_count, 1)

        model = xgb.XGBClassifier(
            n_estimators=500,
            max_depth=6,
            learning_rate=0.05,
            subsample=0.8,
            colsample_bytree=0.8,
            scale_pos_weight=scale_pos_weight,
            eval_metric='auc',
            early_stopping_rounds=30,
            random_state=42,
            n_jobs=8,
            verbosity=0,
            use_label_encoder=False
        )

        # Split train into train/val for early stopping
        inner_skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
        inner_train_idx, val_idx = next(iter(inner_skf.split(X_train, y_train)))
        X_inner_train, X_val = X_train[inner_train_idx], X_train[val_idx]
        y_inner_train, y_val = y_train[inner_train_idx], y_train[val_idx]

        model.fit(
            X_inner_train, y_inner_train,
            eval_set=[(X_val, y_val)],
            verbose=False
        )

        y_pred = model.predict(X_test)
        y_prob = model.predict_proba(X_test)[:, 1]

        all_preds[test_idx] = y_pred
        all_probs[test_idx] = y_prob

        metrics = {
            'fold': fold + 1,
            'auc': roc_auc_score(y_test, y_prob),
            'accuracy': accuracy_score(y_test, y_pred),
            'precision': precision_score(y_test, y_pred),
            'recall': recall_score(y_test, y_pred),
            'f1': f1_score(y_test, y_pred)
        }
        fold_metrics.append(metrics)
        print(f"  AUC={metrics['auc']:.4f}, Acc={metrics['accuracy']:.4f}, "
              f"Prec={metrics['precision']:.4f}, Rec={metrics['recall']:.4f}, "
              f"F1={metrics['f1']:.4f}")

    # Aggregate results
    df_metrics = pd.DataFrame(fold_metrics)
    print(f"\n{'=' * 60}")
    print("5-Fold CV Results (XGBoost on ViT embeddings)")
    print(f"{'=' * 60}")
    for col in ['auc', 'accuracy', 'precision', 'recall', 'f1']:
        mean_val = df_metrics[col].mean()
        std_val = df_metrics[col].std()
        print(f"  {col.upper()}: {mean_val:.4f} ± {std_val:.4f}")

    # Save results
    # Determine embed_dim from embedding shape (last dim), fall back to 512
    actual_embed_dim = embeddings.shape[-1] if embeddings.ndim >= 2 else 512

    results = {
        'model': 'ViT + XGBoost',
        'embed_dim': actual_embed_dim,
        'depth': depth,
        'num_heads': num_heads,
        'fold_metrics': fold_metrics,
        'mean_auc': float(df_metrics['auc'].mean()),
        'std_auc': float(df_metrics['auc'].std()),
        'mean_accuracy': float(df_metrics['accuracy'].mean()),
        'std_accuracy': float(df_metrics['accuracy'].std()),
        'mean_f1': float(df_metrics['f1'].mean()),
        'std_f1': float(df_metrics['f1'].std()),
        'timestamp': time.strftime('%Y-%m-%d %H:%M:%S')
    }

    with open(Path(output_dir) / 'results.json', 'w') as f:
        json.dump(results, f, indent=2)

    # Save predictions
    np.savez(Path(output_dir) / 'predictions.npz',
             y_true=labels, y_pred=all_preds, y_prob=all_probs)

    print(f"\nResults saved to {output_dir}")

    return results, all_probs, all_preds


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description='Train ViT + XGBoost')
    parser.add_argument('--precomputed', type=str, required=True,
                        help='Path to precomputed .npz file')
    parser.add_argument('--output_dir', type=str, default='../results/5fold_vit')
    parser.add_argument('--kmer', type=int, default=6)
    parser.add_argument('--embed_dim', type=int, default=256, help='ViT embedding dimension')
    parser.add_argument('--depth', type=int, default=6, help='ViT depth (num transformer blocks)')
    parser.add_argument('--num_heads', type=int, default=8, help='ViT attention heads')
    parser.add_argument('--batch_size', type=int, default=128)
    parser.add_argument('--epochs', type=int, default=30, help='ViT training epochs')
    parser.add_argument('--lr', type=float, default=1e-4)
    parser.add_argument('--device', type=str, default='cuda')
    parser.add_argument('--num_gpus', type=int, default=4)
    parser.add_argument('--vit_only', action='store_true',
                        help='Only extract embeddings, skip XGBoost')
    parser.add_argument('--xgb_only', action='store_true',
                        help='Skip ViT training, load existing embeddings')
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    device = args.device if torch.cuda.is_available() else 'cpu'
    print(f"Device: {device}")
    print(f"GPUs available: {torch.cuda.device_count()}")

    # Save config
    with open(output_dir / 'config.json', 'w') as f:
        config = vars(args)
        config['device'] = device
        json.dump(config, f, indent=2)

    if not args.xgb_only:
        # Step 1: Train ViT and extract embeddings
        embeddings, labels = train_vit(
            precomputed_path=args.precomputed,
            output_dir=output_dir,
            kmer=args.kmer,
            embed_dim=args.embed_dim,
            depth=args.depth,
            num_heads=args.num_heads,
            batch_size=args.batch_size,
            epochs=args.epochs,
            lr=args.lr,
            device=device,
            num_gpus=args.num_gpus
        )
    else:
        # Load existing embeddings
        print("Loading existing embeddings...")
        emb_data = np.load(output_dir / 'all_embeddings.npz')
        embeddings = emb_data['embeddings']
        labels = emb_data['labels']
        print(f"Loaded embeddings: {embeddings.shape}")

    if not args.vit_only:
        # Step 2: XGBoost classification
        results, probs, preds = train_xgboost(embeddings, labels, output_dir,
                                                embed_dim=args.embed_dim,
                                                depth=args.depth,
                                                num_heads=args.num_heads)
    else:
        results = None