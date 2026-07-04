"""
Merge CMI-9905 dataset and precompute CGR matrices for Vision Transformer.

Generates all_data.npz with:
    mirna: [N, 3, 64, 64] float32 - 3-channel CGR
    circ: [N, 1, 64, 64] float32 - 1-channel CGR
    labels: [N] int64 - binary labels
    kmer: scalar int64

Usage:
    python precompute_cgr.py --kmer 6
"""

import numpy as np
import pandas as pd
from pathlib import Path
import argparse
from tqdm import tqdm
import sys

# Add src to path
sys.path.insert(0, str(Path(__file__).parent))

from utils.cgr_model import mirna_to_cgr, circrna_to_cgr


def load_cmi9905(data_dir):
    """
    Load CMI-9905 dataset and merge all splits.

    Returns DataFrame with columns: MIRNA_ID, MRNA_ID, LABEL, MIRNA_SEQ, MRNA_SEQ
    """
    data_dir = Path(data_dir)

    def load_split(prefix):
        pos_path = data_dir / f"PositiveSample_{prefix}_9905.csv"
        neg_path = data_dir / f"NegativeSample_{prefix}_9905.csv"

        pos = pd.read_csv(pos_path, header=None, names=['MIRNA_ID', 'MRNA_ID'])
        neg = pd.read_csv(neg_path, header=None, names=['MIRNA_ID', 'MRNA_ID'])

        pos['LABEL'] = 1
        neg['LABEL'] = 0

        return pd.concat([pos, neg], ignore_index=True)

    # Load splits
    train = load_split("Train")
    val = load_split("Validation")
    test = load_split("Test")

    # Load sequence mappings
    mi_seq = pd.read_csv(data_dir / "miSequence_9905.csv", header=None)
    mi_seq.columns = ['MIRNA_ID', 'MIRNA_SEQ']

    circ_seq = pd.read_csv(data_dir / "circSequence_9905.csv", header=None)
    circ_seq.columns = ['MRNA_ID', 'MRNA_SEQ']

    # Merge sequences
    mi_seq['MIRNA_ID'] = mi_seq['MIRNA_ID'].astype(str)
    circ_seq['MRNA_ID'] = circ_seq['MRNA_ID'].astype(str)

    for i, df in enumerate([train, val, test]):
        df['MIRNA_ID'] = df['MIRNA_ID'].astype(str)
        df['MRNA_ID'] = df['MRNA_ID'].astype(str)
        df = df.merge(mi_seq, on='MIRNA_ID', how='left')
        df = df.merge(circ_seq, on='MRNA_ID', how='left')
        df['LABEL'] = df['LABEL'].astype(int)
        if i == 0:
            train = df
        elif i == 1:
            val = df
        else:
            test = df

    # Merge all splits
    all_data = pd.concat([train, val, test], ignore_index=True)
    print(f"Total samples: {len(all_data)}")
    print(f"  Train: {len(train)}, Val: {len(val)}, Test: {len(test)}")
    print(f"  Positive: {(all_data['LABEL']==1).sum()}, Negative: {(all_data['LABEL']==0).sum()}")

    # Drop rows with missing sequences
    before = len(all_data)
    all_data = all_data.dropna(subset=['MIRNA_SEQ', 'MRNA_SEQ'])
    print(f"  Dropped {before - len(all_data)} samples with missing sequences")

    return all_data


def compute_cgr(df, kmer=6, chunk_size=5000):
    """Convert sequences to CGR matrices."""
    s = 2 ** kmer
    bytes_per_sample = (3 * s * s + 1 * s * s) * 4
    peak_chunk_mem = chunk_size * bytes_per_sample / 1024 / 1024
    print(f"\nCGR matrix size: {s}x{s}")
    print(f"Peak memory per chunk: {peak_chunk_mem:.1f} MB")

    mirna_chunks = []
    circ_chunks = []
    all_labels = []
    failed = 0

    n_chunks = (len(df) + chunk_size - 1) // chunk_size

    for chunk_idx in range(n_chunks):
        start = chunk_idx * chunk_size
        end = min((chunk_idx + 1) * chunk_size, len(df))
        chunk_df = df.iloc[start:end]

        chunk_mirna = []
        chunk_circ = []

        for idx, row in tqdm(chunk_df.iterrows(), total=len(chunk_df),
                             desc=f"Chunk {chunk_idx+1}/{n_chunks}"):
            try:
                mirna_seq = str(row['MIRNA_SEQ'])
                circ_seq = str(row['MRNA_SEQ'])
                label = int(row['LABEL'])

                mirna_mat = mirna_to_cgr(mirna_seq, kmer)
                circ_mat = circrna_to_cgr(circ_seq, kmer)

                chunk_mirna.append(mirna_mat)
                chunk_circ.append(circ_mat)
                all_labels.append(label)
            except Exception as e:
                failed += 1
                if failed <= 3:
                    print(f"  Error at idx {idx}: {e}")

        if chunk_mirna:
            mirna_chunks.append(np.array(chunk_mirna, dtype=np.float32))
            circ_chunks.append(np.array(chunk_circ, dtype=np.float32))

        # Clean up
        del chunk_mirna, chunk_circ

    if failed > 0:
        print(f"\nWarning: {failed}/{len(df)} samples failed")

    mirna_arr = np.concatenate(mirna_chunks, axis=0)
    circ_arr = np.concatenate(circ_chunks, axis=0)
    label_arr = np.array(all_labels, dtype=np.int64)

    print(f"\nFinal shapes:")
    print(f"  miRNA CGR: {mirna_arr.shape}")
    print(f"  circRNA CGR: {circ_arr.shape}")
    print(f"  Labels: {label_arr.shape}")

    return mirna_arr, circ_arr, label_arr


def main():
    parser = argparse.ArgumentParser(description='Precompute CGR for Vision Transformer')
    parser.add_argument('--kmer', type=int, default=6, choices=[2, 3, 4, 5, 6, 7])
    parser.add_argument('--chunk_size', type=int, default=5000)
    parser.add_argument('--data_dir', type=str,
                        default=str(Path(__file__).parent.parent / 'database'))
    parser.add_argument('--output_dir', type=str,
                        default=str(Path(__file__).parent.parent / 'data' / 'precomputed'))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("=" * 60)
    print("Step 1: Loading CMI-9905 dataset")
    print("=" * 60)
    df = load_cmi9905(args.data_dir)

    print("\n" + "=" * 60)
    print(f"Step 2: Precomputing CGR (kmer={args.kmer})")
    print("=" * 60)
    mirna_arr, circ_arr, label_arr = compute_cgr(df, kmer=args.kmer, chunk_size=args.chunk_size)

    print("\n" + "=" * 60)
    print("Step 3: Saving to NPZ")
    print("=" * 60)
    output_path = output_dir / f'all_data_k{args.kmer}.npz'
    np.savez_compressed(output_path,
                        mirna=mirna_arr,
                        circ=circ_arr,
                        labels=label_arr,
                        kmer=args.kmer)
    print(f"Saved to: {output_path}")
    file_size = output_path.stat().st_size / 1024 / 1024
    print(f"File size: {file_size:.1f} MB")

    # Also save as all_data.npz (default for training scripts)
    default_path = output_dir / 'all_data.npz'
    if args.kmer == 6:
        import shutil
        shutil.copy(output_path, default_path)
        print(f"Also saved as: {default_path}")


if __name__ == '__main__':
    main()