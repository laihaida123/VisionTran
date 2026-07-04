"""
Data preparation script for VisionTransformer project.

Loads CMI-9905 from database/, merges sequences, saves TSV.

Usage:
    python data_preparation.py --output_dir ../data
"""

import pandas as pd
from pathlib import Path
import argparse
import sys

sys.path.insert(0, str(Path(__file__).parent))
from precompute_cgr import load_cmi9905


def main():
    parser = argparse.ArgumentParser(description='Prepare CMI-9905 TSV data')
    parser.add_argument('--data_dir', type=str,
                        default=str(Path(__file__).parent.parent / 'database'))
    parser.add_argument('--output_dir', type=str,
                        default=str(Path(__file__).parent.parent / 'data'))
    args = parser.parse_args()

    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    print("Loading and merging CMI-9905 dataset...")
    df = load_cmi9905(args.data_dir)

    # Save as TSV in standard format
    cols = {
        'MIRNA_ID': 'MIRNA_ID',
        'MRNA_ID': 'MRNA_ID',
        'LABEL': 'LABEL',
        'MIRNA_SEQ': 'MIRNA_SEQ',
        'MRNA_SEQ': 'MRNA_SEQ'
    }
    df_out = df.rename(columns=cols)[list(cols.values())]
    output_path = output_dir / 'cmi9905_all.tsv'
    df_out.to_csv(output_path, sep='\t', index=False)
    print(f"Saved {len(df_out)} samples to {output_path}")
    print(f"  Positive: {(df_out['LABEL']==1).sum()}, Negative: {(df_out['LABEL']==0).sum()}")


if __name__ == '__main__':
    main()