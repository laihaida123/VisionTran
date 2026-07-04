"""
CGR (Chaos Game Representation) for DNA/RNA sequences.

Adapted from miCGR project. Generates 2D frequency/location matrices
from nucleotide sequences for use with Vision Transformer.

Source: https://github.com/dognjen/chaos-game-representation
"""

import numpy as np
import re


class CGRModel:
    """
    Chaos Game Representation (CGR) for DNA/RNA sequences.

    Args:
        kmer: k-mer length (determines matrix size: 2^kmer x 2^kmer)
        mode: "DNA" or "RNA"
    """

    def __init__(self, kmer, mode):
        self.k = kmer
        self.s = 2 ** kmer
        if mode == "DNA":
            self.bases = ["A", "C", "G", "T"]
        elif mode == "RNA":
            self.bases = ["A", "C", "G", "U"]
        self.combinations = list(self.cartesian([self.bases] * self.k))

    def cartesian(self, nucleotides):
        if not nucleotides:
            yield ""
        else:
            for a in nucleotides[0]:
                for b in self.cartesian(nucleotides[1:]):
                    yield a + b

    def uniq_sub_seq(self, sequence, sub_len):
        oset = set()
        for i in range(len(sequence) - sub_len):
            oset.add(sequence[i:(i + sub_len)])
        return oset

    def count(self, sequence, sub_seq):
        ss = re.compile('(?={})'.format(sub_seq))
        return len(re.findall(ss, sequence))

    def location(self, sequence, sub_seq, denominator=30):
        idx_lst = []
        idx = sequence.find(sub_seq)
        while idx != -1:
            idx_lst.append(idx)
            idx = sequence.find(sub_seq, idx + 1)
        if len(idx_lst) > 0:
            return denominator - sum(idx_lst) / len(idx_lst)
        else:
            return 0

    def k_mer_probability(self, sequence, emphasized_seqs=[], fold=0):
        probabilities = dict()
        n = 0
        sub_seqs = self.uniq_sub_seq(sequence, self.k)
        for s in emphasized_seqs:
            n += self.count(sequence, s) * (fold - 1)
        for sub_seq in sub_seqs:
            if sub_seq in emphasized_seqs:
                probabilities[sub_seq] = self.count(sequence, sub_seq) * fold / float(
                    len(sequence) - len(sub_seq) + 1 + n)
            else:
                probabilities[sub_seq] = self.count(sequence, sub_seq) / float(
                    len(sequence) - len(sub_seq) + 1 + n)
        return probabilities

    def k_mer_location(self, sequence, denominator=30):
        locations = dict()
        sub_seqs = self.uniq_sub_seq(sequence, self.k)
        for sub_seq in sub_seqs:
            locations[sub_seq] = self.location(sequence, sub_seq, denominator) / float(denominator)
        return locations

    def k_mer_mapping(self, bases):
        mappings = dict()
        for b in bases:
            mappings[b] = b
        return mappings

    def fill_matrix_by_sub_seq(self, sub_seq, row, column):
        for b in sub_seq:
            if b in ['A', 'C']:
                row = row[:len(row) // 2]
            else:
                row = row[len(row) // 2:]
            if b in ['A', 'T', 'U']:
                column = column[:len(column) // 2]
            else:
                column = column[len(column) // 2:]
        self.mat[column[0]][row[0]] = self.ver[sub_seq]

    def fill_matrix(self, fill_dict):
        for sub_seq in fill_dict.keys():
            self.fill_matrix_by_sub_seq(sub_seq,
                                        [int(i) for i in range(self.s)],
                                        [int(j) for j in range(self.s)])

    def get_mapping_matrix(self):
        self.ver = self.k_mer_mapping(self.combinations)
        self.mat = np.array([['0' * self.k for i in range(self.s)] for j in range(self.s)])
        self.fill_matrix(self.ver)
        return self.mat

    def run(self, sequence, emphasized_seqs=[], fold=0, fill_type="prob", denominator=30):
        """
        Generate CGR matrix for a sequence.

        Args:
            sequence: DNA/RNA sequence
            emphasized_seqs: sequences to emphasize (optional)
            fold: emphasis fold (optional)
            fill_type: "prob" for probability, "idx" for location-based
            denominator: denominator for location calculation

        Returns:
            numpy array of shape (2^kmer, 2^kmer)
        """
        sequence = sequence.upper().replace("N", "")
        self.mat = np.array([[0.0 for i in range(self.s)] for j in range(self.s)])
        if fill_type == "prob":
            self.ver = self.k_mer_probability(sequence,
                                              emphasized_seqs=emphasized_seqs, fold=fold)
        elif fill_type == "idx":
            self.ver = self.k_mer_location(sequence, denominator=denominator)
        self.fill_matrix(self.ver)
        return self.mat


# ========== Helper functions for miRNA/circRNA encoding ==========

def mirna_to_cgr(mirna_sequence, kmer=6):
    """
    Convert miRNA to 3-channel CGR (float32).

    Channel 1: Full miRNA sequence CGR (k-mer probability)
    Channel 2: Seed region (pos 1-8) CGR (k-mer probability)
    Channel 3: Full miRNA sequence CGR (k-mer location index)
    """
    cgr = CGRModel(kmer=kmer, mode="RNA")
    mat_1 = cgr.run(mirna_sequence)
    mat_2 = cgr.run(mirna_sequence[1:8])
    mat_3 = cgr.run(mirna_sequence, fill_type='idx', denominator=30)
    return np.stack([mat_1, mat_2, mat_3]).astype(np.float32)


def circrna_to_cgr(circrna_sequence, kmer=6):
    """
    Convert circRNA to 1-channel CGR (float32).

    Channel 1: Full circRNA CTS sequence CGR (k-mer probability)
    """
    cgr = CGRModel(kmer=kmer, mode="RNA")
    mat = cgr.run(circrna_sequence)
    return mat[np.newaxis, :, :].astype(np.float32)