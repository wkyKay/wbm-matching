"""Fixed valid ELM Precision@10 for selecting Nakazawa training checkpoints."""
from __future__ import annotations

import numpy as np

from methods.nakazawa import nakazawa
from shared.common import make_retrieval_pool
from shared.exact_metrics import tie_keys


class NakazawaValidMonitor:
    def __init__(self, bundle, config):
        pool = make_retrieval_pool(bundle, config, "valid")
        self.gallery_ids = np.asarray(pool.gallery, dtype=np.int64)
        if len(self.gallery_ids) <= 10 or len(pool.queries) == 0:
            raise ValueError("Validation needs at least one query and ten non-self candidates")
        self.maps = bundle.maps
        self.batch_size = config.get("inference_batch_size", 8)
        self.classes = bundle.class_ids[self.gallery_ids]
        rows = {int(sample_id): row for row, sample_id in enumerate(self.gallery_ids)}
        self.query_rows = [rows[int(query_id)] for query_id in pool.queries]
        # The formal evaluator ranks by Hamming distance, SHA-256 key, then ID.
        # Cache the last two keys' joint rank once, independently of the checkpoint.
        self.tie_ranks = np.empty((len(pool.queries), len(self.gallery_ids)), dtype=np.int32)
        positions = np.arange(len(self.gallery_ids), dtype=np.int32)
        for i, query in enumerate(pool.queries):
            hashes = tie_keys(int(query), self.gallery_ids, seed=2026)
            self.tie_ranks[i, np.lexsort((self.gallery_ids, hashes))] = positions
        byte_values = np.arange(256, dtype=np.uint8)
        self.bit_counts = np.unpackbits(byte_values[:, None], axis=1).sum(axis=1).astype(np.uint8)

    def score(self, model, device):
        """Encode the full gallery with the same API and batch size as formal evaluation."""
        _, codes = nakazawa.encode_maps(model, self.maps, self.gallery_ids,
                                        batch_size=self.batch_size, device=device)
        return self.score_codes(codes)

    def score_codes(self, codes):
        """Accept one official 256-bit code per original ID in gallery_ids order."""
        codes = np.asarray(codes)
        n = len(self.gallery_ids)
        if codes.shape != (n, nakazawa.CODE_BITS) or not np.isin(codes, [0, 1]).all():
            raise ValueError("Expected one binary Nakazawa code for every valid gallery image")
        packed = np.packbits(codes.astype(np.uint8, copy=False), axis=1)
        hits = 0
        for q, tie_rank in zip(self.query_rows, self.tie_ranks):
            distances = self.bit_counts[packed ^ packed[q]].sum(axis=1, dtype=np.int32)
            distances[q] = nakazawa.CODE_BITS + 1
            # Unique integer keys preserve the full official order, even at a tied cutoff.
            keys = distances * n + tie_rank
            top = np.argpartition(keys, 9)[:10]
            hits += int(np.count_nonzero(self.classes[top] == self.classes[q]))
        count = len(self.query_rows)
        return {"valid_precision10": hits / (10 * count),
                "valid_top10_hits": hits, "valid_query_count": count}
