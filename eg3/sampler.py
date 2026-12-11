"""Keyed batch sampler: no two rows of the same entity in one batch.

With an in-batch-negatives loss, any other object of the anchor's entity that lands in the same batch becomes a false
negative. The sampler extends the no-duplicates sampler of sentence-transformers in two ways:

* **Integer label (entity key).** The key is added to the sampler's private copy of the dataset as a string
  ``§ekey§<k>``, so the parent's rule (no repeated value across any column within a batch) also forbids a repeated key.
* **List label** ``[anchor class, negative class 1, negative class 2, negative class 3]`` (−1 = empty), used by the
  diagnostic rows of KO+Dx. Batches are built greedily: no two rows share an anchor class, no row's hard negative is
  another row's anchor class, and no anchor or positive text repeats. Repeated negatives across rows are allowed. Only
  full batches are emitted, so an epoch can end before every row is used.

The loss ignores the label column; it only steers batching.
"""
from __future__ import annotations

try:
    from sentence_transformers.base.sampler import NoDuplicatesBatchSampler as _NoDuplicates
except ImportError:  # older sentence-transformers layout
    from sentence_transformers.sampler import NoDuplicatesBatchSampler as _NoDuplicates


class KeyedNoDuplicatesBatchSampler(_NoDuplicates):
    def __init__(self, dataset, batch_size, drop_last, valid_label_columns=None, generator=None, seed=0, **kw):
        super().__init__(dataset, batch_size=batch_size, drop_last=drop_last, valid_label_columns=valid_label_columns,
                         generator=generator, seed=seed, **kw)
        self.labels = list(dataset["label"]) if "label" in dataset.column_names else None
        self.entity_aware = bool(self.labels) and isinstance(self.labels[0], (list, tuple))
        if "label" in dataset.column_names and not self.entity_aware:
            self.dataset = self.dataset.add_column("ekey", [f"§ekey§{k}" for k in dataset["label"]])

    def __iter__(self):
        if not self.entity_aware:
            yield from super().__iter__()
            return
        import torch
        if self.generator is not None and self.seed is not None:
            self.generator.manual_seed(self.seed + self.epoch)
        order = torch.randperm(len(self.labels), generator=self.generator).tolist()
        anchors, positives = self.dataset["anchor"], self.dataset["positive"]
        remaining = order
        while remaining:
            batch, akeys, nkeys, texts, rest = [], set(), set(), set(), []
            for i in remaining:
                a, negs = self.labels[i][0], {x for x in self.labels[i][1:] if x >= 0}
                if (len(batch) < self.batch_size and a not in akeys and a not in nkeys and not (negs & akeys)
                        and anchors[i] not in texts and positives[i] not in texts):
                    batch.append(i)
                    akeys.add(a)
                    nkeys |= negs
                    texts.update((anchors[i], positives[i]))
                else:
                    rest.append(i)
            if len(batch) < self.batch_size:
                if batch and not self.drop_last:
                    yield batch
                return
            yield batch
            remaining = rest
