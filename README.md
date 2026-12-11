# EG3: Entity-Aspect Knowledge Objects for Vietnamese Medical Retrieval

Code, prompts and benchmarks for the paper

> Dai-Nghia Nguyen and Minh-Triet Tran. **Entity-Aspect Knowledge Objects Teach Multilingual Embedders Vietnamese Medical
> Terminology.** In *Proceedings of the International Conference on Agents and Artificial Intelligence (ICAART 2027)*,
> SCITEPRESS, 2027. Full paper, to appear.

Multilingual text embedders retrieve medical concepts well in English but much less well in Vietnamese: on the same
Vietnamese case vignettes, Qwen3-Embedding-4B ranks the correct disease far better when the candidate names are in English.
EG3 closes part of this gap by organizing Vietnamese medical study notes as **knowledge objects**, verbatim snippets keyed by
subject entity and one of 24 illness-script aspects, and by using the resulting entity × aspect grid to generate the anchors
for contrastive fine-tuning: aspect-targeted questions, entity names and patient narratives. The repository contains the
training recipe, the evaluation harness with its preregistered decision rules, the generation prompts, and four Vietnamese
benchmarks for case-to-diagnosis retrieval and aspect selection.

## Method

```
Vietnamese study notes ──► knowledge objects (entity, aspect, verbatim text)
                               │   entity: closed-vocabulary linker over section headings
                               │   aspect: LLM choice from a closed list of 24 fine aspects + management
                               ▼
                         entity × aspect grid ──► contrastive pairs (anchor, positive, hard negative)
                               │                     name → definition / fact · question → fact · template → fact
                               │                     fact → passage · symptom → sibling · narrative → disease
                               ▼
              LoRA fine-tuning of Qwen3-Embedding-4B (CachedMNRL inside Matryoshka, keyed batches)
```

* **Knowledge objects.** One to four consecutive source lines (at most 500 characters), copied without paraphrase so that
  every object can be cited back to its source. The 24 fine aspects follow the illness script and are grouped into six
  blocks: disease, mechanism, symptoms, course, diagnosis and tests; treatment is one coarse aspect
  ([`eg3/aspects.py`](eg3/aspects.py)).
* **Pairs.** Every hard negative differs from the positive in exactly one coordinate of the grid: same entity and a sibling
  aspect, or same aspect and another (preferably differential) entity. A keyed batch sampler keeps two rows of one entity out
  of the same batch, so in-batch negatives are never accidental siblings ([`docs/training_data.md`](docs/training_data.md)).
* **Training.** LoRA (rank 16, α 32) on all attention and MLP projections of Qwen3-Embedding-4B, CachedMNRL with in-batch and
  hard negatives inside a Matryoshka loss, batch 256, learning rate 1e-4, one epoch ([`configs/`](configs)).
* **Evaluation.** Rank-based metrics with paired bootstrap confidence intervals and three-outcome decision rules (gain /
  no gain / inconclusive, and a non-inferiority variant); test splits frozen before training and scored once
  ([`eg3/stats.py`](eg3/stats.py)).

## Main results

Levels (MRR) as reported in the paper. ViDx-ret: unweighted mean over its four sources, test split. DDXPlus-Vi: Test-2.

| model | ViDx-ret (test) | DDXPlus-Vi (Test-2) |
|---|---:|---:|
| Qwen3-Embedding-4B, raw | 0.405 | 0.667 |
| same-corpus baseline (LLM questions about the same passages) | 0.484 | 0.736 |
| KO (knowledge-object recipe) | **0.579** | 0.783 |
| KO+Dx (adds diagnostic pair types and a wider store) | n/a | **0.800** |

Preregistered paired comparisons (difference, 95 % bootstrap CI, outcome):

| comparison | benchmark | difference | outcome |
|---|---|---|---|
| KO − same-corpus baseline | ViDx-ret test | +0.095 [+0.066, +0.125] | gain |
| KO − same-corpus baseline | DDXPlus-Vi test | +0.047 [+0.035, +0.059] | gain |
| KO − raw 4B, Vietnamese-only cards | ViDx-ret dev | +0.103 [+0.069, +0.139] | gain |
| KO − raw 4B, English-only cards | ViDx-ret dev | +0.017 [−0.010, +0.043] | inconclusive |
| KO − KO without aspect-targeted questions | ViDisAspect test, hit@1 | +0.203 [+0.138, +0.267] | gain |
| KO+Dx − KO′ (seed 0) | DDXPlus-Vi Test-2 | +0.017 [+0.007, +0.026] | gain |
| KO+Dx − KO′ (seed 0) | DDXPlus-Vi Test-3 | +0.017 [+0.008, +0.026] | gain |
| KO 4B − raw Qwen3-Embedding-8B (exploratory) | ViDx-ret dev | +0.071 [+0.033, +0.110] | gain |

KO′ is KO retrained on the GPU type used for KO+Dx, so that hardware does not enter the difference. KO+Dx was
evaluated on the DDXPlus-Vi splits frozen before its training (n/a: not scored on that split). The paper reports the
ablations, the larger model, the soup of fine-tuned and base weights, and the query-translation alternative.

## Repository layout

```
eg3/
  aspects.py      aspect schema (24 fine aspects + management) and label parser
  train.py        fine-tuning (LoRA, CachedMNRL + Matryoshka, keyed batches)
  sampler.py      keyed no-duplicates batch sampler
  soup.py         uniform weight averaging of fine-tuned and base models
  encode.py       bi-encoder wrapper (query instruction, document splitting)
  lexical.py      BM25 and TF-IDF baselines
  ranking.py      gold rank, MRR, hit@k, nDCG@10, per-benchmark summaries
  evaluate.py     evaluation CLI
  stats.py        paired and stratified bootstrap, decision rules, TOST
  compare.py      paired comparison CLI
configs/          KO, KO′, KO+Dx and same-corpus baseline
prompts/          generation and translation prompts (see prompts/README.md)
benchmarks/       benchmark files and build scripts (see benchmarks/README.md)
docs/             training-data format
examples/         toy pairs for a smoke test
tests/            CPU unit tests
```

## Installation

```bash
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

The paper used Python 3.12, PyTorch 2.10 with CUDA 12.8, sentence-transformers 6.1 and transformers 5.20. Evaluating a 4B
model takes one 24 GB GPU; training used one 24 GB GPU for KO and one H100 for KO′ and KO+Dx.

## Benchmarks

| benchmark | task | queries | metric |
|---|---|---|---|
| ViDx-ret | Vietnamese case vignette → diagnosis card, four public English sources translated into Vietnamese | dev 369 · test 393 | macro MRR |
| DDXPlus-Vi | DDXPlus patient answers in Vietnamese → pathology, within the patient's differential list | dev 489 · test 1,986 · Test-2 1,972 · Test-3 1,957 | MRR |
| ViMedAQA-Aspect | question → passage of the right aspect among passages about the same entity | dev 2,208 · test 2,208 | hit@1 |
| ViDisAspect | disease + aspect question → section of a Vietnamese Wikipedia disease article | dev 231 · test 232 | hit@1 |

DDXPlus-Vi, the DDXPlus part of ViDx-ret and ViDisAspect are included in full. For the other sources the repository holds
identifiers, labels and alignments, and the build scripts that restore the text from the upstream releases:

```bash
python benchmarks/vimedaqa_aspect/build.py                              # ViMedAQA-Aspect from the Hugging Face Hub
python benchmarks/vidx_ret/build.py extract ...                         # ViDx-ret: see benchmarks/README.md
python benchmarks/ddxplus_vi/build.py --ddxplus-dir /path/to/ddxplus     # re-renders and verifies DDXPlus-Vi
```

Construction details, file formats, upstream checksums and licenses: [`benchmarks/README.md`](benchmarks/README.md).

## Evaluation

```bash
# a model from the Hugging Face Hub or a local directory
python -m eg3.evaluate --benchmark ddxplus-vi --split test2 --model Qwen/Qwen3-Embedding-4B --name raw4b
python -m eg3.evaluate --benchmark ddxplus-vi --split test2 --model models/KO_s0

# lexical and random baselines run on CPU
python -m eg3.evaluate --benchmark vidisaspect --split dev --model bm25 --device cpu

# paired comparison on the shared queries (B − A)
python -m eg3.compare runs/ddxplus-vi/test2/raw4b.jsonl runs/ddxplus-vi/test2/KO_s0.jsonl --metric mrr
python -m eg3.compare runs/vidx-ret/test/A.jsonl runs/vidx-ret/test/B.jsonl --metric mrr --stratify src   # ViDx-ret macro
```

Benchmarks: `ddxplus-vi`, `vidx-ret`, `vimedaqa-aspect`, `vidisaspect`, `vimedaqa-passage`. Each run writes one JSON line per
query (gold rank and metrics) and a summary next to it.

Protocol, as in the paper:

* Queries carry the model's retrieval instruction; documents are encoded without one. Documents longer than 1,500
  characters are split into parts whose vectors are summed and L2-normalized; inputs are limited to 512 tokens.
* The gold rank is one plus the number of candidates scoring strictly higher. Ties are broken by a fixed hash of the
  candidate id, so a constant scorer cannot gain from list order (ViMedAQA-Aspect keeps the candidate order, as in the paper).
* Paired bootstrap with 10,000 resamples (seed 20261018), 95 % percentile CI. *Gain*: lower bound > 0. *No gain*: upper bound
  < 0.005. *Inconclusive*: otherwise. Non-inferiority uses a margin of −0.01; equivalence (TOST) uses a 90 % CI within ±0.02.
  A comparison in which no query changes is reported as an alarm, not as a tie.
* For the ViDx-ret macro score, differences are resampled within each source and the four sources are weighted equally.

## Training

```bash
python -m eg3.train --config configs/ko.json --data /path/to/pairs --output models/KO_s0 --seed 0
python -m eg3.soup --models models/KO_s0 Qwen/Qwen3-Embedding-4B --output models/KO_soup
```

| config | model in the paper | pair types | rows | optimizer steps |
|---|---|---|---:|---:|
| `configs/ko.json` | KO | 7 knowledge-object pair types | 30,122 | 106 |
| `configs/ko_prime.json` | KO′ | same as KO | 30,122 | 106 |
| `configs/ko_dx.json` | KO+Dx | KO types, coverage types on a wider store, diagnostic types | 49,375 | 164 |
| `configs/baseline.json` | same-corpus baseline | LLM questions about passages of the same corpus | 13,126 | 100 |

`--data` is a directory with one JSONL file per pair type; the format is specified in
[`docs/training_data.md`](docs/training_data.md). Rows longer than the length cap are dropped and counted, never truncated, and
the LoRA weights are merged before saving. A CPU smoke test on toy data:

```bash
python -m eg3.train --config examples/toy_config.json --data examples/toy_pairs --output /tmp/eg3_smoke \
    --base-model Qwen/Qwen3-Embedding-0.6B --batch-size 4 --mini-batch-size 2 --max-steps 2 --device cpu
```

## Prompts

[`prompts/`](prompts) holds the exact templates for aspect labeling, aspect-targeted questions, patient narratives,
baseline questions, case vignettes, risk-factor quotes and translation, with the model, decoding settings and output schema
of each step ([`prompts/README.md`](prompts/README.md)). All generation used locally hosted open-weight models at
temperature 0 with JSON-schema-constrained output.

## Reproducibility

* The DDXPlus-Vi files and the DDXPlus part of ViDx-ret are re-rendered from the English DDXPlus release and compared with
  the released queries by `benchmarks/ddxplus_vi/build.py`.
* `benchmarks/vimedaqa_aspect/build.py` restores ViMedAQA-Aspect from the public release and checks every candidate list.
* On the released benchmarks the harness reproduces the per-query gold ranks of the paper's runs for the lexical baselines,
  and for a neural model re-run in bf16 on the same GPU type. Other hardware or float32 inference changes some near-tied ranks
  (between two GPU types we observed 39 of 1,972 changed
  ranks on DDXPlus-Vi Test-2, 0.001 MRR).
* Unit tests: `pytest tests`.

## Data availability

DDXPlus-derived data (CC BY 4.0) and ViDisAspect (from Vietnamese Wikipedia, CC BY-SA 4.0) are released in full; for the
other sources the repository provides identifiers, alignments and build scripts. The four Vietnamese medical knowledge packs
used to build the store are used with their rights holders' permission and are not redistributed, and neither are the
clinical records used for an internal evaluation in the paper.

## License

Copyright (c) 2026 Dai-Nghia Nguyen. Code is released under the [Apache License 2.0](LICENSE); see also [`NOTICE`](NOTICE).
Benchmark files keep the licenses of their sources: CC BY 4.0 for DDXPlus-derived files and CC BY-SA 4.0 for ViDisAspect;
see [`benchmarks/README.md`](benchmarks/README.md) for attribution.
We thank the authors of DDXPlus, MediQ, CRAFT-MD, MedQA, AgentClinic and ViMedAQA, and the contributors of Vietnamese
Wikipedia, for releasing their data.

## Citation

```bibtex
@inproceedings{nguyen2027eg3,
  title     = {Entity-Aspect Knowledge Objects Teach Multilingual Embedders Vietnamese Medical Terminology},
  author    = {Nguyen, Dai-Nghia and Tran, Minh-Triet},
  booktitle = {Proceedings of the International Conference on Agents and Artificial Intelligence (ICAART 2027)},
  publisher = {SCITEPRESS},
  year      = {2027},
  note      = {To appear}
}
```
