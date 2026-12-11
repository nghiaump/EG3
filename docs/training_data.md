# Training data format

The knowledge store and the training pairs of the paper are built from licensed Vietnamese medical study material and are
not redistributed. This page specifies the format that `eg3.train` reads, so that the recipe can be applied to another
store. `examples/toy_pairs/` contains a small hand-written instance.

## Knowledge objects

A knowledge object is a short span of source text (1–4 lines, at most 500 characters) with two coordinates:

| field | meaning |
|---|---|
| `entity` | the subject entity, linked with a closed dictionary (exact or alias match; the code decides) |
| `aspect` | one of the 24 fine aspects or `management` (`eg3/aspects.py`), chosen by an LLM from a closed list (`prompts/aspect_labeling.txt`) |
| `text` | the span itself, unchanged |

Objects of one source chunk that share an entity but differ in aspect are *siblings*. Ten percent of the entities (by hash)
are held out and never used for training.

## Rows

`--data` is a directory with one JSONL file per pair type; the file stem is the pair-type name used in the configuration.

| column | required | meaning |
|---|---|---|
| `anchor` | yes | query side |
| `positive` | yes | document side |
| `negative`, `negative_2`, `negative_3` | no | hard negatives; a column is used only if every row of the file has it |
| `task` | yes | `qa` (asymmetric: query instruction on the anchor, bare documents) or `sym` (document ↔ document: the symmetric instruction on both sides) |
| `ekey` | for keyed batching | entity key of the row; no two rows with the same key share a batch |
| `ecls`, `ncls` | diagnostic rows | anchor class and hard-negative classes (up to three); a batch never holds two rows of one class, nor a row whose hard negative is another row's anchor class |

Rows longer than `max_seq_length` tokens on either side (instruction included) are dropped and counted, never truncated.

## Pair types of the KO recipe

Every hard negative differs from the positive in exactly one coordinate: same entity and another aspect (sibling), or same
aspect and another entity (a differential diagnosis when one is known, otherwise any other entity).

| pair type | `task` | anchor | positive | hard negative |
|---|---|---|---|---|
| `T1a` name → definition | `qa` | entity name or alias | its definition object | definition of another (differential) entity |
| `T1b` name → fact | `qa` | entity name or alias | a non-definition object | sibling aspect of the same entity, or same aspect of another entity |
| `T2g` question → fact | `qa` | LLM question, lookup or patient voice (`prompts/aspect_questions.txt`) | the source object | as `T1b` |
| `T2t` template query → fact | `qa` | template "⟨aspect⟩ ⟨entity⟩" | an object of that cell | as `T1b` |
| `T3` fact → passage | `sym` | object text | free passage of the same cell | free passage, same aspect, other entity |
| `T4` symptom → sibling symptom | `sym` | symptom-type object | sibling object, same entity | same aspect, other entity |
| `T6` narrative → disease | `qa` | LLM patient narrative without the disease name (`prompts/patient_narratives.txt`) | entity card (name and definition) | card of a differential entity (else a random one) |

A false-negative filter resamples a hard negative up to three times when a cross-encoder (bge-reranker-v2-m3) scores it
above 0.95 of the positive, and drops the row otherwise.

KO+Dx (`configs/ko_dx.json`) adds coverage pairs of the same forms on a widened store and diagnostic pairs (case vignettes,
narratives, quoted findings and quoted risk factors, each to the disease card) whose rows carry `ecls` / `ncls`.
