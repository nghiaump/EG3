"""Fine-tune a bi-encoder on knowledge-object pairs.

    python -m eg3.train --config configs/ko.json --data /path/to/pairs --output models/KO_s0 --seed 0

``--data`` is a directory with one JSONL file per pair type (``T1a.jsonl``, ``T2g.jsonl``, …); the file stem is the pair-type
name. The row format is described in ``docs/training_data.md``. Each pair type is one dataset; every batch is drawn from a
single pair type, with pair types sampled in proportion to their size.

Recipe (see ``configs/``): LoRA on every attention and MLP projection, bf16, gradient checkpointing, CachedMNRL (in-batch
negatives plus the hard-negative columns) inside a Matryoshka wrapper whose dimensions always include the full width,
keyed batches, one epoch. Rows longer than the length cap on either side are dropped and counted, never truncated. The LoRA
weights are merged before saving, so the output is a plain sentence-transformers model.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
from pathlib import Path

NEG_COLS = ("negative", "negative_2", "negative_3")


def load_config(path: str) -> dict:
    cfg = json.loads(Path(path).read_text(encoding="utf-8"))
    for k in ("base_model", "pair_types", "lora", "matryoshka_dims", "batch_size", "mini_batch_size", "learning_rate", "warmup_ratio",
              "epochs", "max_seq_length", "instructions", "symmetric_tasks", "seed_base", "seed_stride"):
        if k not in cfg:
            raise SystemExit(f"config {path}: missing key '{k}'")
    return cfg


def load_parts(data: Path, names: list[str]) -> dict[str, list[dict]]:
    parts = {}
    for n in names:
        f = data / f"{n}.jsonl"
        if not f.exists():
            raise SystemExit(f"missing pair type file {f}")
        rows = [json.loads(x) for x in f.open(encoding="utf-8") if x.strip()]
        if not rows:
            raise SystemExit(f"empty pair type file {f}")
        parts[n] = rows
    return parts


def instructions_for(rows: list[dict], cfg: dict) -> tuple[str, str]:
    """(anchor instruction, document instruction). Symmetric tasks (document ↔ document) use one instruction on both sides."""
    ins = cfg["instructions"]
    if rows[0].get("task") in set(cfg["symmetric_tasks"]):
        return ins["symmetric"], ins["symmetric"]
    return ins["query"], ins["document"]


def build_label(rows: list[dict], keep: list[int], ekeys: dict) -> list | None:
    """Batching label: ``ecls`` / ``ncls`` rows → [anchor class, ≤ 3 negative classes, −1 padded]; ``ekey`` rows → integer entity key."""
    kid = lambda x: ekeys.setdefault(x, len(ekeys))  # noqa: E731
    if all("ncls" in r for r in rows):
        return [[kid(rows[i].get("ecls") or rows[i]["ekey"])] + ([kid(c) for c in rows[i]["ncls"][:3]] + [-1] * 3)[:3] for i in keep]
    if "ekey" in rows[0]:
        return [kid(rows[i]["ekey"]) for i in keep]
    return None


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--config", required=True)
    ap.add_argument("--data", required=True, help="directory with one <pair type>.jsonl per pair type")
    ap.add_argument("--output", required=True)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--device", default="cuda:0")
    ap.add_argument("--mini-batch-size", type=int, default=0, help="override the gradient-cache mini-batch (memory only; the gradient is unchanged)")
    ap.add_argument("--base-model", default="", help="override the config's base model (for example a smaller model for a smoke test)")
    ap.add_argument("--batch-size", type=int, default=0, help="override the batch size (smoke tests only; it changes the in-batch negatives)")
    ap.add_argument("--max-steps", type=int, default=0, help="stop after N optimizer steps (smoke tests)")
    ap.add_argument("--save-adapter", action="store_true", help="also save the unmerged LoRA adapter to <output>/adapter")
    a = ap.parse_args()

    cfg = load_config(a.config)
    if not a.device.startswith("cuda"):
        os.environ["CUDA_VISIBLE_DEVICES"] = ""          # keep the HF Trainer from wrapping a CPU run in DataParallel
    import numpy as np
    import torch
    from datasets import Dataset, DatasetDict
    from peft import LoraConfig, get_peft_model
    from sentence_transformers import SentenceTransformer, SentenceTransformerTrainer, SentenceTransformerTrainingArguments
    from sentence_transformers.losses import CachedMultipleNegativesRankingLoss, MatryoshkaLoss
    from sentence_transformers.training_args import BatchSamplers, MultiDatasetBatchSamplers

    from eg3.sampler import KeyedNoDuplicatesBatchSampler

    out = Path(a.output)
    gpu = a.device.startswith("cuda")
    base = a.base_model or cfg["base_model"]
    model = SentenceTransformer(base, device=a.device, model_kwargs={"dtype": torch.bfloat16 if gpu else torch.float32})
    hf = model[0].model
    if cfg.get("gradient_checkpointing", True):
        hf.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        hf.config.use_cache = False
    lo = cfg["lora"]
    model[0].model = get_peft_model(hf, LoraConfig(r=lo["r"], lora_alpha=lo["alpha"], lora_dropout=lo["dropout"], bias="none",
                                                   target_modules=lo["target_modules"]))
    if cfg.get("gradient_checkpointing", True):
        hf.enable_input_require_grads()

    tok = model.tokenizer
    parts = load_parts(Path(a.data), cfg["pair_types"])
    max_len = cfg["max_seq_length"]
    ds, dropped, lengths, ekeys, prompts = {}, {}, [], {}, {}
    for name, rows in parts.items():
        qp, dp = instructions_for(rows, cfg)
        neg_cols = [c for c in NEG_COLS if all(r.get(c) for r in rows)]
        la = np.asarray([len(x) for x in tok([qp + r["anchor"] for r in rows], add_special_tokens=True)["input_ids"]])
        lp = np.asarray([len(x) for x in tok([dp + r["positive"] for r in rows], add_special_tokens=True)["input_ids"]])
        for c in neg_cols:
            lp = np.maximum(lp, [len(x) for x in tok([dp + r[c] for r in rows], add_special_tokens=True)["input_ids"]])
        lengths.append(np.maximum(la, lp))
        keep = [i for i in range(len(rows)) if la[i] <= max_len and lp[i] <= max_len]
        dropped[name] = len(rows) - len(keep)
        d = {c: [rows[i][c] for i in keep] for c in ("anchor", "positive", *neg_cols)}
        label = build_label(rows, keep, ekeys)
        if label is not None:
            d["label"] = label
        ds[name] = Dataset.from_dict(d)
        prompts[name] = {"anchor": qp, "positive": dp, **{c: dp for c in neg_cols}}
    p99 = int(np.percentile(np.concatenate(lengths), 99))
    model.max_seq_length = max_len
    print(f"pairs {({k: len(v) for k, v in ds.items()})} · dropped over {max_len} tokens {dropped} · p99 {p99} tokens", flush=True)

    dim = model.get_sentence_embedding_dimension()
    dims = [dim] + [x for x in cfg["matryoshka_dims"] if x < dim]          # the full width is always trained
    mini = a.mini_batch_size or cfg["mini_batch_size"]
    loss = MatryoshkaLoss(model, CachedMultipleNegativesRankingLoss(model, mini_batch_size=mini), matryoshka_dims=dims)
    keyed = bool(ekeys)
    args = SentenceTransformerTrainingArguments(
        output_dir=str(out / "ckpt"), num_train_epochs=cfg["epochs"], per_device_train_batch_size=a.batch_size or cfg["batch_size"],
        learning_rate=cfg["learning_rate"], warmup_ratio=cfg["warmup_ratio"], bf16=gpu,
        batch_sampler=KeyedNoDuplicatesBatchSampler if keyed else BatchSamplers.NO_DUPLICATES,
        multi_dataset_batch_sampler=MultiDatasetBatchSamplers.PROPORTIONAL, prompts=prompts,
        seed=cfg["seed_base"] + cfg["seed_stride"] * a.seed, save_strategy="steps", save_steps=200, save_total_limit=2,
        logging_steps=10, report_to=[], max_steps=a.max_steps or -1, dataloader_drop_last=True)
    trainer = SentenceTransformerTrainer(model=model, args=args, train_dataset=DatasetDict(ds), loss=loss)
    resume = any((out / "ckpt").glob("checkpoint-*"))
    tr = trainer.train(resume_from_checkpoint=True if resume else None)

    if a.save_adapter:
        model[0].model.save_pretrained(str(out / "adapter"))
    model[0].model = model[0].model.merge_and_unload()
    model.save_pretrained(str(out))
    meta = {"config": cfg, "config_file": a.config, "base": base, "fam": cfg.get("instruction_family", "qwen"), "seed": a.seed,
            "batch_size": a.batch_size or cfg["batch_size"], "mini_batch_size": mini, "matryoshka_dims": dims, "keyed_batches": keyed, "pairs": {k: len(v) for k, v in ds.items()},
            "dropped_over_len": dropped, "p99_tokens": p99, "steps": tr.global_step, "train_loss": tr.training_loss,
            "log_history": trainer.state.log_history}
    (out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False, indent=1))
    import shutil
    shutil.rmtree(out / "ckpt", ignore_errors=True)
    print(f"saved {out} · steps {tr.global_step} · loss {tr.training_loss:.4f}", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main())
