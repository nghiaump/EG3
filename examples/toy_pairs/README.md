Hand-written toy rows (8 entities, two pair types) for a smoke test of `eg3.train`. They are not the training data of the
paper and do not come from the knowledge store.

    python -m eg3.train --config examples/toy_config.json --data examples/toy_pairs --output /tmp/eg3_smoke \
        --base-model Qwen/Qwen3-Embedding-0.6B --batch-size 4 --mini-batch-size 2 --max-steps 2 --device cpu

