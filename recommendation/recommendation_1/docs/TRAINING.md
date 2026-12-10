# Training


The full original training implementation is included. From this package root,
the recorded N=2 configuration can be run into a new result directory:

```bash
python original/AI_DEP_minimal/GLocal_K_torch.py \
  --dataset ML-1M --data-path original/AI_DEP_minimal/data \
  --output-dir reports/retraining --run-name dee_mc_n2 \
  --seed 1234 --frac 0.1 --torch-seed 0 \
  --lambda-2 80 --n-hid 700 --gk-size 5 \
  --swa-start 5 --swa-basis weights \
  --num-models 2 --ensemble-basis last --lambda-dee 0.5 \
  --dee-threshold 3 --dee-bandwidth 0.01 --dee-huber-delta 0.01 \
  --mf-blend 0.15 --mf-k 32 --mf-reg 0.08 --mf-epochs 50 \
  --device auto
```

This is optional source-level retraining and is not called by the submission's
default evaluation command. It creates new outputs; do not point it at the
preserved original checkpoint directory. Rerunning training can produce different
weights and metrics across environments. The supplied checkpoints provide the
fixed model for evaluation.


The training script reports test metrics during the original experiment. This release reproduces the frozen benchmark model; these records are not a new independent generalization study. For new hyperparameter searches, use a separate validation split and reserve the test set for final evaluation.

## Lambda-zero comparison model

The released comparison model was trained on December 2, 2026 with the original
GLocal-K source, fixed last/SWA checkpoint selection and initialization seeds
`[0, 1]`. The exact portable training arguments are:

```bash
python original/AI_DEP_minimal/GLocal_K_torch.py \
  --dataset ML-1M --data-path original/AI_DEP_minimal/data \
  --output-dir reports/retraining --run-name lambda0_n2 \
  --seed 1234 --frac 0.1 --torch-seed 0 --device cuda:0 \
  --num-models 2 --ensemble-basis last --optimizer lbfgs --lr 1 \
  --n-hid 700 --n-dim 5 --n-layers 2 --gk-size 5 --dot-scale 0.5 \
  --lambda-2 80 --lambda-s 0.018 --epoch-p 20 --epoch-f 30 \
  --iter-p 50 --iter-f 10 --history-size 10 --normalize none --pooling average \
  --swa-start 5 --swa-basis weights --lambda-dee 0 \
  --dee-threshold 3 --dee-bandwidth 0.01 --dee-huber-delta 0.01 \
  --mf-blend 0 --map-threshold 4
```

This command trains the GLocal-K ensemble only (`mf-blend=0`). The published
comparison then blends it with the **same saved MF checkpoint** as the fair
model, with MF weight 0.15 and final clipping to [1, 5]. Therefore the raw
training log above and the final blended comparison report describe different
predictors. `scripts/compare_checkpoints.py` verifies and evaluates only the
released checkpoints; it rejects arbitrary retrained weights. Retraining is
optional and is not needed to reproduce the published comparison.
