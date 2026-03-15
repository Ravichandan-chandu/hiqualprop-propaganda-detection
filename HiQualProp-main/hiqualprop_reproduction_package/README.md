# HiQualProp reproduction package

This package documents a partial but technically successful reproduction of the HiQualProp full fine-tuning pipeline on a Windows 11 machine with an NVIDIA RTX 4070 Laptop GPU.

## Scope

Completed:
- Environment reconstruction with CUDA-enabled PyTorch
- Dependency and compatibility patching
- End-to-end smoke test with `bert-base-cased`
- End-to-end paper-adjacent run with `bert-large-cased`
- Report-ready figures and reconstructed result CSVs

Not completed:
- Full 5-seed sweep
- Additional PLMs (`roberta-large`, `vinai/bertweet-large`)
- Exact paper-level aggregate reproduction

## Final reconstructed results

### Test results
|   seed | model            | train_data   | author_features   |   test_loss |   test_accuracy |   test_precision |   test_recall |   test_f1 |   test_auc |   test_aps |   test_runtime |   test_samples_per_second |   test_steps_per_second |
|-------:|:-----------------|:-------------|:------------------|------------:|----------------:|-----------------:|--------------:|----------:|-----------:|-----------:|---------------:|--------------------------:|------------------------:|
|    123 | bert-base-cased  | HiQualProp   | False             |    0.335397 |        0.873986 |         0.623277 |      0.448732 |  0.521795 |   0.841691 |   0.562493 |         57.308 |                   103.301 |                  51.651 |
|    123 | bert-large-cased | HiQualProp   | False             |    0.292924 |        0.887669 |         0.672365 |      0.520397 |  0.5867   |   0.867638 |   0.64141  |        266.33  |                    22.228 |                  22.228 |

### Validation snapshot used in the report
| model            | split      |   epoch |   eval_loss |   eval_accuracy |   eval_precision |   eval_recall |   eval_f1 |   eval_auc |   eval_aps |   eval_runtime |   eval_samples_per_second |   eval_steps_per_second |
|:-----------------|:-----------|--------:|------------:|----------------:|-----------------:|--------------:|----------:|-----------:|-----------:|---------------:|--------------------------:|------------------------:|
| bert-large-cased | validation |       1 |     0.27826 |        0.889189 |         0.757202 |      0.406181 |  0.528736 |   0.885091 |   0.644029 |        139.093 |                    21.281 |                  21.281 |

## Main findings

- The repository did not run out of the box on the target machine.
- After patching, both `bert-base-cased` and `bert-large-cased` ran successfully.
- `bert-large-cased` improved over `bert-base-cased` on all major report metrics:
  - Test F1: 0.5218 -> 0.5867
  - Test AUC: 0.8417 -> 0.8676
  - Test APS: 0.5625 -> 0.6414

## Figures included

- `figures/model_comparison.jpg`
- `figures/detailed_metric_comparison.jpg`
- `figures/bertlarge_validation_vs_test.jpg`
- `figures/test_runtime_comparison.jpg`

## Notes on provenance

This package reconstructs the successful outputs directly from the recorded run logs and result values captured during the session. The original patched repository archive could not be extracted from the uploaded `.rar` file in this environment, so this package includes:
- reconstructed CSV result files,
- a patch summary,
- command history,
- and report figures.

Use the `patches/` directory and the command log below to reproduce the working local state in the original repo.
