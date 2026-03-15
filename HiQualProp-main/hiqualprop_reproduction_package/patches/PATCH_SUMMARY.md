# Patch summary (manual, repository-side)

## Files touched

- `requirements.txt`
- `full/classification_trainer.py`
- `full/conf_hqp/hiqualprop.yaml`

## Essential code-level fixes

1. Broken requirements line:
   - `tensorflow==2.11.0pip` -> `tensorflow==2.11.0`

2. Dataset loading:
   - Replace HF local CSV cache path usage with direct pandas CSV reads and `DatasetDict`

3. Mixed precision evaluation:
   - Cast logits to float32 before `softmax`

4. Pandas compatibility:
   - Replace `DataFrame.append` with `pd.concat`

5. CSV write bug:
   - Move `index=False` into `to_csv(...)` arguments

6. Output directory isolation:
   - Separate checkpoints by seed and model

7. Runtime path fixes:
   - Run from `full/`
   - Use `../Data/...` and `data_splitted/...` in config
