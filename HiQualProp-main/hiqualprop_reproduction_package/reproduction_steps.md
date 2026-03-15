# Reproduction steps, commands, and fixes

## Environment

A dedicated conda environment was created and used instead of the existing base environment.

```powershell
conda create -n hiqualprop python=3.10 -y
conda activate hiqualprop
conda install pytorch==1.13.1 torchvision==0.14.1 torchaudio==0.13.1 pytorch-cuda=11.7 -c pytorch -c nvidia -y
```

Validation:

```powershell
python -c "import torch; print('torch', torch.__version__); print('cuda', torch.cuda.is_available()); print('count', torch.cuda.device_count()); print('name', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'no cuda')"
```

## Repository path used locally

```text
C:\Users\jakub\Documents\Uni\DL Project\HiQualProp-main\HiQualProp-main
```

## Dependency fixes

The requirements file contained a malformed entry:

```text
tensorflow==2.11.0pip
```

It was corrected, and TensorFlow plus torch were excluded from the `pip install` pass because torch was already installed through conda.

```powershell
(Get-Content requirements.txt) `
-replace 'tensorflow==2\.11\.0pip','tensorflow==2.11.0' `
| Set-Content requirements_fixed.txt

(Get-Content requirements_fixed.txt) `
| Where-Object { $_ -notmatch '^tensorflow==' } `
| Where-Object { $_ -notmatch '^torch==' } `
| Set-Content requirements_runtime.txt

pip install -r requirements_runtime.txt
```

## pyarrow / datasets compatibility fix

`datasets==2.7.1` failed with newer `pyarrow` because `PyExtensionType` was removed.

```powershell
pip uninstall -y pyarrow
pip install pyarrow==12.0.1
```

## Patches required in `full/classification_trainer.py`

### 1. Local CSV loading

Replaced `load_dataset(path_dir, data_files=...)` with direct pandas reads and `Dataset.from_pandas(...)` to avoid a `LocalFileSystem` caching issue.

### 2. Mixed precision metric fix

Changed evaluation softmax line to cast logits to float32 first:

```python
probs = torch.nn.functional.softmax(torch.from_numpy(logits).float(), dim=-1)
```

### 3. Deprecated pandas append fix

```python
df_performance = pd.concat([df_performance, pd.DataFrame([results])], ignore_index=True)
```

### 4. Broken CSV export fix

```python
df_performance.to_csv("{}/results_full_finetuning.csv".format(self.config["logging"]["path"]), index=False)
```

### 5. Memory-fit training arguments

Added:
- `gradient_accumulation_steps`
- `fp16=torch.cuda.is_available()`
- `report_to="none"`

### 6. Unique output directories

Checkpoint directories were isolated by model and seed:

```python
safe_plm = plm.replace("/", "_")
output_dir="{}/trainer_{}_seed_{}".format(self.config["logging"]["path"], safe_plm, seed)
```

## Working smoke-test config

```yaml
task: classification
num_classes: 2

logging:
  path: HiQualProp_smoke

seeds:
  - 123

data:
  data_path: ../Data/HiQualProp/df_tweets_HiQualProp.csv
  test_data_path:
  data_splitted_dir: data_splitted/HiQualProp
  need_data_prep: True
  train_data: HiQualProp
  val_size:
  train_label: labels
  test_label: labels
  text: text_normalized
  author_feats: False
  author_feat_names_path: ../Data/meta_feat_names.txt
  emojis: True
  emojis_names_path: ../Data/emojis.txt

plms:
  - bert-base-cased

train_args:
  num_freeze_layers: 8
  batch_size_train: 2
  batch_size_val: 2
  eval_steps: 50
  save_total_limit: 2
  learning_rate: 0.00004
  num_train_epochs: 1
  early_stopping_patience: 3
```

Run command:

```powershell
cd .\full
python .\classification_trainer.py
```

## Working paper-adjacent config

```yaml
task: classification
num_classes: 2

logging:
  path: HiQualProp_bertlarge

seeds:
  - 123

data:
  data_path: ../Data/HiQualProp/df_tweets_HiQualProp.csv
  test_data_path:
  data_splitted_dir: data_splitted/HiQualProp
  need_data_prep: True
  train_data: HiQualProp
  val_size:
  train_label: labels
  test_label: labels
  text: text_normalized
  author_feats: False
  author_feat_names_path: ../Data/meta_feat_names.txt
  emojis: True
  emojis_names_path: ../Data/emojis.txt

plms:
  - bert-large-cased

train_args:
  num_freeze_layers: 16
  batch_size_train: 1
  batch_size_val: 1
  eval_steps: 50
  save_total_limit: 2
  learning_rate: 0.00004
  num_train_epochs: 5
  early_stopping_patience: 5
```

Additional memory-oriented training patch:

```python
gradient_accumulation_steps=32
```

## Reportable outcome

- `bert-base-cased` smoke test finished successfully
- `bert-large-cased` single-seed run finished successfully
- Validation metrics at epoch 1.0 for `bert-large-cased` were strong
- A longer 5-seed run was started but intentionally not completed due to runtime budget
