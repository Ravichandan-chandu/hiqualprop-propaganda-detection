import argparse
import json
from pathlib import Path
from typing import Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification


def parse_args():
    parser = argparse.ArgumentParser(description="Create presentation-ready demo predictions.")
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument("--tokenizer_name", type=str, default=None)
    parser.add_argument("--dataset_csv", type=str, default="../Data/HiQualProp/df_tweets_HiQualProp.csv")
    parser.add_argument("--text_col", type=str, default="text_normalized")
    parser.add_argument("--label_col", type=str, default="labels")
    parser.add_argument("--n_per_class", type=int, default=4)
    parser.add_argument("--max_length", type=int, default=128)
    parser.add_argument("--threshold", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cuda", "cpu"])
    parser.add_argument("--seed", type=int, default=123)
    parser.add_argument("--output_csv", type=str, default="demo_predictions_dataset.csv")
    parser.add_argument("--output_json", type=str, default="demo_predictions_dataset.json")
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")
    if device_arg == "cpu":
        return torch.device("cpu")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_tokenizer_source(checkpoint_dir: str) -> str:
    config_path = Path(checkpoint_dir) / "config.json"
    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)
    name = cfg.get("_name_or_path")
    if not name:
        raise ValueError("Could not infer tokenizer source from checkpoint config. Pass --tokenizer_name explicitly.")
    return str(name)


def load_model_and_tokenizer(checkpoint_dir: str, device: torch.device, tokenizer_name: Optional[str] = None):
    if tokenizer_name is None:
        tokenizer_name = infer_tokenizer_source(checkpoint_dir)

    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.to(device)
    model.eval()
    return tokenizer, model


@torch.inference_mode()
def predict_texts(texts, tokenizer, model, device, max_length=128, threshold=0.5):
    enc = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )
    enc = {k: v.to(device) for k, v in enc.items()}
    logits = model(**enc).logits.float()
    probs = torch.softmax(logits, dim=-1).cpu()

    rows = []
    for p in probs:
        prob_0 = float(p[0].item())
        prob_1 = float(p[1].item())
        pred_label = int(prob_1 >= threshold)
        rows.append({
            "pred_label": pred_label,
            "prob_0": prob_0,
            "prob_1": prob_1,
            "score": prob_1,
        })
    return rows


def main():
    args = parse_args()
    device = resolve_device(args.device)

    df = pd.read_csv(args.dataset_csv)
    df = df[[args.text_col, args.label_col]].dropna().copy()
    df[args.text_col] = df[args.text_col].astype(str)

    # Sample balanced demo set from the real dataset
    demo_parts = []
    for label_value in sorted(df[args.label_col].unique()):
        part = df[df[args.label_col] == label_value].sample(
            n=min(args.n_per_class, (df[args.label_col] == label_value).sum()),
            random_state=args.seed
        ).copy()
        demo_parts.append(part)

    demo_df = pd.concat(demo_parts, ignore_index=True)
    demo_df.insert(0, "demo_id", range(1, len(demo_df) + 1))

    tokenizer, model = load_model_and_tokenizer(
        checkpoint_dir=args.checkpoint,
        device=device,
        tokenizer_name=args.tokenizer_name,
    )

    preds = predict_texts(
        texts=demo_df[args.text_col].tolist(),
        tokenizer=tokenizer,
        model=model,
        device=device,
        max_length=args.max_length,
        threshold=args.threshold,
    )

    pred_df = pd.DataFrame(preds)
    out_df = pd.concat([demo_df.reset_index(drop=True), pred_df], axis=1)
    out_df["correct"] = (out_df[args.label_col] == out_df["pred_label"]).astype(int)

    out_df.to_csv(args.output_csv, index=False)
    out_df.to_json(args.output_json, orient="records", indent=2, force_ascii=False)

    cols = ["demo_id", args.label_col, "pred_label", "score", "prob_0", "prob_1", "correct", args.text_col]
    print(out_df[cols].to_string(index=False, max_colwidth=90))
    print(f"\nSaved CSV:  {args.output_csv}")
    print(f"Saved JSON: {args.output_json}")


if __name__ == "__main__":
    main()