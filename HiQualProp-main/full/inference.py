import argparse
import json
from pathlib import Path
from typing import List, Dict, Any, Optional

import pandas as pd
import torch
from transformers import AutoTokenizer, AutoModelForSequenceClassification, AutoConfig


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run inference on a saved Hugging Face sequence-classification checkpoint."
    )

    parser.add_argument(
        "--checkpoint",
        type=str,
        required=True,
        help="Path to the saved checkpoint directory, e.g. HiQualProp_bertlarge/trainer_bert-large-cased_seed_123/checkpoint-400",
    )
    parser.add_argument(
        "--tokenizer_name",
        type=str,
        default=None,
        help="Optional tokenizer source, e.g. bert-large-cased. If omitted, tries checkpoint config _name_or_path.",
    )
    parser.add_argument(
        "--text",
        type=str,
        default=None,
        help="Single input text for inference.",
    )
    parser.add_argument(
        "--input_csv",
        type=str,
        default=None,
        help="Optional CSV file containing texts for batch inference.",
    )
    parser.add_argument(
        "--text_col",
        type=str,
        default="text_normalized",
        help="Column name in input_csv containing text. Default: text_normalized",
    )
    parser.add_argument(
        "--output_csv",
        type=str,
        default=None,
        help="Optional output CSV path for batch inference results.",
    )
    parser.add_argument(
        "--output_json",
        type=str,
        default=None,
        help="Optional output JSON path for single-text inference or batch inference.",
    )
    parser.add_argument(
        "--max_length",
        type=int,
        default=128,
        help="Max sequence length. Default: 128",
    )
    parser.add_argument(
        "--batch_size",
        type=int,
        default=16,
        help="Batch size for CSV inference. Default: 16",
    )
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Decision threshold for binary classification. Default: 0.5",
    )
    parser.add_argument(
        "--device",
        type=str,
        default="auto",
        choices=["auto", "cuda", "cpu"],
        help="Inference device. Default: auto",
    )

    args = parser.parse_args()

    if args.text is None and args.input_csv is None:
        parser.error("Provide either --text or --input_csv.")

    return args


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA requested but not available.")
        return torch.device("cuda")

    if device_arg == "cpu":
        return torch.device("cpu")

    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def infer_tokenizer_source(checkpoint_dir: str) -> str:
    checkpoint_path = Path(checkpoint_dir)
    config_path = checkpoint_path / "config.json"

    if not config_path.exists():
        raise FileNotFoundError(f"config.json not found in checkpoint: {checkpoint_dir}")

    with open(config_path, "r", encoding="utf-8") as f:
        cfg = json.load(f)

    tokenizer_source = cfg.get("_name_or_path", None)
    if tokenizer_source is None or str(tokenizer_source).strip() == "":
        raise ValueError(
            "Could not infer tokenizer source from checkpoint config. "
            "Pass --tokenizer_name explicitly."
        )

    return str(tokenizer_source)


def load_model_and_tokenizer(
    checkpoint_dir: str,
    device: torch.device,
    tokenizer_name: Optional[str] = None,
):
    checkpoint_path = Path(checkpoint_dir)
    if not checkpoint_path.exists():
        raise FileNotFoundError(f"Checkpoint path does not exist: {checkpoint_dir}")

    if tokenizer_name is None:
        tokenizer_name = infer_tokenizer_source(checkpoint_dir)

    print(f"Loading tokenizer from: {tokenizer_name}")
    tokenizer = AutoTokenizer.from_pretrained(tokenizer_name)

    print(f"Loading model from checkpoint: {checkpoint_dir}")
    model = AutoModelForSequenceClassification.from_pretrained(checkpoint_dir)
    model.to(device)
    model.eval()

    return tokenizer, model


@torch.inference_mode()
def predict_batch(
    texts: List[str],
    tokenizer,
    model,
    device: torch.device,
    max_length: int,
    threshold: float,
) -> List[Dict[str, Any]]:
    encoded = tokenizer(
        texts,
        padding=True,
        truncation=True,
        max_length=max_length,
        return_tensors="pt",
    )

    encoded = {k: v.to(device) for k, v in encoded.items()}
    outputs = model(**encoded)
    logits = outputs.logits.float()
    probs = torch.softmax(logits, dim=-1).cpu()

    num_labels = probs.shape[1]
    results: List[Dict[str, Any]] = []

    if num_labels == 2:
        for text, prob_vec in zip(texts, probs):
            prob_0 = float(prob_vec[0].item())
            prob_1 = float(prob_vec[1].item())
            pred_label = int(prob_1 >= threshold)
            results.append(
                {
                    "text": text,
                    "pred_label": pred_label,
                    "prob_0": prob_0,
                    "prob_1": prob_1,
                    "score": prob_1,
                }
            )
    else:
        for text, prob_vec in zip(texts, probs):
            pred_label = int(torch.argmax(prob_vec).item())
            result = {
                "text": text,
                "pred_label": pred_label,
                "score": float(prob_vec[pred_label].item()),
            }
            for i in range(num_labels):
                result[f"prob_{i}"] = float(prob_vec[i].item())
            results.append(result)

    return results


def predict_csv(
    df: pd.DataFrame,
    text_col: str,
    tokenizer,
    model,
    device: torch.device,
    max_length: int,
    batch_size: int,
    threshold: float,
) -> pd.DataFrame:
    if text_col not in df.columns:
        raise KeyError(f"Column '{text_col}' not found in input CSV.")

    texts = df[text_col].fillna("").astype(str).tolist()
    all_results: List[Dict[str, Any]] = []

    for start in range(0, len(texts), batch_size):
        batch_texts = texts[start : start + batch_size]
        batch_results = predict_batch(
            texts=batch_texts,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=max_length,
            threshold=threshold,
        )
        all_results.extend(batch_results)

    result_df = df.copy().reset_index(drop=True)
    pred_df = pd.DataFrame(all_results).drop(columns=["text"], errors="ignore")
    result_df = pd.concat([result_df, pred_df], axis=1)
    return result_df


def save_json(data: Any, path: str) -> None:
    out_path = Path(path)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)


def main() -> None:
    args = parse_args()
    device = resolve_device(args.device)

    print(f"Checkpoint: {args.checkpoint}")
    print(f"Device: {device}")

    tokenizer, model = load_model_and_tokenizer(
        checkpoint_dir=args.checkpoint,
        device=device,
        tokenizer_name=args.tokenizer_name,
    )

    if args.text is not None:
        results = predict_batch(
            texts=[args.text],
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=args.max_length,
            threshold=args.threshold,
        )
        result = results[0]

        print("\nInference result:")
        print(json.dumps(result, indent=2, ensure_ascii=False))

        if args.output_json:
            save_json(result, args.output_json)
            print(f"Saved JSON result to: {args.output_json}")

    if args.input_csv is not None:
        input_path = Path(args.input_csv)
        if not input_path.exists():
            raise FileNotFoundError(f"Input CSV does not exist: {args.input_csv}")

        df = pd.read_csv(input_path)
        result_df = predict_csv(
            df=df,
            text_col=args.text_col,
            tokenizer=tokenizer,
            model=model,
            device=device,
            max_length=args.max_length,
            batch_size=args.batch_size,
            threshold=args.threshold,
        )

        print("\nBatch inference preview:")
        preview_cols = [c for c in [args.text_col, "pred_label", "score", "prob_0", "prob_1"] if c in result_df.columns]
        print(result_df[preview_cols].head(10).to_string(index=False))

        if args.output_csv:
            output_path = Path(args.output_csv)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            result_df.to_csv(output_path, index=False)
            print(f"Saved CSV results to: {args.output_csv}")

        if args.output_json:
            save_json(result_df.to_dict(orient="records"), args.output_json)
            print(f"Saved JSON results to: {args.output_json}")


if __name__ == "__main__":
    main()