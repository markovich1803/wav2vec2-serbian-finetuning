from __future__ import annotations

from collections import Counter
from pathlib import Path

import pandas as pd
from jiwer import process_words

from .utils_text import has_diacritic_issue, normalize_serbian_text


def _word_ops(reference: str, prediction: str) -> dict[str, int]:
    ref = normalize_serbian_text(reference)
    pred = normalize_serbian_text(prediction)
    output = process_words(ref, pred)
    counts = Counter()
    for chunk in output.alignments[0]:
        if chunk.type == "substitute":
            counts["substitutions"] += chunk.ref_end_idx - chunk.ref_start_idx
        elif chunk.type == "delete":
            counts["deletions"] += chunk.ref_end_idx - chunk.ref_start_idx
        elif chunk.type == "insert":
            counts["insertions"] += chunk.hyp_end_idx - chunk.hyp_start_idx
    return dict(counts)


def classify_error(reference: str, prediction: str) -> str:
    ref_norm = normalize_serbian_text(reference)
    pred_norm = normalize_serbian_text(prediction)
    if ref_norm == pred_norm:
        return "tacno_posle_normalizacije"
    if has_diacritic_issue(reference, prediction):
        return "dijakritici"
    if any(ch.isdigit() for ch in reference + prediction):
        return "brojevi"
    if reference.lower() != reference or prediction.lower() != prediction:
        return "velika_mala_slova"
    ops = _word_ops(reference, prediction)
    if ops.get("substitutions", 0) >= max(ops.get("insertions", 0), ops.get("deletions", 0)):
        return "zamene"
    if ops.get("deletions", 0) > ops.get("insertions", 0):
        return "izostavljanja"
    if ops.get("insertions", 0) > 0:
        return "umetanja"
    return "ostalo"


def build_error_analysis(predictions_csv: str | Path, output_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(predictions_csv)
    rows = []
    for _, row in df.iterrows():
        reference = str(row["reference"])
        prediction = str(row["prediction"])
        ops = _word_ops(reference, prediction)
        rows.append(
            {
                **row.to_dict(),
                "error_type": classify_error(reference, prediction),
                "substitutions": ops.get("substitutions", 0),
                "deletions": ops.get("deletions", 0),
                "insertions": ops.get("insertions", 0),
                "reference_normalized": normalize_serbian_text(reference),
                "prediction_normalized": normalize_serbian_text(prediction),
            }
        )
    out = pd.DataFrame(rows)
    Path(output_csv).parent.mkdir(parents=True, exist_ok=True)
    out.to_csv(output_csv, index=False)
    return out


def summarize_error_analysis(error_csv: str | Path, output_csv: str | Path) -> pd.DataFrame:
    df = pd.read_csv(error_csv)
    summary = (
        df.groupby("error_type")
        .agg(
            examples=("error_type", "size"),
            avg_wer=("wer", "mean"),
            avg_cer=("cer", "mean"),
            substitutions=("substitutions", "sum"),
            deletions=("deletions", "sum"),
            insertions=("insertions", "sum"),
        )
        .reset_index()
        .sort_values("examples", ascending=False)
    )
    summary.to_csv(output_csv, index=False)
    return summary


def main() -> None:
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--predictions", required=True)
    parser.add_argument("--output", required=True)
    parser.add_argument("--summary-output")
    args = parser.parse_args()

    build_error_analysis(args.predictions, args.output)
    if args.summary_output:
        summarize_error_analysis(args.output, args.summary_output)


if __name__ == "__main__":
    main()

