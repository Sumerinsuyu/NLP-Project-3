from pathlib import Path

from rouge_score import rouge_scorer

OUTPUT_DIR = Path(__file__).resolve().parent.parent / "outputs"
METRICS = ["rouge1", "rouge2", "rougeL"]
SUMMARIES = {"Map-Reduce": "mapreduce_summary.txt", "Naive": "naive_summary.txt"}


def rouge_table(reference):
    scorer = rouge_scorer.RougeScorer(METRICS, use_stemmer=True)
    lines = [
        "| Summary | Words | Metric | Precision | Recall | F1 |",
        "|---|---|---|---|---|---|",
    ]
    for name, filename in SUMMARIES.items():
        summary = (OUTPUT_DIR / filename).read_text()
        scores = scorer.score(reference, summary)
        for metric in METRICS:
            s = scores[metric]
            lines.append(f"| {name} | {len(summary.split())} | {metric} | {s.precision:.4f} | {s.recall:.4f} | {s.fmeasure:.4f} |")

    table = "\n".join(lines)
    (OUTPUT_DIR / "rouge.md").write_text(table + "\n")
    return table
