from datasets import load_dataset

DATASET = "hf://datasets/launch/gov_report@c0b3f7bd48f480f34a572beff5f110fc6c0f11c4/structure/test/0000.parquet"
REPORT_ID = "GAO_GAO-20-325"


def load_report():
    ds = load_dataset("parquet", data_files=DATASET, split="train")
    report = ds[ds["id"].index(REPORT_ID)]
    sections = report["document_sections"]
    document = "\n\n".join(
        f"{title.strip()}\n{text.strip()}".strip()
        for title, text in zip(sections["title"], sections["paragraphs"])
    )
    reference = "\n\n".join(p.strip() for p in report["summary_sections"]["paragraphs"] if p.strip())
    return document, reference


if __name__ == "__main__":
    document, reference = load_report()
    print(f"document: {len(document.split())} words")
    print(f"reference: {len(reference.split())} words")
