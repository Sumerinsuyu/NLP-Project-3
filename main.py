import argparse

from src import config
from src.chunking import chunk_document
from src.data import load_report
from src.evaluate import rouge_table
from src.llm import count_tokens, generate
from src.naive import naive_summary
from src.pipeline import map_chunks, map_reduce


def check_llm():
    document, reference = load_report()
    print(f"model: {config.MODEL}, num_ctx: {config.NUM_CTX}, temperature: {config.TEMPERATURE}, seed: {config.SEED}")
    print(f"document: {len(document.split())} words, {count_tokens(document)} tokens")
    print(f"reference: {len(reference.split())} words, {count_tokens(reference)} tokens")
    print(f"test call: {generate('Name the capital of France in one word.', num_predict=10)}")


def check_chunks():
    document, _ = load_report()
    chunks = chunk_document(document)
    for i, chunk in enumerate(chunks):
        print(f"\nCHUNK {i} ({count_tokens(chunk)} tokens):\n{chunk}")

    print("\nSUMMARY:")
    print(f"document: {count_tokens(document)} tokens -> {len(chunks)} chunks of at most {config.CHUNK_TOKENS}")
    for i, chunk in enumerate(chunks):
        print(f"chunk {i}: {count_tokens(chunk):4d} tokens | {chunk.splitlines()[0][:70]}")
    assert all(count_tokens(c) <= config.CHUNK_TOKENS for c in chunks), "a chunk is over the budget"
    assert " ".join(document.split()) == " ".join(" ".join(chunks).split()), "text was lost or reordered"
    print("checks passed: every chunk fits, no text lost")


def run_map():
    document, _ = load_report()
    chunks = chunk_document(document)
    summaries = map_chunks(chunks)
    for i, (chunk, summary) in enumerate(zip(chunks, summaries)):
        print(f"\nCHUNK {i} ({count_tokens(chunk)} tokens) -> SUMMARY ({count_tokens(summary)} tokens):\n{summary}")


def run_reduce():
    document, _ = load_report()
    chunks, summaries, final, rounds = map_reduce(document)
    print(f"\nFINAL SUMMARY ({count_tokens(final)} tokens, {len(final.split())} words):\n{final}")
    print("\nSTATS:")
    print(f"document: {count_tokens(document)} tokens -> {len(chunks)} chunks")
    print(f"chunk summaries: {sum(count_tokens(s) for s in summaries)} tokens in total")
    print(f"extra merge rounds before the final reduce: {rounds}")
    print("saved: outputs/map_summaries.json, outputs/mapreduce_summary.txt")


def run_naive():
    document, _ = load_report()
    beginning, summary = naive_summary(document)
    print(f"\nNAIVE SUMMARY ({count_tokens(summary)} tokens, {len(summary.split())} words):\n{summary}")
    print("\nSTATS:")
    print(f"kept: {count_tokens(beginning)} of {count_tokens(document)} tokens ({count_tokens(beginning) / count_tokens(document):.0%})")
    print(f"cut after: ...{beginning[-100:]!r}")
    print("saved: outputs/naive_summary.txt")


def run_rouge():
    _, reference = load_report()
    print(f"\nROUGE (reference: {len(reference.split())} words):")
    print(rouge_table(reference))
    print("saved: outputs/rouge.md")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="token counts, settings and a test call")
    parser.add_argument("--chunk", action="store_true", help="print every chunk and its token count")
    parser.add_argument("--map", action="store_true", help="summarize every chunk and print the summaries")
    parser.add_argument("--reduce", action="store_true", help="run the full map-reduce and print the final summary")
    parser.add_argument("--naive", action="store_true", help="summarize only the truncated beginning of the document")
    parser.add_argument("--rouge", action="store_true", help="ROUGE scores of both summaries against the reference")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
    if args.llm:
        check_llm()
    if args.chunk:
        check_chunks()
    if args.map:
        run_map()
    if args.reduce:
        run_reduce()
    if args.naive:
        run_naive()
    if args.rouge:
        run_rouge()
