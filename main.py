import argparse

from src import config
from src.chunking import chunk_document
from src.data import load_report
from src.llm import count_tokens, generate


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


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--llm", action="store_true", help="token counts, settings and a test call")
    parser.add_argument("--chunk", action="store_true", help="print every chunk and its token count")
    args = parser.parse_args()

    if not any(vars(args).values()):
        parser.print_help()
    if args.llm:
        check_llm()
    if args.chunk:
        check_chunks()
