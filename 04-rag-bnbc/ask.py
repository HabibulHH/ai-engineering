"""
Ask BNBC questions from the terminal.

    python ask.py "What is a high rise building?"
    python ask.py                          # interactive mode
    python ask.py --retrieve-only "..."    # show retrieved chunks, skip the LLM
    python ask.py --show-context "..."     # also print the exact context sent to the LLM
"""
import argparse

from retrieval.config import retrieval_settings
from retrieval.context_builder import build_context
from retrieval.pipeline import RAGPipeline
from retrieval.query_processor import QueryError


def print_sources(sources):
    print("\nSources:")
    for i, chunk in enumerate(sources, start=1):
        print(
            f"  [{i}] score={chunk.score:.3f} | pages={chunk.page_numbers or 'n/a'}"
            f" | {(chunk.section or 'n/a')[:70]}"
        )


def run_once(pipeline: RAGPipeline, question: str, show_context: bool):
    try:
        if show_context:
            _, chunks = pipeline.search(question)
            context, _ = build_context(chunks, pipeline.settings.max_context_tokens)
            print("\n" + "=" * 30 + " CONTEXT SENT TO LLM " + "=" * 30)
            print(context or "(empty - nothing passed the score threshold)")
            print("=" * 81)

        result = pipeline.answer(question)
    except QueryError as error:
        print(f"Bad query: {error}")
        return

    print(f"\nQ: {result.question}")
    print(f"\nA: {result.answer}")
    if result.sources:
        print_sources(result.sources)


def main():
    parser = argparse.ArgumentParser(description="Ask questions about BNBC 2020.")
    parser.add_argument("question", nargs="*", help="Your question (leave empty for interactive mode)")
    parser.add_argument("--retrieve-only", action="store_true", help="Skip the LLM; only show retrieval")
    parser.add_argument("--show-context", action="store_true", help="Print the context block sent to the LLM")
    args = parser.parse_args()

    pipeline = RAGPipeline(retrieval_settings, use_llm=not args.retrieve_only)

    if args.question:
        run_once(pipeline, " ".join(args.question), args.show_context)
        return

    print("\nAsk about BNBC 2020. Type 'exit' to quit.")
    while True:
        question = input("\n> ").strip()
        if question.lower() in {"exit", "quit", "q"}:
            break
        run_once(pipeline, question, args.show_context)


if __name__ == "__main__":
    main()
