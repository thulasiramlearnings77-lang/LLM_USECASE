#!/usr/bin/env python
"""Interactive business Q&A runner based on local CSV knowledge base."""

import os
from middleware import answer_business_or_general


def main() -> None:
    qa_file = os.path.join(os.path.dirname(__file__), "business_qa.csv")

    print("=" * 80)
    print("BUSINESS Q&A TRAINING SYSTEM")
    print("=" * 80)

    if os.path.exists(qa_file):
        print(f"Knowledge base loaded: {qa_file}")
    else:
        print(f"Q&A file not found: {qa_file}")
        raise SystemExit(1)

    print("Type your question and press Enter.")
    print("Type 'exit' to stop.")

    while True:
        user_question = input("\nYou: ").strip()
        if not user_question:
            print("Please enter a question.")
            continue
        if user_question.lower() in {"exit", "quit", "q"}:
            print("Session ended.")
            break

        try:
            answer = answer_business_or_general(user_question, qa_file)
            print(f"Bot: {answer}")
        except Exception as exc:
            print(f"Error: {exc}")


if __name__ == "__main__":
    main()
