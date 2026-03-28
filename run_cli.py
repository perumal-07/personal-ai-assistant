"""
run_cli.py
Command-line interface for testing the AutoGen multi-agent assistant
without Slack or a web server.
"""

import asyncio
import sys
from agents.orchestrator import run_task
from utils.logger import get_logger

logger = get_logger(__name__)


async def main():
    print("\n" + "=" * 60)
    print("  AutoGen Multi-Agent Assistant — CLI Mode")
    print("  Type 'quit' or 'exit' to stop.")
    print("=" * 60 + "\n")

    while True:
        try:
            user_input = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\nGoodbye!")
            break

        if not user_input:
            continue

        if user_input.lower() in ("quit", "exit"):
            print("Goodbye!")
            break

        print("\nAssistant: (thinking...)\n")
        response = await run_task(user_input)
        print(f"Query: {user_input}")
        print(f"Assistant: {response}\n")
        print("✅ Task completed successfully.\n")
        print("-" * 60)


if __name__ == "__main__":
    if len(sys.argv) > 1:
        query = " ".join(sys.argv[1:])
        print(f"Running query: {query}")
        response = asyncio.run(run_task(query))
        print(f"Query: {query}")
        print(f"Assistant: {response}")
    else:
        asyncio.run(main())
