"""Main entry point for the CLI Agent."""

import asyncio
import logging

from langchain_core.messages import HumanMessage

from cli_agent.context import Context
from cli_agent.graph import build_graph
from cli_agent.utils import format_messages_for_logging

from dotenv import load_dotenv

load_dotenv()

# Configure logging
logging.basicConfig(
    level=logging.INFO,
    format='[%(asctime)s] [%(levelname)s] %(message)s',
    datefmt='%Y-%m-%d %H:%M:%S'
)

# Set our logger to DEBUG
logger = logging.getLogger(__name__)
logger.setLevel(logging.DEBUG)

# Suppress noisy third-party loggers
logging.getLogger('httpcore').setLevel(logging.WARNING)
logging.getLogger('httpx').setLevel(logging.WARNING)
logging.getLogger('openai').setLevel(logging.WARNING)


async def main():
    """Run the CLI Agent in interactive REPL mode."""
    logger.debug("Starting CLI Agent in interactive mode")
    print("CLI Agent - Interactive Mode")
    print("Commands: /quit to exit\n")

    # Build the graph and context
    graph = await build_graph()
    context = Context()

    messages = []

    try:
        while True:
            # Get user input
            user_input = input("> ").strip()

            # Handle quit command
            if user_input == "/quit":
                logger.debug("User requested quit")
                print("Goodbye!")
                break

            if not user_input:
                continue

            logger.debug(f"Received user input: {user_input}")

            # Add user message to history
            messages.append(HumanMessage(content=user_input))

            # Invoke the agent
            try:
                logger.debug("Starting agent invocation")

                result = await graph.ainvoke(
                    {"messages": messages},
                    context=context
                )
                messages = result["messages"]

                # Log final message state
                format_messages_for_logging(messages, logger)

                # Display the last AI response
                last_message = messages[-1]
                print(f"\n● {last_message.content}\n")

            except Exception as e:
                logger.error(f"Error during agent invocation: {e}", exc_info=True)
                print(f"\nError: {e}\n")
                # Remove failed message to avoid corruption
                messages.pop()
    except KeyboardInterrupt:
        print("\n\nGoodbye!")
        logger.info("User interrupted with Ctrl+C")


if __name__ == "__main__":
    asyncio.run(main())
