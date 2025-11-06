"""Utility & helper functions."""

import json
import logging
from typing import Sequence

from langchain.chat_models import init_chat_model
from langchain_core.language_models import BaseChatModel
from langchain_core.messages import BaseMessage, ToolMessage


def get_message_text(msg: BaseMessage) -> str:
    """Get the text content of a message."""
    content = msg.content
    if isinstance(content, str):
        return content
    elif isinstance(content, dict):
        return content.get("text", "")
    else:
        txts = [c if isinstance(c, str) else (c.get("text") or "") for c in content]
        return "".join(txts).strip()


def load_chat_model(fully_specified_name: str, **kwargs) -> BaseChatModel:
    """Load a chat model from a fully specified name.

    Args:
        fully_specified_name (str): String in the format 'provider/model'.
        **kwargs: Additional parameters to pass to init_chat_model.
    """
    provider, model = fully_specified_name.split("/", maxsplit=1)

    # Handle Azure OpenAI special case
    if provider == "azure_openai":
        import os
        kwargs.setdefault("azure_deployment", os.environ.get("AZURE_OPENAI_DEPLOYMENT_NAME"))

    return init_chat_model(model, model_provider=provider, **kwargs)


def format_messages_for_logging(
    messages: Sequence[BaseMessage],
    logger: logging.Logger
) -> None:
    """Format and log the complete message history for debugging.

    Args:
        messages: Sequence of LangChain messages to format.
        logger: Logger instance to write debug output.
    """
    logger.debug("-" * 80)
    logger.debug("FINAL MESSAGE STATE:")

    for i, msg in enumerate(messages):
        msg_type = type(msg).__name__

        # Handle ToolMessage with Args and Result
        if msg_type == "ToolMessage":
            tool_name, tool_args = _extract_tool_info(messages, i, msg)
            _log_tool_message(logger, i, msg_type, tool_name, tool_args, msg)
        else:
            # Handle other message types (HumanMessage, AIMessage, etc.)
            # AIMessage: Don't show tool_calls info
            content_preview = str(msg.content)[:60].replace('\n', '\\n') if msg.content else "<empty>"
            logger.debug(f"  [{i}] {msg_type}: {content_preview}")

    logger.debug("-" * 80)


def _extract_tool_info(
    messages: Sequence[BaseMessage],
    current_index: int,
    tool_msg: ToolMessage
) -> tuple[str | None, dict | None]:
    """Extract tool name and args from previous AIMessage.

    Args:
        messages: All messages in the conversation.
        current_index: Index of current ToolMessage.
        tool_msg: The ToolMessage to find info for.

    Returns:
        Tuple of (tool_name, tool_args).
    """
    tool_name = None
    tool_args = None

    # Find the corresponding tool call from previous AIMessage
    for prev_msg in reversed(messages[:current_index]):
        if hasattr(prev_msg, 'tool_calls') and prev_msg.tool_calls:
            for tc in prev_msg.tool_calls:
                if tc.get('id') == tool_msg.tool_call_id:
                    tool_name = tc['name']
                    tool_args = tc['args']
                    break
        if tool_args:
            break

    return tool_name, tool_args


def _log_tool_message(
    logger: logging.Logger,
    index: int,
    msg_type: str,
    tool_name: str | None,
    tool_args: dict | None,
    msg: ToolMessage
) -> None:
    """Log a ToolMessage with formatted args and result.

    Args:
        logger: Logger instance.
        index: Message index in the sequence.
        msg_type: Message type name.
        tool_name: Name of the tool that was called.
        tool_args: Tool arguments dict.
        msg: The ToolMessage instance.
    """
    result_content = str(msg.content)[:100].replace('\n', '\\n')
    args_json = json.dumps(tool_args, ensure_ascii=False) if tool_args else "{}"
    tool_name_str = tool_name if tool_name else "unknown"

    logger.debug(
        f"  [{index}] {msg_type}: [Tool:{tool_name_str}] "
        f"Args={args_json} → Result={result_content}"
    )