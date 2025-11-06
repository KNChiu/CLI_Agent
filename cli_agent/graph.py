"""Define a custom Reasoning and Action agent.

Works with a chat model with tool calling support.
"""

import asyncio
import logging
from datetime import UTC, datetime
from typing import Callable, Dict, List, Literal

from langchain_core.messages import AIMessage, ToolMessage
from langgraph.graph import StateGraph
from langgraph.prebuilt import ToolNode
from langgraph.runtime import Runtime

from cli_agent.context import Context
from cli_agent.mcp_client import get_mcp_tools
from cli_agent.mcp_config import MCPConfig
from cli_agent.state import InputState, State
from cli_agent.tools import get_tools
from cli_agent.utils import load_chat_model

logger = logging.getLogger(__name__)


# ============================================================================
# Node Functions
# ============================================================================

async def execute_tools(state: State, *, tools: List[Callable]) -> Dict[str, List[ToolMessage]]:
    """Execute tools and log their inputs and outputs.

    Args:
        state: The current state containing tool calls to execute.
        tools: List of available tools to execute.

    Returns:
        Dictionary containing the tool execution results.
    """
    # Create ToolNode instance for execution
    tool_node = ToolNode(tools)

    # Find the last AIMessage with tool calls
    last_ai_message = None
    for msg in reversed(state.messages):
        if isinstance(msg, AIMessage) and msg.tool_calls:
            last_ai_message = msg
            break

    if last_ai_message:
        logger.debug("+" * 80)
        logger.debug("EXECUTE_TOOLS - Tool Calls:")
        for tc in last_ai_message.tool_calls:
            args_str = str(tc['args'])[:150].replace('\n', '\\n')
            logger.debug(f"  Calling: {tc['name']}({args_str})")

    # Execute tools using ToolNode
    result = await tool_node.ainvoke(state)

    # Log tool outputs
    if "messages" in result:
        logger.debug("EXECUTE_TOOLS - Tool Outputs:")
        for msg in result["messages"]:
            if isinstance(msg, ToolMessage):
                content_str = str(msg.content)[:200].replace('\n', '\\n')
                status = "SUCCESS" if not msg.additional_kwargs.get("is_error") else "ERROR"
                logger.debug(f"  [{status}] {msg.name}: {content_str}")
        logger.debug("+" * 80)

    return result


async def call_model(
    state: State, runtime: Runtime[Context], *, tools: List[Callable]
) -> Dict[str, List[AIMessage]]:
    """Call the LLM powering our agent.

    This function prepares the prompt, initializes the model, and processes the response.

    Args:
        state: The current state of the conversation.
        runtime: Runtime context containing model configuration.
        tools: List of available tools to bind to the model.

    Returns:
        Dictionary containing the model's response message.
    """
    # Note: This inline logging provides real-time debug output during model invocation.
    # format_messages_for_logging() in utils.py is used for final state logging in main.py.
    logger.debug("=" * 80)
    logger.debug("CALL_MODEL - Input Messages:")
    for i, msg in enumerate(state.messages):
        msg_type = type(msg).__name__
        content_preview = str(msg.content)[:100].replace('\n', '\\n') if msg.content else "<empty>"
        logger.debug(f"  [{i}] {msg_type}: {content_preview}")
        if hasattr(msg, 'tool_calls') and msg.tool_calls:
            logger.debug(f"      Tool calls: {[tc['name'] for tc in msg.tool_calls]}")

    # Initialize the model with tool binding. Change the model or add more tools here.
    model = load_chat_model(runtime.context.model).bind_tools(tools)

    # Format the system prompt. Customize this to change the agent's behavior.
    system_message = runtime.context.system_prompt.format(
        system_time=datetime.now(tz=UTC).isoformat()
    )

    # Get the model's response
    response = await model.ainvoke(
        [{"role": "system", "content": system_message}, *state.messages]
    )

    logger.debug("CALL_MODEL - Output Response:")
    content_preview = response.content[:200].replace('\n', '\\n') if response.content else '<empty>'
    logger.debug(f"  Content: {content_preview}")
    logger.debug(f"  Tool calls: {len(response.tool_calls) if response.tool_calls else 0}")
    if response.tool_calls:
        for tc in response.tool_calls:
            args_preview = str(tc['args'])[:100].replace('\n', '\\n')
            logger.debug(f"    - {tc['name']}: {args_preview}")
    logger.debug("=" * 80)

    # Handle the case when it's the last step and the model still wants to use a tool
    if state.is_last_step and response.tool_calls:
        logger.warning("Last step reached but model still wants to use tools")
        return {
            "messages": [
                AIMessage(
                    id=response.id,
                    content="Sorry, I could not find an answer to your question in the specified number of steps.",
                )
            ]
        }

    # Return the model's response as a list to be added to existing messages
    return {"messages": [response]}


def route_model_output(state: State) -> Literal["__end__", "tools"]:
    """Determine the next node based on the model's output.

    This function checks if the model's last message contains tool calls.

    Args:
        state: The current state of the conversation.

    Returns:
        The name of the next node to call ("__end__" or "tools").
    """
    last_message = state.messages[-1]
    if not isinstance(last_message, AIMessage):
        raise ValueError(
            f"Expected AIMessage in output edges, but got {type(last_message).__name__}"
        )

    # If there is no tool call, then we finish
    if not last_message.tool_calls:
        logger.debug("ROUTING: No tool calls detected -> END")
        return "__end__"

    # Otherwise we execute the requested actions
    tool_names = [tc['name'] for tc in last_message.tool_calls]
    logger.debug(f"ROUTING: Tool calls detected {tool_names} -> TOOLS")
    return "tools"


# ============================================================================
# Graph Builder
# ============================================================================

async def build_graph(
    *,
    name: str = "ReAct Agent",
    debug: bool = False,
    mcp_config: MCPConfig | None = None,
):
    """Build and compile the ReAct agent graph.

    This factory function creates a new graph instance with the standard
    ReAct pattern: reason (call model) -> act (execute tools) -> observe -> repeat.

    MCP Integration:
    - If mcp_config is provided, loads tools from configured MCP servers
    - If mcp_config is None, attempts to load from default sources
    - Falls back to built-in tools only if MCP is unavailable

    Args:
        name: The name of the compiled graph (used in logs and visualization).
        debug: Enable debug mode for graph execution (more verbose logging).
        mcp_config: Optional MCP configuration. If None, loads from default sources.

    Returns:
        The compiled executable graph ready for invocation.

    Example:
        >>> from cli_agent.graph import build_graph
        >>> graph = await build_graph()
        >>> result = await graph.ainvoke({"messages": [...]})

    Example with MCP:
        >>> from cli_agent.graph import build_graph
        >>> from cli_agent.mcp_config import MCPConfig
        >>> config = MCPConfig.from_file("mcp_servers.json")
        >>> graph = await build_graph(mcp_config=config)
    """
    # Load MCP tools asynchronously
    # This is done during graph building to avoid repeated initialization
    try:
        mcp_tools, mcp_tool_map = await get_mcp_tools(mcp_config)
    except Exception as e:
        logger.warning(f"Failed to load MCP tools during graph building: {e}")
        mcp_tools, mcp_tool_map = [], {}

    # Combine built-in and MCP tools
    all_tools, tool_source_map = get_tools(mcp_tools, mcp_tool_map)

    # Log tool summary with source debugrmation
    logger.debug(f"Building graph with {len(all_tools)} tool(s)")
    for tool in all_tools:
        tool_name = getattr(tool, 'name', getattr(tool, '__name__', 'unknown'))
        source = tool_source_map.get(tool_name, 'unknown')
        if source == "built-in":
            logger.debug(f"  - {tool_name} (built-in)")
        else:
            logger.debug(f"  - {tool_name} (MCP: {source})")

    builder = StateGraph(State, input_schema=InputState, context_schema=Context)

    # Define async wrapper functions for nodes
    async def _call_model_node(state: State, runtime: Runtime[Context]):
        return await call_model(state, runtime, tools=all_tools)

    async def _execute_tools_node(state: State):
        return await execute_tools(state, tools=all_tools)

    # Add nodes with tools bound
    builder.add_node("call_model", _call_model_node)
    builder.add_node("tools", _execute_tools_node)

    # Define edges
    builder.add_edge("__start__", "call_model")
    builder.add_conditional_edges("call_model", route_model_output)
    builder.add_edge("tools", "call_model")

    # Compile and return
    return builder.compile(name=name, debug=debug)