"""This module provides example tools for web scraping and search functionality.

It includes a basic Tavily search function (as an example)

These tools are intended as free examples to get started. For production use,
consider implementing more robust and specialized tools tailored to your needs.
"""

from typing import Annotated, Any, Callable, List

from langchain_tavily import TavilySearch
from langgraph.runtime import get_runtime

from cli_agent.context import Context


async def search(
    query: Annotated[str, "The search query string to look up on the web"]
) -> dict[str, Any]:
    """Search for general web results.

    This function performs a search using the Tavily search engine, which is designed
    to provide comprehensive, accurate, and trusted results. It's particularly useful
    for answering questions about current events.
    """
    runtime = get_runtime(Context)
    wrapped = TavilySearch(max_results=runtime.context.max_search_results)
    return await wrapped.ainvoke({"query": query})


# Built-in tools that are always available
BUILTIN_TOOLS: List[Callable[..., Any]] = [search]


def get_tools(
    mcp_tools: List[Callable[..., Any]] | None = None,
    tool_to_server: dict[str, str] | None = None
) -> tuple[List[Callable[..., Any]], dict[str, str]]:
    """Get all available tools including built-in and MCP tools.

    This function combines built-in tools (like Tavily search) with tools
    loaded from MCP servers.

    Args:
        mcp_tools: Optional list of tools from MCP servers.
                   If None, only built-in tools are returned.
        tool_to_server: Optional mapping of MCP tool names to their server names.

    Returns:
        Tuple of (all_tools, tool_source_map) where:
        - all_tools: Combined list of all available tools
        - tool_source_map: Dict mapping tool names to their source ("built-in" or server name)

    Example:
        >>> from cli_agent.mcp_client import get_mcp_tools
        >>> mcp_tools, tool_map = await get_mcp_tools()
        >>> all_tools, source_map = get_tools(mcp_tools, tool_map)
    """
    # Create source map for built-in tools
    tool_source_map = {}
    for tool in BUILTIN_TOOLS:
        tool_name = getattr(tool, 'name', getattr(tool, '__name__', 'unknown'))
        tool_source_map[tool_name] = "built-in"

    # Add MCP tools and their mappings
    if mcp_tools is None:
        return BUILTIN_TOOLS, tool_source_map

    # Add MCP tool sources
    if tool_to_server:
        tool_source_map.update(tool_to_server)

    return BUILTIN_TOOLS + mcp_tools, tool_source_map


# For backward compatibility: TOOLS contains only built-in tools by default
TOOLS: List[Callable[..., Any]] = BUILTIN_TOOLS