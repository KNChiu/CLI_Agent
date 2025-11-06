"""MCP client management for integrating Model Context Protocol tools.

This module handles the initialization and management of MCP clients,
allowing the agent to use tools from external MCP servers.
"""

import logging
from typing import Any, Callable, List

from cli_agent.mcp_config import MCPConfig, load_mcp_config

logger = logging.getLogger(__name__)


async def get_mcp_tools(
    config: MCPConfig | None = None
) -> tuple[List[Callable[..., Any]], dict[str, str]]:
    """Load tools from configured MCP servers.

    This function initializes connections to MCP servers and retrieves their tools.
    If MCP is disabled or no servers are configured, returns an empty list.

    Args:
        config: MCP configuration. If None, loads from default sources.

    Returns:
        Tuple of (tools_list, tool_to_server_map) where:
        - tools_list: List of tool functions compatible with LangGraph ToolNode
        - tool_to_server_map: Dict mapping tool names to their server names
        Returns ([], {}) if:
        - MCP is disabled
        - No servers configured
        - Import error (langchain-mcp-adapters not installed)
        - Connection errors (gracefully handles failures)

    Example:
        >>> config = load_mcp_config()
        >>> mcp_tools, tool_map = await get_mcp_tools(config)
        >>> all_tools = BUILTIN_TOOLS + mcp_tools
    """
    # Load config if not provided
    if config is None:
        config = load_mcp_config()

    # Return early if MCP is disabled or no servers configured
    if not config.enabled or not config.servers:
        logger.debug("MCP integration disabled or no servers configured")
        return [], {}

    # Try to import MCP adapters
    try:
        from langchain_mcp_adapters.client import MultiServerMCPClient
    except ImportError as e:
        logger.warning(
            f"MCP integration unavailable: {e}. "
            "Install with: pip install langchain-mcp-adapters"
        )
        return [], {}

    # Convert config to MultiServerMCPClient format
    server_configs = {}
    for name, server_config in config.servers.items():
        # Skip disabled servers
        if not server_config.enabled:
            logger.debug(f"Skipping disabled MCP server: {name}")
            continue

        client_config = {"transport": server_config.transport}

        if server_config.transport == "stdio":
            client_config["command"] = server_config.command
            if server_config.args:
                client_config["args"] = server_config.args
            if server_config.env:
                client_config["env"] = server_config.env
        else:  # sse or streamable_http
            client_config["url"] = server_config.url

        server_configs[name] = client_config

    # Return early if all servers are disabled
    if not server_configs:
        logger.debug("No enabled MCP servers found")
        return [], {}

    # Initialize MCP client and get tools
    try:
        logger.debug(f"Initializing MCP client with {len(server_configs)} enabled server(s)")
        client = MultiServerMCPClient(server_configs)

        # Get tools from all configured servers
        tools = await client.get_tools()

        # Create tool-to-server mapping
        # Note: MultiServerMCPClient doesn't provide direct mapping,
        # so we use a heuristic based on tool names and available servers
        tool_to_server = {}
        enabled_servers = list(server_configs.keys())

        for tool in tools:
            tool_name = getattr(tool, 'name', 'unknown')
            # Try to infer server from tool metadata or default to first enabled server
            # If multiple servers, this is a best-effort mapping
            if len(enabled_servers) == 1:
                tool_to_server[tool_name] = enabled_servers[0]
            else:
                # For multiple servers, try to get server debug from tool
                # Default to first server if unable to determine
                server_name = getattr(tool, 'server_name', enabled_servers[0])
                tool_to_server[tool_name] = server_name

        logger.debug(f"Successfully loaded {len(tools)} tool(s) from MCP servers")
        for tool in tools:
            tool_name = getattr(tool, 'name', 'unknown')
            server_name = tool_to_server.get(tool_name, 'unknown')
            logger.debug(f"  - {tool_name} (from {server_name})")

        return tools, tool_to_server

    except Exception as e:
        logger.error(f"Failed to initialize MCP client: {e}", exc_debug=True)
        logger.warning("Agent will continue without MCP tools")
        return [], {}


def list_available_tools(tools: List[Callable[..., Any]]) -> List[str]:
    """Extract tool names from a list of tools.

    Args:
        tools: List of tool functions

    Returns:
        List of tool names
    """
    names = []
    for tool in tools:
        if hasattr(tool, 'name'):
            names.append(tool.name)
        elif hasattr(tool, '__name__'):
            names.append(tool.__name__)
        else:
            names.append(str(tool))
    return names
