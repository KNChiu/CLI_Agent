"""Configuration module for Model Context Protocol (MCP) servers.

This module defines the configuration structure for connecting to MCP servers.
MCP servers provide tools that can be integrated into the agent workflow.
"""

import json
import os
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, List, Literal, Optional


@dataclass
class MCPServerConfig:
    """Configuration for a single MCP server connection.

    Attributes:
        command: The command to execute the MCP server (for stdio transport)
        args: Arguments to pass to the command
        transport: Connection type - "stdio", "sse", or "streamable_http"
        url: Server URL (for sse or streamable_http transport)
        env: Environment variables to set for the server process
        enabled: Whether this specific server is enabled (default: True)
    """
    transport: Literal["stdio", "sse", "streamable_http"]
    command: Optional[str] = None
    args: Optional[List[str]] = None
    url: Optional[str] = None
    env: Optional[Dict[str, str]] = None
    enabled: bool = True

    def __post_init__(self):
        """Validate configuration after initialization."""
        if self.transport == "stdio" and not self.command:
            raise ValueError("stdio transport requires 'command' to be specified")
        if self.transport in ("sse", "streamable_http") and not self.url:
            raise ValueError(f"{self.transport} transport requires 'url' to be specified")


@dataclass
class MCPConfig:
    """Configuration for all MCP servers.

    Attributes:
        servers: Dictionary mapping server names to their configurations
        enabled: Whether MCP integration is enabled globally
    """
    servers: Dict[str, MCPServerConfig] = field(default_factory=dict)
    enabled: bool = True

    @classmethod
    def from_file(cls, config_path: str | Path) -> "MCPConfig":
        """Load MCP configuration from a JSON file.

        Args:
            config_path: Path to the JSON configuration file

        Returns:
            MCPConfig instance loaded from the file

        Example JSON structure:
            {
                "enabled": true,
                "servers": {
                    "context7": {
                        "command": "npx",
                        "args": ["-y", "@context7/mcp-server"],
                        "transport": "stdio"
                    },
                    "weather": {
                        "url": "http://localhost:8000/mcp",
                        "transport": "streamable_http"
                    }
                }
            }
        """
        config_path = Path(config_path)
        if not config_path.exists():
            return cls(servers={}, enabled=False)

        with open(config_path, 'r', encoding='utf-8') as f:
            data = json.load(f)

        servers = {}
        for name, server_data in data.get("servers", {}).items():
            servers[name] = MCPServerConfig(**server_data)

        return cls(
            servers=servers,
            enabled=data.get("enabled", True)
        )

    @classmethod
    def from_env(cls, env_var: str = "MCP_SERVERS_CONFIG") -> "MCPConfig":
        """Load MCP configuration from an environment variable.

        Args:
            env_var: Name of the environment variable containing the config path

        Returns:
            MCPConfig instance, or empty config if env var not set
        """
        config_path = os.getenv(env_var)
        if not config_path:
            return cls(servers={}, enabled=False)

        return cls.from_file(config_path)

    @classmethod
    def default(cls) -> "MCPConfig":
        """Create a default configuration with no servers.

        This allows the agent to run without MCP integration.

        Returns:
            Empty MCPConfig instance
        """
        return cls(servers={}, enabled=False)


def load_mcp_config() -> MCPConfig:
    """Load MCP configuration from available sources.

    Priority order:
    1. MCP_SERVERS_CONFIG environment variable (path to JSON file)
    2. ./mcp_servers.json in the project root
    3. Default (empty config, MCP disabled)

    Returns:
        Loaded MCPConfig instance
    """
    # Try loading from environment variable
    config = MCPConfig.from_env()
    if config.enabled and config.servers:
        return config

    # Try loading from default file location
    default_path = Path("mcp_servers.json")
    if default_path.exists():
        return MCPConfig.from_file(default_path)

    # Return default empty config
    return MCPConfig.default()
