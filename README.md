# CLI Agent

A CLI-based AI agent implementation using LangGraph and LangChain.

## Overview

This agent uses a graph-based workflow to process user queries through cycles of:
- **Reasoning**: The LLM analyzes the query and decides what to do
- **Action**: Execute tools to gather information
- **Observation**: Process tool results and continue reasoning

## Features

- 🔄 Graph-based workflow for structured reasoning
- 🔍 Web search capabilities via Tavily
- 💬 Interactive REPL interface
- 📊 Comprehensive debug logging
- ⚙️ Flexible configuration system

## Quick Start

### Installation

```bash
# Install dependencies using uv
uv sync

# Or using pip
pip install -e .
```

### Configuration

Create a `.env` file with your API keys:

```bash
# Azure OpenAI Configuration
AZURE_OPENAI_API_KEY=your-key-here
AZURE_OPENAI_ENDPOINT=your-endpoint-here
OPENAI_API_VERSION=2025-01-01-preview
AZURE_OPENAI_DEPLOYMENT_NAME=gpt-4-turbo

# Tavily Search API
TAVILY_API_KEY=your-tavily-key-here
```

### Running the Agent

```bash
python main.py
```

The agent will start in interactive mode:

```
CLI Agent - Interactive Mode
Commands: /quit to exit

> What is the current weather in San Francisco?
```

## Project Structure

```
cli_agent/
├── main.py                 # Entry point with REPL interface
├── cli_agent/            # Core agent components
│   ├── graph.py           # Graph definition and workflow
│   ├── state.py           # State management
│   ├── context.py         # Configuration
│   ├── utils.py           # Helper functions
│   ├── tools.py           # Tool definitions
│   └── prompts.py         # System prompts
├── pyproject.toml         # Project dependencies
└── CLAUDE.md              # Detailed documentation
```

## Usage

### Basic Query

```
> What are the latest developments in AI?
```

### Exiting

Type `/quit` or press `Ctrl+C` to exit.

## Configuration

The agent behavior can be customized via:

- **System Prompt**: Modify `cli_agent/prompts.py`
- **Model Selection**: Set `MODEL` environment variable or edit `cli_agent/context.py`
- **Tools**: Add new tools in `cli_agent/tools.py`

### Key Design Principles

- **Modularity**: All agent components under `cli_agent/` package
- **Factory Pattern**: Use `build_graph()` for graph instantiation
- **Type Safety**: Comprehensive type hints throughout
- **Testability**: Clear interfaces and no global state

## Requirements

- Python >= 3.12
- Azure OpenAI API access
- Tavily API key (for web search)
