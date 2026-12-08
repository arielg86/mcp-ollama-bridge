# mcp-ollama-bridge

Zero-dependency Python **Model Context Protocol (MCP)** stdio server that connects AI IDEs and coding agents to local **Ollama** inference (`http://127.0.0.1:11434`) with zero cloud token cost.

## Features

- **100% Python Standard Library**: No external pip dependencies required (`urllib`, `json`, `sys`).
- **JSON-RPC 2.0 over stdio**: Compatible with Antigravity, Claude Desktop, Cursor, and MCP-compliant clients.
- **Exposed MCP Tools**:
  - `ollama_listar_modelos`: Lists installed local models via `/api/tags`.
  - `ollama_consultar`: Sends prompts + optional system instructions to local models (`/api/chat`).
  - `ollama_analizar_archivo`: Reads a local file safely and runs targeted code/text analysis on GPU.

## Quick Start

```bash
python mcp_ollama_bridge.py
```

Environment variables:
- `OLLAMA_URL` (default: `http://127.0.0.1:11434`)
- `OLLAMA_MODEL` (default: `mimo-v2.6:9b`)

## Running Tests

```bash
pytest -v
```
