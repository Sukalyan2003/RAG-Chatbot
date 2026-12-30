"""MCP interface: lets AI agents ask questions and manage documents (see launch_mcp_server.py)."""

from .mcp_server import MCPProtocolHandler, MCPStdioServer

__all__ = ["MCPProtocolHandler", "MCPStdioServer"]
