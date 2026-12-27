"""Phase 20 zero-cost cloud control plane for embodied-control.

Exposes dual-path Streamable HTTP MCP endpoints (/mcp/exec and /mcp/audit)
backed by OAuth 2.1 (PKCE S256 + RFC 9207 iss), Firestore state & atomic GPU
concurrency locks, public GitHub Wave 0 CI, private Google Drive artifacts,
and Mode A headless Google Colab Ultra execution via Cloud Run Jobs.
"""

__all__ = ["__version__"]
__version__ = "0.20.0"
