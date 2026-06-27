"""
HPE Jira MCP Server v5.0
MCP protocol bridge between VS Code GitHub Copilot and the Flask search API.

This script is launched automatically by VS Code via .vscode/mcp.json.
It communicates with server.py (which must be running on localhost:5000).
"""

import json, sys, urllib.request, urllib.error

API_URL = "http://localhost:5000/search"


def handle(req: dict) -> dict:
    method = req.get("method", "")
    req_id = req.get("id")

    # ── MCP handshake ─────────────────────────────────────────────────────────
    if method == "initialize":
        return {
            "jsonrpc": "2.0", "id": req_id,
            "result": {
                "protocolVersion": "2024-11-05",
                "capabilities":    {"tools": {}},
                "serverInfo":      {"name": "hpe-jira-search", "version": "5.0.0"},
            }
        }

    # ── Tool discovery ────────────────────────────────────────────────────────
    if method == "tools/list":
        return {
            "jsonrpc": "2.0", "id": req_id,
            "result": {"tools": [{
                "name": "search_jira_tickets",
                "description": (
                    "Search HPE Jira tickets using hybrid BM25 + semantic search "
                    "with cross-encoder re-ranking. Covers all uploaded files. "
                    "Use when a user describes a bug, error, or issue. "
                    "Always search before saying you don't know about an issue."
                ),
                "inputSchema": {
                    "type": "object",
                    "properties": {
                        "query":  {
                            "type":        "string",
                            "description": "Issue description or error message to search for"
                        },
                        "top_k": {
                            "type":        "integer",
                            "description": "Max results to return (default 5)",
                            "default":     5
                        },
                        "mode": {
                            "type":        "string",
                            "enum":        ["hybrid", "semantic", "keyword"],
                            "default":     "hybrid",
                            "description": "Search mode"
                        },
                        "rerank": {
                            "type":        "boolean",
                            "description": "Use cross-encoder re-ranking for better precision",
                            "default":     True
                        },
                        "filters": {
                            "type":        "object",
                            "description": (
                                "Optional filters: "
                                "{status, priority, issue_type, assignee}"
                            )
                        },
                    },
                    "required": ["query"],
                }
            }]}
        }

    # ── Tool execution ────────────────────────────────────────────────────────
    if method == "tools/call":
        name = req.get("params", {}).get("name", "")
        args = req.get("params", {}).get("arguments", {})

        if name == "search_jira_tickets":
            payload = json.dumps({
                "query":   args.get("query", ""),
                "top_k":   args.get("top_k", 5),
                "mode":    args.get("mode", "hybrid"),
                "rerank":  args.get("rerank", True),
                "filters": args.get("filters", {}),
            }).encode("utf-8")

            try:
                http_req = urllib.request.Request(
                    API_URL, data=payload,
                    headers={"Content-Type": "application/json"},
                    method="POST"
                )
                with urllib.request.urlopen(http_req, timeout=30) as resp:
                    result = json.loads(resp.read().decode("utf-8"))

                requested = result.get("requested", args.get("top_k", 5))
                found     = result.get("total_matches", 0)
                latency   = result.get("latency_ms", 0)
                mode      = result.get("mode", "hybrid")
                reranked  = result.get("reranked", False)

                header = (
                    f"[INFO] Requested {requested}, found {found} unique ticket(s).\n\n"
                    if found < requested else
                    f"[OK] {found} ticket(s) [{mode}"
                    f"{', re-ranked' if reranked else ''}] — {latency}ms\n\n"
                )

                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": header + result.get("formatted_summary", "No results")
                        }]
                    }
                }

            except urllib.error.URLError as e:
                return {
                    "jsonrpc": "2.0", "id": req_id,
                    "result": {
                        "content": [{
                            "type": "text",
                            "text": (
                                f"[ERROR] Cannot reach server.py at {API_URL}\n"
                                f"Make sure 'python server.py' is running in a terminal.\n"
                                f"Details: {e}"
                            )
                        }]
                    }
                }

    # ── Unhandled method ──────────────────────────────────────────────────────
    return {"jsonrpc": "2.0", "id": req_id, "result": {}}


# ─────────────────────────────────────────────────────────────────────────────
if __name__ == "__main__":
    for line in sys.stdin:
        line = line.strip()
        if not line:
            continue
        try:
            response = handle(json.loads(line))
            print(json.dumps(response))
            sys.stdout.flush()
        except Exception as e:
            print(json.dumps({
                "jsonrpc": "2.0", "id": None,
                "error":   {"code": -32603, "message": str(e)}
            }))
            sys.stdout.flush()