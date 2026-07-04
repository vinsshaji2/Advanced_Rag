# HPE Jira AI Search Agent

Production-ready Jira similarity search and chat assistant with:
- Hybrid retrieval (semantic + BM25 + cross-encoder reranking)
- VS Code MCP tool integration (`search_jira_tickets`)
- Web UI with search, analytics, dedupe, ingest, and chat
- Pluggable chat backends (Copilot SDK service, Copilot extension, GitHub Models)

## 1) What This Project Does

Given an issue description, this system finds similar historical Jira tickets and can generate a support-style response with:
- Similarity-based duplicate/related/new classification
- Ticket IDs, assignee, status, resolution, and summary
- Suggested likely reasons and next actions

This works in two usage modes:
- VS Code Copilot Agent mode via MCP (`mcp_server.py`)
- Browser UI (`uiv3.html`) via Flask API (`server.py`)

## 2) Architecture Overview

### Core Services
- `server.py`
  - Main Flask API (default `http://127.0.0.1:5000`)
  - Loads search assets from `HPE_JIRA/index`
  - Exposes `/search`, `/chat`, `/chat/stream`, `/ingest`, `/health`, `/stats`, `/clusters`, etc.
- `copilot_sdk_service.py`
  - Reference Copilot SDK bridge (default `http://127.0.0.1:3000`)
  - Exposes `/api/chat` for backend chat calls
- `mcp_server.py`
  - MCP stdio server for VS Code
  - Exposes tool `search_jira_tickets`
  - Calls `server.py` `/search`

### Retrieval Pipeline
- Embeddings: `sentence-transformers` bi-encoder
- Keyword: BM25 (`rank-bm25`)
- Fusion: Reciprocal Rank Fusion
- Re-rank: cross-encoder
- Duplicate grouping: vector similarity clustering

### Data and Index Paths
- Input files: `HPE_JIRA/*.csv|*.xlsx|*.xls`
- Built assets: `HPE_JIRA/index/*`
- Uploaded files from UI: `HPE_JIRA/index/uploads/*`

## 3) Repository Structure

- `server.py` - Main REST API and chat orchestration
- `copilot_sdk_service.py` - Copilot SDK backend service
- `mcp_server.py` - MCP tool bridge for VS Code
- `scripts/ingest.py` - Index builder script
- `scripts/search.py` - Standalone search utility
- `uiv3.html` - Main browser UI
- `ui.html` - Additional UI asset
- `diagnose_sdk_auth.py` - SDK auth troubleshooting
- `requirements.txt` - Core dependencies
- `requirements-sdk.txt` - SDK service dependencies
- `.env` - Runtime configuration
- `.vscode/mcp.json` - MCP server registration for VS Code
- `.github/copilot-instructions.md` - Agent behavior instructions

## 4) Technologies Used

- Python 3.11+
- Flask + Flask-CORS
- NumPy, pandas
- sentence-transformers (bi-encoder + cross-encoder)
- rank-bm25
- FAISS
- GitHub Copilot SDK (`github-copilot-sdk`)
- VS Code MCP protocol (stdio server)
- HTML/CSS/JavaScript frontend (`uiv3.html`)
- SQLite (`analytics.db`) for search analytics

## 5) Prerequisites

- OS: Windows/macOS/Linux
- Python 3.11+
- `pip`
- VS Code (for MCP usage)
- GitHub Copilot access (for Copilot SDK path)
- Jira export files (`.csv`, `.xlsx`, `.xls`)

## 6) First-Time Setup (New Machine)

### Step A - Clone and open
```powershell
git clone <your-repo-url>
cd GitHub_RAG
```

### Step B - Create and activate virtual environment
```powershell
python -m venv venv
.\venv\Scripts\activate
```

### Step C - Install dependencies
```powershell
pip install -r requirements.txt
pip install -r requirements-sdk.txt
```

### Step D - Configure `.env`
Create or update `.env` with your environment values.

Minimum recommended for current setup:
```dotenv
MODEL_BACKEND=copilot-sdk-service
COPILOT_SDK_SERVICE_URL=http://localhost:3000/api/chat

COPILOT_SDK_SERVICE_HOST=127.0.0.1
COPILOT_SDK_SERVICE_PORT=3000
COPILOT_SDK_MODEL=
COPILOT_SDK_REQUEST_TIMEOUT=300
COPILOT_SDK_SKIP_PREFLIGHT=true
COPILOT_SDK_USE_LOGGED_IN_USER=false

# Set your valid github.com token here (do not commit)
COPILOT_GITHUB_TOKEN=YOUR_TOKEN_HERE

# Search model settings
JIRA_EMBED_MODEL=multi-qa-mpnet-base-dot-v1
JIRA_RERANK_MODEL=cross-encoder/ms-marco-MiniLM-L-6-v2
```

Important:
- Keep `COPILOT_SDK_MODEL=` empty unless your tenant supports a specific model ID.
- Do not keep expired or stale `GITHUB_TOKEN` values in shell/session env.
- Do not commit real tokens.

### Step E - Build the search index
```powershell
python scripts\ingest.py HPE_JIRA\<your_export_file>.csv
```

Notes:
- You can pass `.csv`, `.xlsx`, or `.xls`.
- This creates artifacts under `HPE_JIRA/index`.

### Step F - Start services
Terminal 1:
```powershell
python copilot_sdk_service.py
```

Terminal 2:
```powershell
python server.py
```

### Step G - Open UI
Open `uiv3.html` in your browser.

## 7) Running the Solution Daily

1. Activate venv
2. Start `copilot_sdk_service.py`
3. Start `server.py`
4. Open `uiv3.html`
5. Use Search tab or Chat Agent tab

If you add new Jira data, re-run ingest:
```powershell
python scripts\ingest.py HPE_JIRA\<new_file>.csv
```
Then restart `server.py`.

## 8) VS Code MCP Agent Mode

### Configure `.vscode/mcp.json`
```json
{
  "servers": {
    "jira-search": {
      "type": "stdio",
      "command": "python",
      "args": ["mcp_server.py"],
      "cwd": "${workspaceFolder}"
    }
  }
}
```

### Behavior
- Tool name: `search_jira_tickets`
- `mcp_server.py` forwards tool calls to `http://localhost:5000/search`
- Requires `server.py` running

### Important Clarification
- MCP tools are available inside VS Code Copilot Agent mode.
- Browser UI does not directly call MCP protocol.
- Browser chat uses `server.py` logic, which can still run Jira search before model generation.

## 9) Chat Backends and Routing

Configured by `MODEL_BACKEND` in `.env`:
- `copilot-sdk-service` (recommended): `server.py` calls `copilot_sdk_service.py`
- `copilot-extension`: calls external extension endpoint
- `github-models`: direct GitHub Models REST
- `auto`: tries SDK service, then extension, then GitHub Models

Key vars:
- `MODEL_BACKEND`
- `COPILOT_SDK_SERVICE_URL`
- `COPILOT_EXTENSION_URL`
- `COPILOT_EXTENSION_TOKEN`
- `GITHUB_MODELS_BASE`
- `GITHUB_MODELS_CHAT_PATH`
- `GITHUB_CHAT_MODEL`
- `GITHUB_TOKEN`

## 10) Token Setup Guide

### Which token to use
Use a token from `github.com` account that has Copilot access in your organization.

### How to generate token
1. Go to GitHub Settings -> Developer settings -> Personal access tokens
2. Create a token on `github.com` (not GHES unless your setup specifically requires GHES)
3. Ensure org SSO authorization is completed (if required by org policy)
4. Put token in `.env`:
```dotenv
COPILOT_GITHUB_TOKEN=YOUR_TOKEN_HERE
```

### Copilot Business notes
- Some tenants reject strict preflight user checks for valid Copilot flows.
- This repo supports `COPILOT_SDK_SKIP_PREFLIGHT=true` to avoid false 401 preflight failures.
- Actual validation then happens during SDK session creation.

### Security
- Never commit `.env` with real tokens
- Rotate token if leaked
- Prefer secret manager/vault in production

## 11) API Endpoints

From `server.py`:
- `POST /search`
- `GET /health`
- `GET /stats`
- `GET /filters/options`
- `GET /clusters`
- `GET /analytics`
- `POST /feedback`
- `POST /chat/session`
- `DELETE /chat/session/<session_id>`
- `POST /chat`
- `POST /chat/stream`
- `POST /ingest`

From `copilot_sdk_service.py`:
- `GET /health`
- `POST /api/chat`
- `POST /api/chat/stream` (not implemented)

## 12) Replicating on Another System (Checklist)

1. Copy repository
2. Install Python + dependencies
3. Configure `.env` with system-specific URLs and token
4. Place Jira exports in `HPE_JIRA/`
5. Run `python scripts/ingest.py <file>`
6. Start `copilot_sdk_service.py`
7. Start `server.py`
8. Validate:
   - `http://127.0.0.1:3000/health`
   - `http://127.0.0.1:5000/health`
9. Open `uiv3.html`
10. Test chat and search

## 13) Validation Commands

### SDK health
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:3000/health | ConvertTo-Json
```

### Search API health
```powershell
Invoke-RestMethod -Uri http://127.0.0.1:5000/health | ConvertTo-Json
```

### Chat test
```powershell
$body = '{"session_id":"smoke-1","message":"error code fwe-151 during firmware update","force_jira":true}'
Invoke-RestMethod -Uri http://127.0.0.1:5000/chat -Method POST -Body $body -ContentType "application/json" | ConvertTo-Json
```

## 14) Common Issues and Fixes

### 401 token validation errors
- Token invalid/expired
- Token from wrong host
- Missing SSO authorization
- Use `COPILOT_SDK_SKIP_PREFLIGHT=true` for Copilot Business false-negative preflight

### Model not available
If you see `Model "gpt-4.1" is not available`, keep:
```dotenv
COPILOT_SDK_MODEL=
```
so SDK chooses default allowed model.

### SDK timeout
Increase:
```dotenv
COPILOT_SDK_REQUEST_TIMEOUT=300
```
or higher for slow first response.

### UI works but MCP tool not called
Expected in browser mode. MCP tooling is for VS Code Agent mode. Browser mode uses `server.py` Jira retrieval logic.

### Index not ready
Run ingest and restart `server.py`.

## 15) Production Hardening Recommendations

- Move tokens to secure secret store (Vault, managed secret manager)
- Put both Flask services behind reverse proxy
- Enable structured logs and centralized monitoring
- Add health checks and service supervisor
- Pin dependency versions
- Add CI smoke tests for `/health`, `/search`, `/chat`

## 16) License and Internal Usage

This project is intended for internal support acceleration and historical Jira issue analysis.
Ensure compliance with your enterprise data handling and access-control policies.
