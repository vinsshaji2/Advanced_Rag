"""
Reference Copilot SDK backend service.

Provides a simple HTTP contract for server.py:
- POST /api/chat
  request:  {"sessionId":"...","message":"..."}
  response: {"sessionId":"...","content":"..."}

This service keeps Copilot SDK sessions alive in memory by sessionId.
"""

# pyright: reportMissingImports=false

import atexit
import asyncio
import concurrent.futures
import os
import threading
import uuid
from urllib.parse import urlparse

from flask import Flask, jsonify, request
import requests

try:
    from dotenv import load_dotenv

    load_dotenv()
except Exception:
    pass

SDK_IMPORT_ERROR = None
try:
    from copilot import CopilotClient, RuntimeConnection
    from copilot.session import PermissionHandler
except Exception as exc:  # pragma: no cover
    SDK_IMPORT_ERROR = exc
    CopilotClient = None
    RuntimeConnection = None
    PermissionHandler = None


class AsyncRuntime:
    def __init__(self):
        self.loop = asyncio.new_event_loop()
        self.thread = threading.Thread(target=self._run, daemon=True)
        self.thread.start()

    def _run(self):
        asyncio.set_event_loop(self.loop)
        self.loop.run_forever()

    def submit(self, coro, timeout=None):
        future = asyncio.run_coroutine_threadsafe(coro, self.loop)
        return future.result(timeout=timeout)

    def stop(self):
        try:
            self.loop.call_soon_threadsafe(self.loop.stop)
        finally:
            if self.thread.is_alive():
                self.thread.join(timeout=2)


class CopilotSDKService:
    def __init__(self):
        self.client = None
        self.sessions = {}
        self.model = os.getenv("COPILOT_SDK_MODEL", "gpt-4.1").strip()
        self.cli_url = os.getenv("COPILOT_SDK_CLI_URL", "").strip()
        # When true, skip PAT/env-token auth entirely and rely on whatever GitHub
        # session the Copilot CLI already has cached locally from an interactive
        # `copilot login` (OAuth/SSO device flow) -- the same login VS Code Copilot
        # Chat performs. Needed for orgs where PAT-based Copilot Requests access is
        # not exposed / is disabled by policy.
        self.use_logged_in_user = os.getenv(
            "COPILOT_SDK_USE_LOGGED_IN_USER", "false"
        ).strip().lower() in ("1", "true", "yes")
        self.token_source = "none"
        self.token_warning = ""
        self.github_token = self._resolve_github_token()
        self.github_api_base_url = os.getenv("GITHUB_API_BASE_URL", "").strip().rstrip("/")

        # GH_HOST is what the bundled Copilot CLI runtime itself reads to know it should
        # authenticate against a GitHub Enterprise Server host instead of github.com.
        # ("Non-interactive workflows respect the GH_HOST environment variable for GitHub
        # Enterprise Server authentication.") We derive it from GITHUB_API_BASE_URL if it
        # is not set explicitly, and export it into the process environment so the CLI
        # subprocess the SDK spawns inherits it.
        self.gh_host = os.getenv("GH_HOST", "").strip()
        if not self.gh_host and self.github_api_base_url:
            self.gh_host = urlparse(self.github_api_base_url).netloc
        if self.gh_host:
            os.environ.setdefault("GH_HOST", self.gh_host)

        # When relying on a locally cached OAuth/SSO login, strip any lingering PAT-style
        # env vars from this process before the CLI subprocess is spawned. Otherwise the
        # CLI inherits them directly (regardless of what we pass to CopilotClient) and will
        # try -- and fail on -- a stale or revoked token instead of falling through to the
        # cached session. This is a common source of a misleading "Bad credentials" error
        # even after a successful `copilot login` / `gh auth login`.
        if self.use_logged_in_user:
            for stale_var in ("COPILOT_GITHUB_TOKEN", "CLOUD_PAT", "GITHUB_TOKEN", "GH_TOKEN"):
                os.environ.pop(stale_var, None)
            self.github_token = ""
            self.token_source = "logged_in_user (cached CLI/OAuth session)"

    @staticmethod
    def _clean_token(raw: str) -> str:
        return (raw or "").strip().strip('"').strip("'")

    def _read_token_from_vault(self):
        vault_addr = os.getenv("COPILOT_TOKEN_VAULT_ADDR", "").strip().rstrip("/")
        vault_secret_path = os.getenv("COPILOT_TOKEN_VAULT_SECRET_PATH", "").strip().lstrip("/")
        vault_token = self._clean_token(os.getenv("COPILOT_TOKEN_VAULT_TOKEN", ""))

        if not (vault_addr and vault_secret_path and vault_token):
            return "", ""

        field = os.getenv("COPILOT_TOKEN_VAULT_SECRET_FIELD", "cloud_pat").strip() or "cloud_pat"
        kv_version = os.getenv("COPILOT_TOKEN_VAULT_KV_VERSION", "2").strip()
        namespace = os.getenv("COPILOT_TOKEN_VAULT_NAMESPACE", "").strip()

        headers = {"X-Vault-Token": vault_token}
        if namespace:
            headers["X-Vault-Namespace"] = namespace

        url = f"{vault_addr}/v1/{vault_secret_path}"
        resp = requests.get(url, headers=headers, timeout=15)
        resp.raise_for_status()

        payload = resp.json() if resp.content else {}
        if kv_version == "2":
            secret_data = ((payload.get("data") or {}).get("data") or {})
        else:
            secret_data = payload.get("data") or {}

        token = self._clean_token(secret_data.get(field, ""))
        if not token:
            raise RuntimeError(
                f"Vault secret at '{vault_secret_path}' does not contain field '{field}'."
            )
        return token, f"vault:{vault_secret_path}#{field}"

    def _resolve_github_token(self):
        explicit = self._clean_token(os.getenv("COPILOT_GITHUB_TOKEN", ""))
        if explicit:
            self.token_source = "env:COPILOT_GITHUB_TOKEN"
            return explicit

        cloud_pat = self._clean_token(os.getenv("CLOUD_PAT", ""))
        if cloud_pat:
            self.token_source = "env:CLOUD_PAT"
            return cloud_pat

        fallback = self._clean_token(os.getenv("GITHUB_TOKEN", ""))
        if fallback:
            self.token_source = "env:GITHUB_TOKEN"
            return fallback

        try:
            token, source = self._read_token_from_vault()
            if token:
                self.token_source = source
                return token
        except Exception as exc:
            self.token_warning = f"Vault token lookup failed: {exc}"

        # Try reading from gh CLI keyring if available
        try:
            import subprocess
            result = subprocess.run(
                ["gh", "auth", "token"],
                capture_output=True,
                text=True,
                timeout=5,
                env={k: v for k, v in os.environ.items() if k not in ("GITHUB_TOKEN", "GH_TOKEN", "COPILOT_GITHUB_TOKEN", "CLOUD_PAT")}
            )
            if result.returncode == 0:
                token = self._clean_token(result.stdout)
                if token:
                    self.token_source = "gh:auth:token"
                    return token
        except Exception:
            pass  # gh CLI not available or failed, continue

        self.token_source = "none"
        return ""

    def _preflight_auth_check(self):
        if not self.github_token:
            return

        # Allow skipping preflight check for Copilot Business tokens that may have
        # different permission models. The SDK will validate auth during session.create().
        if os.getenv("COPILOT_SDK_SKIP_PREFLIGHT", "").strip().lower() in ("1", "true", "yes"):
            return

        token = self.github_token
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }

        # Copilot SDK validates auth against GitHub Cloud user API.
        # Copilot entitlement, for this org, is validated against github.com identity
        # (not the GHES host), so the primary check is the cloud user endpoint. If your
        # org instead routes Copilot through a GHES/GH_HOST setup, GITHUB_API_BASE_URL is
        # checked as a fallback below -- but for a plain github.com-authenticated org this
        # branch simply will not trigger.
        cloud_status = None
        try:
            r = requests.get("https://api.github.com/user", headers=headers, timeout=15)
            cloud_status = r.status_code
            if r.status_code == 200:
                return
        except Exception as exc:
            cloud_status = f"request failed: {exc}"

        enterprise_status = "not configured"
        if self.github_api_base_url:
            try:
                r = requests.get(f"{self.github_api_base_url}/user", headers=headers, timeout=15)
                enterprise_status = r.status_code
                if r.status_code == 200:
                    return
            except Exception as exc:
                enterprise_status = f"request failed: {exc}"

        # Neither host accepted the token -- fail loudly instead of silently proceeding,
        # so the caller gets an actionable message instead of an opaque SDK session error.
        raise RuntimeError(
            "Could not validate COPILOT token against github.com "
            f"(status: {cloud_status})"
            + (f" or {self.github_api_base_url} (status: {enterprise_status})"
               if self.github_api_base_url else "") +
            ". Common causes: (1) token was generated on github.hpe.com instead of "
            "github.com -- Copilot auth for this org goes through github.com identity, "
            "not your GHES host, since github-enterprise.uri is unset in VS Code; "
            "(2) token is a fine-grained PAT missing the 'Copilot Requests' permission; "
            "(3) token has not been SSO-authorized for the HPE org -- on github.com go to "
            "Settings -> Developer settings -> your token -> click 'Authorize' next to the "
            "organization/enterprise; (4) token expired."
        )

    async def _ensure_client(self):
        if self.client is not None:
            return

        if self.use_logged_in_user:
            # Trust the CLI's own cached OAuth session (keychain / ~/.copilot/config.json)
            # instead of validating a bearer token ourselves -- there is no token here to
            # check against api.github.com.
            pass
        else:
            self._preflight_auth_check()

        if SDK_IMPORT_ERROR is not None:
            raise RuntimeError(
                "Copilot SDK is not available. Install with: pip install github-copilot-sdk"
            ) from SDK_IMPORT_ERROR

        if self.cli_url and RuntimeConnection is not None:
            conn = RuntimeConnection.for_uri(self.cli_url)
            self.client = CopilotClient(
                connection=conn,
                github_token=(None if self.use_logged_in_user else (self.github_token or None)),
                use_logged_in_user=self.use_logged_in_user,
            )
        else:
            self.client = CopilotClient(
                github_token=(None if self.use_logged_in_user else (self.github_token or None)),
                use_logged_in_user=self.use_logged_in_user,
            )

        await self.client.start()

    async def _get_or_create_session(self, session_id: str):
        if session_id in self.sessions:
            return self.sessions[session_id]

        await self._ensure_client()

        kwargs = {
            "session_id": session_id,
        }
        if self.model:
            kwargs["model"] = self.model
        if self.github_token and not self.use_logged_in_user:
            kwargs["github_token"] = self.github_token
        if PermissionHandler is not None:
            kwargs["on_permission_request"] = PermissionHandler.approve_all

        try:
            session = await self.client.create_session(**kwargs)
        except Exception as exc:
            msg = str(exc)
            if "Session was not created with authentication info or custom provider" in msg:
                raise RuntimeError(
                    "Session was not authenticated. Set COPILOT_GITHUB_TOKEN, CLOUD_PAT, or GITHUB_TOKEN in .env, "
                    "or configure Vault env vars (COPILOT_TOKEN_VAULT_*), or sign in to Copilot CLI and restart copilot_sdk_service.py."
                ) from exc
            raise

        self.sessions[session_id] = session
        return session

    @staticmethod
    def _extract_content(response):
        if response is None:
            return ""

        if isinstance(response, dict):
            if isinstance(response.get("content"), str):
                return response.get("content", "")
            data = response.get("data")
            if isinstance(data, dict) and isinstance(data.get("content"), str):
                return data.get("content", "")

        data = getattr(response, "data", None)
        if data is not None:
            if isinstance(data, dict) and isinstance(data.get("content"), str):
                return data.get("content", "")
            content = getattr(data, "content", None)
            if isinstance(content, str):
                return content

        content = getattr(response, "content", None)
        if isinstance(content, str):
            return content

        return str(response)

    async def chat(self, session_id: str, message: str):
        session = await self._get_or_create_session(session_id)
        response = await session.send_and_wait(message)
        return self._extract_content(response)

    async def close(self):
        for session in list(self.sessions.values()):
            disconnect = getattr(session, "disconnect", None)
            if callable(disconnect):
                result = disconnect()
                if asyncio.iscoroutine(result):
                    await result
        self.sessions.clear()

        if self.client is not None:
            stop = getattr(self.client, "stop", None)
            if callable(stop):
                result = stop()
                if asyncio.iscoroutine(result):
                    await result
            self.client = None


app = Flask(__name__)
runtime = AsyncRuntime()
service = CopilotSDKService()
REQUEST_TIMEOUT = int(os.getenv("COPILOT_SDK_REQUEST_TIMEOUT", "120"))


@app.route("/health", methods=["GET"])
def health():
    return jsonify(
        {
            "ok": True,
            "sdk_import_ok": SDK_IMPORT_ERROR is None,
            "cli_url": service.cli_url,
            "model": service.model,
            "has_github_token": bool(service.github_token),
            "token_source": service.token_source,
            "token_warning": service.token_warning,
            "github_api_base_url": service.github_api_base_url or None,
            "gh_host": service.gh_host or None,
            "use_logged_in_user": service.use_logged_in_user,
            "active_sessions": len(service.sessions),
        }
    )


@app.route("/api/chat", methods=["POST"])
def api_chat():
    data = request.json or {}
    session_id = str(data.get("sessionId") or uuid.uuid4())
    message = str(data.get("message") or "").strip()

    if not message:
        return jsonify({"error": "message is required"}), 400

    try:
        content = runtime.submit(service.chat(session_id, message), timeout=REQUEST_TIMEOUT)
        return jsonify({"sessionId": session_id, "content": content})
    except concurrent.futures.TimeoutError:
        return jsonify({"error": "Copilot SDK request timed out"}), 504
    except Exception as exc:
        return jsonify({"error": str(exc)}), 500


@app.route("/api/chat/stream", methods=["POST"])
def api_chat_stream_not_implemented():
    return jsonify(
        {
            "error": "Streaming is not implemented in this reference service.",
            "hint": "Use POST /api/chat for non-streaming responses.",
        }
    ), 501


def _shutdown():
    try:
        runtime.submit(service.close(), timeout=10)
    except Exception:
        pass
    runtime.stop()


atexit.register(_shutdown)


if __name__ == "__main__":
    port = int(os.getenv("COPILOT_SDK_SERVICE_PORT", "3000"))
    host = os.getenv("COPILOT_SDK_SERVICE_HOST", "127.0.0.1")
    app.run(host=host, port=port, debug=False)