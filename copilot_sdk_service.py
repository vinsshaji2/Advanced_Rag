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
        self.github_token = (
            os.getenv("COPILOT_GITHUB_TOKEN", "").strip()
            or os.getenv("GITHUB_TOKEN", "").strip()
        )
        self.github_api_base_url = os.getenv("GITHUB_API_BASE_URL", "").strip().rstrip("/")

    def _preflight_auth_check(self):
        if not self.github_token:
            return

        token = self.github_token.strip().strip('"').strip("'")
        headers = {
            "Authorization": f"Bearer {token}",
            "Accept": "application/vnd.github+json",
        }

        # Copilot SDK validates auth against GitHub Cloud user API.
        cloud_ok = False
        try:
            r = requests.get("https://api.github.com/user", headers=headers, timeout=15)
            cloud_ok = r.status_code == 200
        except Exception:
            pass

        if cloud_ok:
            return

        # If enterprise API works but cloud fails, the token is GHES-only.
        if self.github_api_base_url:
            try:
                r = requests.get(f"{self.github_api_base_url}/user", headers=headers, timeout=15)
                if r.status_code == 200:
                    raise RuntimeError(
                        "Token is valid for GitHub Enterprise Server but not for GitHub Cloud. "
                        "Copilot SDK session auth requires a cloud-compatible Copilot token "
                        "(for example github_pat_/gho_/ghu_ with Copilot entitlement), or use BYOK provider mode."
                    )
            except RuntimeError:
                raise
            except Exception:
                pass

    async def _ensure_client(self):
        if self.client is not None:
            return

        self._preflight_auth_check()

        if SDK_IMPORT_ERROR is not None:
            raise RuntimeError(
                "Copilot SDK is not available. Install with: pip install github-copilot-sdk"
            ) from SDK_IMPORT_ERROR

        if self.cli_url and RuntimeConnection is not None:
            conn = RuntimeConnection.for_uri(self.cli_url)
            self.client = CopilotClient(
                connection=conn,
                github_token=(self.github_token or None),
                use_logged_in_user=False,
            )
        else:
            self.client = CopilotClient(
                github_token=(self.github_token or None),
                use_logged_in_user=False,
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
        if self.github_token:
            kwargs["github_token"] = self.github_token
        if PermissionHandler is not None:
            kwargs["on_permission_request"] = PermissionHandler.approve_all

        try:
            session = await self.client.create_session(**kwargs)
        except Exception as exc:
            msg = str(exc)
            if "Session was not created with authentication info or custom provider" in msg:
                raise RuntimeError(
                    "Session was not authenticated. Set COPILOT_GITHUB_TOKEN (or GITHUB_TOKEN) in .env, "
                    "or sign in to Copilot CLI and restart copilot_sdk_service.py."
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
