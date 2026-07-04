"""
Diagnose Copilot SDK authentication for GitHub Cloud token flows.

Resolution order:
1) COPILOT_GITHUB_TOKEN
2) CLOUD_PAT
3) GITHUB_TOKEN
4) Vault secret lookup (COPILOT_TOKEN_VAULT_*)
"""

import asyncio
import os
import uuid

import requests
from dotenv import load_dotenv

try:
    from copilot import CopilotClient
except Exception as exc:  # pragma: no cover
    CopilotClient = None
    SDK_IMPORT_ERROR = exc
else:
    SDK_IMPORT_ERROR = None


load_dotenv()


def _clean(v: str) -> str:
    return (v or "").strip().strip('"').strip("'")


def _read_token_from_vault():
    vault_addr = os.getenv("COPILOT_TOKEN_VAULT_ADDR", "").strip().rstrip("/")
    secret_path = os.getenv("COPILOT_TOKEN_VAULT_SECRET_PATH", "").strip().lstrip("/")
    vault_token = _clean(os.getenv("COPILOT_TOKEN_VAULT_TOKEN", ""))
    if not (vault_addr and secret_path and vault_token):
        return "", ""

    field = os.getenv("COPILOT_TOKEN_VAULT_SECRET_FIELD", "cloud_pat").strip() or "cloud_pat"
    kv_version = os.getenv("COPILOT_TOKEN_VAULT_KV_VERSION", "2").strip()
    namespace = os.getenv("COPILOT_TOKEN_VAULT_NAMESPACE", "").strip()

    headers = {"X-Vault-Token": vault_token}
    if namespace:
        headers["X-Vault-Namespace"] = namespace

    url = f"{vault_addr}/v1/{secret_path}"
    r = requests.get(url, headers=headers, timeout=15)
    r.raise_for_status()
    payload = r.json() if r.content else {}

    if kv_version == "2":
        secret_data = ((payload.get("data") or {}).get("data") or {})
    else:
        secret_data = payload.get("data") or {}

    token = _clean(secret_data.get(field, ""))
    if not token:
        raise RuntimeError(f"Vault secret '{secret_path}' missing field '{field}'")
    return token, f"vault:{secret_path}#{field}"


def resolve_token():
    val = _clean(os.getenv("COPILOT_GITHUB_TOKEN", ""))
    if val:
        return val, "env:COPILOT_GITHUB_TOKEN"

    val = _clean(os.getenv("CLOUD_PAT", ""))
    if val:
        return val, "env:CLOUD_PAT"

    val = _clean(os.getenv("GITHUB_TOKEN", ""))
    if val:
        return val, "env:GITHUB_TOKEN"

    token, source = _read_token_from_vault()
    return token, source


def probe_cloud_user(token: str):
    headers = {
        "Authorization": f"Bearer {token}",
        "Accept": "application/vnd.github+json",
    }
    r = requests.get("https://api.github.com/user", headers=headers, timeout=20)
    body = {}
    try:
        body = r.json()
    except Exception:
        pass
    return r.status_code, body


async def try_sdk_session(token: str):
    client = CopilotClient(github_token=token, use_logged_in_user=False)
    await client.start()
    sid = f"diag-{uuid.uuid4()}"
    try:
        sess = await client.create_session(session_id=sid, github_token=token)
        resp = await sess.send_and_wait("Reply with: SDK auth OK")
        print("sdk_session", "ok")
        print("sdk_reply", str(getattr(resp, "content", ""))[:120])
    finally:
        stop = getattr(client, "stop", None)
        if callable(stop):
            result = stop()
            if asyncio.iscoroutine(result):
                await result


def main():
    token, source = resolve_token()
    print("token_source", source or "none")

    if not token:
        print("error", "No token resolved. Set COPILOT_GITHUB_TOKEN/CLOUD_PAT/GITHUB_TOKEN or Vault env vars.")
        return

    status, body = probe_cloud_user(token)
    print("cloud_user_status", status)
    print("cloud_user_login", body.get("login"))
    print("cloud_user_message", body.get("message"))

    if status != 200:
        print(
            "hint",
            "Token was not accepted by github.com/api/user. If your VS Code "
            "github-enterprise.uri setting is blank, Copilot auth for your org goes "
            "through github.com identity -- generate the token there (not on your GHES "
            "host), make sure it is a fine-grained PAT with the 'Copilot Requests' "
            "permission (or a classic PAT), and if your org enforces SSO, authorize the "
            "token for that org/enterprise on the token's settings page on github.com.",
        )

    if SDK_IMPORT_ERROR is not None:
        print("sdk_import", f"error: {SDK_IMPORT_ERROR}")
        return

    if status != 200:
        print("sdk_session", "skipped (cloud auth not valid)")
        return

    try:
        asyncio.run(try_sdk_session(token))
    except Exception as exc:
        print("sdk_session", "error")
        print("sdk_error", str(exc))


if __name__ == "__main__":
    main()