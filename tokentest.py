from dotenv import load_dotenv
import os, requests
load_dotenv()

token = (os.getenv("COPILOT_GITHUB_TOKEN") or os.getenv("GITHUB_TOKEN") or "").strip().strip('"').strip("'")
api_base = (os.getenv("GITHUB_API_BASE_URL") or "https://github.hpe.com/api/v3").rstrip("/")
url = f"{api_base}/user"

headers = {
	"Authorization": f"Bearer {token}",
	"Accept": "application/vnd.github+json",
}

resp = requests.get(url, headers=headers, timeout=20)
try:
	body = resp.json()
except Exception:
	body = {}

print("url", url)
print("status", resp.status_code)
print("login", body.get("login"))
print("message", body.get("message"))