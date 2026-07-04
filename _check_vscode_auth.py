import sqlite3
import json
import os

db = os.path.expandvars(r'%APPDATA%\Code\User\globalStorage\state.vscdb')
conn = sqlite3.connect(db)
query = "SELECT key, value FROM ItemTable WHERE key LIKE '%github%' OR key LIKE '%copilot%' OR key LIKE '%token%' OR key LIKE '%auth%'"
rows = conn.execute(query).fetchall()
for k, v in rows:
    print(f"KEY: {k}")
    try:
        j = json.loads(v)
        if isinstance(j, list):
            print(f"  LIST len={len(j)}, sample_keys={list(j[0].keys()) if j and isinstance(j[0], dict) else 'n/a'}")
        elif isinstance(j, dict):
            print(f"  DICT keys={list(j.keys())[:6]}")
        else:
            print(f"  TYPE={type(j).__name__}")
    except Exception:
        print(f"  RAW len={len(str(v))}")
conn.close()
