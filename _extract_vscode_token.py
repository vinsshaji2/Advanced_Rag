import sqlite3
import json
import os

db = os.path.expandvars(r'%APPDATA%\Code\User\globalStorage\state.vscdb')
conn = sqlite3.connect(db)

# Read the github auth secret
key = 'secret://{"extensionId":"vscode.github-authentication","key":"github.auth"}'
rows = conn.execute('SELECT value FROM ItemTable WHERE key=?', (key,)).fetchall()
for row in rows:
    data = json.loads(row[0])
    enc_type = data.get('type')
    enc_data = data.get('data', '')
    print(f'Encryption type: {enc_type}')
    
    if enc_type == 'Buffer' and isinstance(enc_data, list):
        # Convert buffer (array of integers) to bytes
        encrypted_bytes = bytes(enc_data)
        print(f'Encrypted bytes length: {len(encrypted_bytes)}')
        
        try:
            import win32crypt
            # DPAPI decrypt
            flags = 0
            desc, decrypted = win32crypt.CryptUnprotectData(encrypted_bytes, None, None, None, flags)
            token_str = decrypted.decode('utf-8')
            # Parse the JSON session array
            sessions = json.loads(token_str)
            print(f'Decrypted: found {len(sessions)} session(s)')
            for i, s in enumerate(sessions):
                acc = s.get('account', {})
                tok = s.get('accessToken', '')
                scope = s.get('scope', '')
                print(f"\nSession {i+1}:")
                print(f"  Account: {acc.get('label','?')}")
                print(f"  Account ID: {acc.get('id','?')}")
                print(f"  Token: {tok[:16]}...")
                print(f"  Scopes: {scope[:120]}")
                
                # Test the token against github.com
                if tok:
                    import requests
                    h = {'Authorization': f'Bearer {tok}', 'Accept': 'application/vnd.github+json'}
                    try:
                        r = requests.get('https://api.github.com/user', headers=h, timeout=5)
                        print(f"  User API: {r.status_code}")
                        if r.status_code == 200:
                            u = r.json()
                            print(f"    Logged in as: {u.get('login','?')}")
                    except Exception as exc:
                        print(f"  User API: error - {exc}")
        except Exception as exc:
            print(f'Decryption error: {type(exc).__name__}: {exc}')
    else:
        print(f'Unexpected type or format: {enc_type}')

conn.close()
