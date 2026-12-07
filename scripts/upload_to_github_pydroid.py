TOKEN = "PEGA_TU_TOKEN_AQUI"
import base64, hashlib, json, os, zipfile, urllib.request, urllib.error

REPO_NAME = "glynn-gray-complex-permanent"
DOI       = "10.5281/zenodo.18993830"
REPO_DESC = f"Classical Boson Sampling Simulation via Parallel Glynn-Gray Complex Permanent (v2.5) | DOI: {DOI} | PolyForm Noncommercial 1.0.0"
ZIP_NAME  = "Pirolo2026_Boson_Sampling_Glynn_Gray_v2.5_Zenodo_Package.zip"
CANONICAL_SHA256 = "1eb2a73bef3b430f9b1036a09fc955f0fca0bd30e916439a2faf27f1cf9fa301"

SEARCH_DIRS = [
    os.getcwd(),
    "/storage/emulated/0/Download",
    "/storage/emulated/0/AAPapers",
]

def gh_req(method, url, token, payload=None):
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    req = urllib.request.Request(
        url, data=data, method=method,
        headers={
            "Authorization": f"token {token}",
            "Accept": "application/vnd.github+json",
            "User-Agent": "Pydroid-GitHub-Uploader",
            "Content-Type": "application/json",
        },
    )
    with urllib.request.urlopen(req, timeout=30) as resp:
        return json.loads(resp.read().decode("utf-8"))

def upload_bytes(user, token, path, raw, msg):
    url = f"https://api.github.com/repos/{user}/{REPO_NAME}/contents/{path}"
    payload = {"message": msg, "content": base64.b64encode(raw).decode("ascii")}
    try:
        existing = gh_req("GET", url, token)
        payload["sha"] = existing["sha"]
    except urllib.error.HTTPError:
        pass
    gh_req("PUT", url, token, payload)
    print(f"  [OK] {path}")

def main():
    token = TOKEN.strip()
    assert token and token != "PEGA_TU_TOKEN_AQUI", "Pega tu GitHub token en la linea 1."

    zip_path = next((os.path.join(d, ZIP_NAME) for d in SEARCH_DIRS if os.path.exists(os.path.join(d, ZIP_NAME))), None)
    assert zip_path, f"No se encontro {ZIP_NAME} en {SEARCH_DIRS}"
    print(f"Usando ZIP: {zip_path}")

    # Optional: if exact frozen boson_permanent_v2_5.cpp is present locally, prefer it to preserve exact SHA-256
    local_cpp = next((os.path.join(d, "boson_permanent_v2_5.cpp") for d in SEARCH_DIRS if os.path.exists(os.path.join(d, "boson_permanent_v2_5.cpp"))), None)
    local_cpp_bytes = None
    if local_cpp:
        raw_cpp = open(local_cpp, "rb").read()
        sha = hashlib.sha256(raw_cpp).hexdigest()
        if sha == CANONICAL_SHA256:
            print(f"Fuente congelada local detectada con SHA-256 exacto: {sha}")
            local_cpp_bytes = raw_cpp

    user = gh_req("GET", "https://api.github.com/user", token)["login"]
    print(f"Autenticado como: {user}")

    try:
        gh_req("POST", "https://api.github.com/user/repos", token, {
            "name": REPO_NAME, "description": REPO_DESC, "private": False
        })
        print(f"Repo creado: https://github.com/{user}/{REPO_NAME}")
    except urllib.error.HTTPError as e:
        if e.code == 422:
            gh_req("PATCH", f"https://api.github.com/repos/{user}/{REPO_NAME}", token, {
                "description": REPO_DESC
            })
            print(f"Repo existente actualizado: https://github.com/{user}/{REPO_NAME}")
        else:
            raise

    with zipfile.ZipFile(zip_path, "r") as zf:
        for name in zf.namelist():
            if name.endswith("/"):
                continue
            raw = zf.read(name)
            if name == "src/boson_permanent_v2_5.cpp" and local_cpp_bytes is not None:
                raw = local_cpp_bytes
            upload_bytes(user, token, name, raw, f"Add {name} (v2.5)")

    print(f"\nListo! Publicado en: https://github.com/{user}/{REPO_NAME}")

if __name__ == "__main__":
    main()
