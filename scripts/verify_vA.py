import zipfile, io, hashlib, sys
from playwright.sync_api import sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROFILE = "/tmp/overleaf_profile"
PID = "6adefaf7c0b369a348ae76c0"
BASE = "/Users/Zhuanz/Desktop/PaddleSeg/IMWUT_vA_system"
FILES = ["main.tex", "references.bib", "figure6.pdf"]

def md5(b): return hashlib.md5(b).hexdigest()

with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=PROFILE, executable_path=CHROME, headless=True,
        args=["--no-first-run", "--no-default-browser-check",
              "--disable-blink-features=AutomationControlled"])
    r = ctx.request.get(f"https://www.overleaf.com/project/{PID}/download/zip", timeout=120000)
    data = r.body()
    if data[:2] != b'PK':
        print("not zip, status", r.status)
        ctx.close(); sys.exit(1)

    zf = zipfile.ZipFile(io.BytesIO(data))
    ok = True
    for name in FILES:
        try:
            cloud = zf.read(name)
        except KeyError:
            print(f"{name}: 云端缺失"); ok = False; continue
        local = open(f"{BASE}/{name}", 'rb').read()
        same = md5(cloud) == md5(local)
        ok = ok and same
        print(f"{name}: match={same}  local={md5(local)[:12]} cloud={md5(cloud)[:12]}")

    txt = zf.read('main.tex').decode('utf-8', 'ignore')
    print("has wang2004image cite:", "wang2004image" in txt)
    ctx.close()
    sys.exit(0 if ok else 1)
