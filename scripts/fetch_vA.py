import zipfile, io
from playwright.sync_api import sync_playwright
CHROME="/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"; PROFILE="/tmp/overleaf_profile"
with sync_playwright() as p:
    ctx=p.chromium.launch_persistent_context(user_data_dir=PROFILE, executable_path=CHROME,
        headless=True, args=["--no-first-run","--no-default-browser-check","--disable-blink-features=AutomationControlled"])
    r=ctx.request.get("https://www.overleaf.com/project/6adefaf7c0b369a348ae76c0/download/zip", timeout=120000)
    data=r.body()
    zf=zipfile.ZipFile(io.BytesIO(data))
    open('/tmp/cloud_vA.tex','wb').write(zf.read('main.tex'))
    print("saved /tmp/cloud_vA.tex", len(zf.read('main.tex')))
    ctx.close()
