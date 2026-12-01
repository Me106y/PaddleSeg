import time, sys, io, zipfile, hashlib
from playwright.sync_api import sync_playwright

CHROME = "/Applications/Google Chrome.app/Contents/MacOS/Google Chrome"
PROFILE = "/tmp/overleaf_profile"
PID = "6adefaf7c0b369a348ae76c0"
BASE = "/Users/Zhuanz/Desktop/PaddleSeg/IMWUT_vA_system"
FILES = ["main.tex", "references.bib", "figure6.pdf"]


def md5(b):
    return hashlib.md5(b).hexdigest()


def cloud_md5s(ctx):
    """下载云端 zip，返回 {文件名: md5}。"""
    r = ctx.request.get(f"https://www.overleaf.com/project/{PID}/download/zip", timeout=120000)
    if r.body()[:2] != b'PK':
        return {}
    zf = zipfile.ZipFile(io.BytesIO(r.body()))
    out = {}
    for name in FILES:
        try:
            out[name] = md5(zf.read(name))
        except KeyError:
            pass
    return out


def open_upload_dialog(pg, attempts=3):
    for _ in range(attempts):
        try:
            pg.keyboard.press("Escape")
            time.sleep(1)
            if pg.locator("button:has-text('File')").count() > 0:
                pg.locator("button:has-text('File')").first.click()
            time.sleep(2)
            for sel in ["[role='menuitem']:has-text('Upload')", "li:has-text('Upload')", "text=Upload"]:
                if pg.locator(sel).count() > 0:
                    pg.locator(sel).first.click(); break
            time.sleep(3)
            if pg.locator("input[type='file']").count() > 0:
                return True
        except Exception:
            pass
        time.sleep(2)
    return False


with sync_playwright() as p:
    ctx = p.chromium.launch_persistent_context(
        user_data_dir=PROFILE, executable_path=CHROME,
        headless=False, viewport={"width": 1440, "height": 920},
        args=["--no-first-run", "--no-default-browser-check",
              "--disable-blink-features=AutomationControlled"])

    # 先比对，只传有变化的文件
    remote = cloud_md5s(ctx)
    todo = []
    for name in FILES:
        local = md5(open(f"{BASE}/{name}", 'rb').read())
        if remote.get(name) == local:
            print(f"  {name}: 云端已一致，跳过")
        else:
            print(f"  {name}: 需要上传（cloud={remote.get(name, '缺失')[:12] if remote.get(name) else '缺失'} local={local[:12]}）")
            todo.append(f"{BASE}/{name}")

    if not todo:
        print("无需上传")
        ctx.close(); sys.exit(0)

    pg = ctx.pages[0] if ctx.pages else ctx.new_page()
    pg.goto("https://www.overleaf.com/project", timeout=90000, wait_until="domcontentloaded"); time.sleep(6)
    print("login url:", pg.url)
    pg.goto(f"https://www.overleaf.com/project/{PID}", timeout=90000, wait_until="domcontentloaded"); time.sleep(9)
    try:
        if pg.locator("button:has-text('Accept all cookies')").count() > 0:
            pg.locator("button:has-text('Accept all cookies')").first.click(); time.sleep(1)
    except Exception:
        pass

    failed = []
    for path in todo:
        name = path.split("/")[-1]
        if not open_upload_dialog(pg):
            print(f"  {name}: 找不到上传入口"); failed.append(name); continue
        try:
            pg.locator("input[type='file']").first.set_input_files(path)
        except Exception as e:
            print(f"  {name}: 选择文件失败 {type(e).__name__}"); failed.append(name); continue
        time.sleep(3)
        confirmed = False
        for sel in ["button:has-text('Overwrite')", "button:has-text('Replace')", "button:has-text('OK')"]:
            try:
                if pg.locator(sel).count() > 0:
                    pg.locator(sel).first.click(); confirmed = True; break
            except Exception:
                pass
        print(f"  {name}: uploaded, overwrite={confirmed}")
        time.sleep(4)

    time.sleep(4)
    ctx.close()
    if failed:
        print("失败文件:", failed); sys.exit(1)
