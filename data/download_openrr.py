# -*- coding: utf-8 -*-
r"""
下载 OpenRR-5k 数据集（hf-mirror.com 直链）+ 官方代码仓库（GitHub）

数据卷: https://hf-mirror.com/datasets/qiuzhangTiTi/OpenRR-5k
代码卷: https://github.com/caijie0620/OpenRR-5k

支持断点续传：中断后重跑本脚本会从 .part 文件继续。

用法: D:\py\python.exe download_openrr.py
"""
import os
import sys
import time
import hashlib
import shutil
import zipfile
import urllib.request

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
    sys.stderr.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

import requests

# ---------- 路径与地址 ----------
BASE = os.path.dirname(os.path.abspath(__file__))
DEST = os.path.join(BASE, "OpenRR-5k")
CODE = os.path.join(BASE, "code")

BASE_URL = "https://hf-mirror.com/datasets/qiuzhangTiTi/OpenRR-5k/resolve/main/"
UA = {"User-Agent": "Mozilla/5.0 (Windows NT 10.0; Win64; x64)"}

REPO = "qiuzhangTiTi/OpenRR-5k"

# (文件名, 字节数, 官方 sha256) —— 小的排前面，先看到进展
FILES = [
    ("test_100_blended.zip",     26550613,  "bbb358562d07d02e315c3b79ca5a22742e2bab05ffa9c440ecf52afcfea71fcc"),
    ("val_300_blended.zip",      126841345, "d756cd187eadfce433d9243028664d74ea6f9ce66dbb763d4fc5cfe759e0f4c0"),
    ("val_300_transmission.zip", 275264051, "6b9a0f6d75df8d134e0b04fa537111edfd5f129779c249c8a9dbaee3c7c85756"),
    ("trian_5k.zip",             4325661522, "1cf19c685e4e357b0e0359727419b96a967ac211ec91826ba4e0b4609e023557"),
]

GITHUB_ZIP = "https://codeload.github.com/caijie0620/OpenRR-5k/zip/refs/heads/main"


def log(msg):
    print(msg, flush=True)


def gb(n):
    return n / (1024 ** 3)


def disk_free_gb(path):
    p = os.path.abspath(path)
    while p and not os.path.exists(p):
        p = os.path.dirname(p)
    return gb(shutil.disk_usage(p).free)


def sha256_of(path, chunk=16 << 20):
    h = hashlib.sha256()
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def fetch(name, size, max_try=5):
    """流式下载，支持 Range 断点续传，返回最终文件路径"""
    url = BASE_URL + name
    target = os.path.join(DEST, name)
    part = target + ".part"

    for attempt in range(1, max_try + 1):
        have = os.path.getsize(part) if os.path.exists(part) else 0
        if have > size:
            os.remove(part)
            have = 0
        if have == size:
            os.replace(part, target)
            return target

        headers = dict(UA)
        if have:
            headers["Range"] = f"bytes={have}-"
            log(f"[down] 断点续传：从 {gb(have):.2f} GiB 处继续（第 {attempt} 次尝试）")
        else:
            log(f"[down] 开始下载（第 {attempt} 次尝试）")

        try:
            with requests.get(url, headers=headers, stream=True,
                              timeout=(30, 90), allow_redirects=True) as r:
                if r.status_code == 416:          # 已经下完
                    os.replace(part, target)
                    return target
                r.raise_for_status()

                mode = "ab" if (r.status_code == 206 and have) else "wb"
                got = have if mode == "ab" else 0
                t0 = time.time()
                last_t, last_n = t0, got

                with open(part, mode) as f:
                    for chunk in r.iter_content(1 << 20):
                        if not chunk:
                            continue
                        f.write(chunk)
                        got += len(chunk)
                        now = time.time()
                        if now - last_t >= 30:
                            sp = (got - last_n) / (now - last_t) / (1024 ** 2)
                            eta = (size - got) / max(sp, 0.01) / 60
                            log(f"       {got/size*100:5.1f}%  {gb(got):.2f}/{gb(size):.2f} GiB"
                                f"  {sp:5.1f} MB/s  剩余约 {eta:.0f} 分钟")
                            last_t, last_n = now, got

                if got == size:
                    os.replace(part, target)
                    log(f"[down] 完成，用时 {(time.time()-t0)/60:.1f} 分钟")
                    return target
                log(f"[down] 本次只拿到 {gb(got):.2f} GiB，继续重试")
        except Exception as e:
            log(f"[down] 出错：{type(e).__name__}: {e}")
            time.sleep(3)

    raise RuntimeError(f"{name} 下载失败，已重试 {max_try} 次（.part 已保留，可重跑续传）")


def download_github_zip():
    os.makedirs(CODE, exist_ok=True)
    target = os.path.join(CODE, "OpenRR-5k-main.zip")
    if not (os.path.exists(target) and os.path.getsize(target) > 10000):
        log(f"[code] 下载 {GITHUB_ZIP}")
        req = urllib.request.Request(GITHUB_ZIP, headers=UA)
        tmp = target + ".part"
        with urllib.request.urlopen(req, timeout=60) as r, open(tmp, "wb") as f:
            shutil.copyfileobj(r, f)
        os.replace(tmp, target)
        log(f"[code] 完成 {os.path.getsize(target)} 字节")
    with zipfile.ZipFile(target) as z:
        names = z.namelist()
        log(f"[code] 压缩包内 {len(names)} 个条目:")
        for n in names:
            log("       " + n)
        z.extractall(CODE)
    log("[code] 已解压到 " + CODE)


def main():
    log("=" * 68)
    log("OpenRR-5k 下载器  |  源: hf-mirror.com 直链 + Range 续传")
    log("数据目录: " + DEST)
    log(f"D 盘可用空间: {disk_free_gb(BASE):.1f} GiB  (本次约 4.5 GiB)")
    log("=" * 68)

    need = sum(s for _, s, _ in FILES)
    if disk_free_gb(BASE) < gb(need) + 1.0:
        log("!! 磁盘空间不足，已中止。")
        return 2

    os.makedirs(DEST, exist_ok=True)
    t_all = time.time()
    ok, bad = [], []

    for idx, (name, size, sha) in enumerate(FILES, 1):
        target = os.path.join(DEST, name)
        log("")
        log(f"--- ({idx}/{len(FILES)}) {name}   {gb(size):.2f} GiB ---")

        if os.path.exists(target) and os.path.getsize(target) == size:
            log("[skip] 已存在且大小一致")
        else:
            target = fetch(name, size)

        log("[hash] 校验 SHA256 ...")
        actual = sha256_of(target)
        if actual == sha:
            log("[hash] OK")
            ok.append(name)
        else:
            log("[hash] !! 不匹配")
            log("       期望 " + sha)
            log("       实际 " + actual)
            bad.append(name)

        try:
            with zipfile.ZipFile(target) as z:
                names = z.namelist()
                dirs = sorted({n.rsplit("/", 1)[0] for n in names if "/" in n})
                log(f"[list] 条目 {len(names)} 个；目录 {len(dirs)} 个")
                for d in dirs[:6]:
                    log("       " + d + "/")
                if len(dirs) > 6:
                    log(f"       ... 另有 {len(dirs)-6} 个目录")
                log("       示例: " + ", ".join(os.path.basename(n) for n in names[:6]))
        except Exception as e:
            log(f"[list] 读取 zip 失败: {e}")

    log("")
    log("=" * 68)
    log(f"数据下载结束，总用时 {(time.time()-t_all)/60:.1f} 分钟")
    log(f"校验通过 {len(ok)} 个: " + ", ".join(ok))
    if bad:
        log("校验失败: " + ", ".join(bad))
    try:
        download_github_zip()
    except Exception as e:
        log(f"[code] 下载失败: {e}")
        log("[code] 可手动执行: git clone https://github.com/caijie0620/OpenRR-5k.git")
    log("=" * 68)
    return 0 if not bad else 1


if __name__ == "__main__":
    sys.exit(main())
