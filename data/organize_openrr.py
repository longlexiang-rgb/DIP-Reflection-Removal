# -*- coding: utf-8 -*-
r"""
OpenRR-5k 解压 + 重排 + 结构校验

把四个 zip 解压并统一成:
    OpenRR-5k/train/blended        5000 张输入
    OpenRR-5k/train/transmission   5000 张 GT
    OpenRR-5k/val/blended           300 张输入
    OpenRR-5k/val/transmission      300 张 GT
    OpenRR-5k/test/blended          100 张输入

过滤 macOS 垃圾: __MACOSX/、._*、.DS_Store
校验: 文件数、文件名集合是否一一对应、抽样尺寸是否一致
产物: _check/val_check.jpg 对比图

用法: D:\py\python.exe organize_openrr.py
"""
import os
import sys
import json
import shutil
import zipfile

try:
    sys.stdout.reconfigure(encoding="utf-8", errors="replace")
except Exception:
    pass

from PIL import Image, ImageDraw

BASE = os.path.dirname(os.path.abspath(__file__))
DATA = os.path.join(BASE, "OpenRR-5k")

# zip 文件 -> [(包内前缀, 目标子目录), ...]
JOBS = [
    ("trian_5k.zip", {
        "trian_5k/blended/": "train/blended",
        "trian_5k/transmission_layer/": "train/transmission",
    }),
    ("val_300_blended.zip", {"val_300/blended/": "val/blended"}),
    ("val_300_transmission.zip", {"transmission_layer/": "val/transmission"}),
    ("test_100_blended.zip", {"test_100_blended/": "test/blended"}),
]


def log(m):
    print(m, flush=True)


def is_junk(name, base):
    if "__MACOSX" in name:
        return True
    if base.startswith("._") or base in (".DS_Store", ""):
        return True
    return False


def extract(zip_name, mapping):
    zp = os.path.join(DATA, zip_name)
    counts = {}
    junk = 0
    with zipfile.ZipFile(zp) as z:
        entries = z.infolist()
        for i, info in enumerate(entries, 1):
            name = info.filename
            if info.is_dir():
                continue
            base = name.rsplit("/", 1)[-1]
            if is_junk(name, base):
                junk += 1
                continue
            for prefix, outdir in mapping.items():
                if name.startswith(prefix):
                    rel = name[len(prefix):]
                    if "/" in rel:
                        break
                    dst = os.path.join(DATA, outdir, rel)
                    os.makedirs(os.path.dirname(dst), exist_ok=True)
                    with z.open(info) as src, open(dst, "wb") as f:
                        shutil.copyfileobj(src, f, 1 << 20)
                    counts[outdir] = counts.get(outdir, 0) + 1
                    break
            if i % 2000 == 0:
                log(f"       ... 已处理 {i}/{len(entries)} 条")
    return counts, junk


def main():
    log("=" * 68)
    t_counts = {}
    t_junk = {}
    for zip_name, mapping in JOBS:
        log(f"解压 {zip_name} ...")
        c, j = extract(zip_name, mapping)
        t_counts.update(c)
        t_junk[zip_name] = j
        for k, v in c.items():
            log(f"       -> {k:22s} {v} 张")
        log(f"       丢弃 macOS 垃圾 {j} 条")

    log("")
    log("=" * 68)
    log("结构校验")
    ok = True

    dirs = ["train/blended", "train/transmission", "val/blended",
            "val/transmission", "test/blended"]
    listing = {}
    for d in dirs:
        p = os.path.join(DATA, d)
        files = sorted(f for f in os.listdir(p) if f.lower().endswith((".jpg", ".png")))
        listing[d] = files
        log(f"  {d:22s} {len(files):5d} 张")

    for split in ["train", "val"]:
        a = set(listing[f"{split}/blended"])
        b = set(listing[f"{split}/transmission"])
        if a == b:
            log(f"  [{split}] 输入与 GT 文件名完全一一对应 ✓")
        else:
            ok = False
            log(f"  [{split}] !! 文件名不匹配：仅输入有 {len(a-b)} 个，仅 GT 有 {len(b-a)} 个")
            log(f"         仅输入: {sorted(a-b)[:5]}")
            log(f"         仅 GT : {sorted(b-a)[:5]}")

    # 抽样比尺寸
    log("  抽样检查尺寸（blended 与 GT 必须同尺寸）:")
    samples = listing["val/blended"][:5]
    for s in samples:
        pb = os.path.join(DATA, "val/blended", s)
        pt = os.path.join(DATA, "val/transmission", s)
        wb, hb = Image.open(pb).size
        wt, ht = Image.open(pt).size
        flag = "OK" if (wb, hb) == (wt, ht) else "!! 不一致"
        log(f"     {s:16s} blended {wb}x{hb}  gt {wt}x{ht}  {flag}")
        if (wb, hb) != (wt, ht):
            ok = False

    # 生成对比图
    ck = os.path.join(DATA, "_check")
    os.makedirs(ck, exist_ok=True)
    picks = samples[:3]
    H = 320
    tiles = []
    for s in picks:
        row = []
        for sub in ["val/blended", "val/transmission"]:
            im = Image.open(os.path.join(DATA, sub, s)).convert("RGB")
            w, h = im.size
            im = im.resize((int(w * H / h), H))
            row.append(im)
        tiles.append((s, row))
    pad, lbl = 8, 22
    W = max(t[1][0].width + t[1][1].width for t in tiles) + pad * 3
    Hc = (H + lbl + pad) * len(tiles) + pad
    canvas = Image.new("RGB", (W, Hc), (255, 255, 255))
    dr = ImageDraw.Draw(canvas)
    y = pad
    for name, (a, b) in tiles:
        dr.text((pad, y), f"{name}    left = blended (input)    right = transmission (GT)", fill=(0, 0, 0))
        y += lbl
        canvas.paste(a, (pad, y))
        canvas.paste(b, (pad * 2 + a.width, y))
        y += H + pad
    out = os.path.join(ck, "val_check.jpg")
    canvas.save(out, quality=88)
    log("")
    log(f"对比图已生成: {out}")

    report = {"counts": t_counts, "junk_removed": t_junk,
              "files": {k: len(v) for k, v in listing.items()}, "all_ok": ok}
    with open(os.path.join(DATA, "_check", "report.json"), "w", encoding="utf-8") as f:
        json.dump(report, f, ensure_ascii=False, indent=2)
    log(json.dumps(report, ensure_ascii=False))
    log("=" * 68)
    return 0 if ok else 1


if __name__ == "__main__":
    sys.exit(main())
