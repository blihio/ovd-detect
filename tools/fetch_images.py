# -*- coding: utf-8 -*-
"""从 Wikimedia Commons 抓图（可续传 + 限流退避）

    python tools/fetch_images.py --only oscilloscope,"fire hydrant" --per-cat 6
    python tools/fetch_images.py --per-cat 8 --delay 2.5

已存在的类别会按文件名统计，自动只补差额，支持中断后重跑。
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import re
import time
import urllib.error
import urllib.parse
import urllib.request

API = "https://commons.wikimedia.org/w/api.php"
UA = "DSH-CourseProject/1.0 (educational use; student project)"

TARGETS = {
    "oscilloscope": ["Category:Oscilloscopes"],
    "fire hydrant": ["Category:Fire hydrants"],
    "parcel locker": ["Category:Parcel lockers", "Category:Lockers"],
    "air conditioner": ["Category:Air conditioners"],
    "drone": ["Category:Unmanned aerial vehicles", "Category:Quadcopters"],
    "soldering iron": ["Category:Soldering irons"],
    "fire extinguisher": ["Category:Fire extinguishers"],
    "projector": ["Category:Video projectors"],
    "whiteboard": ["Category:Whiteboards"],
    "tripod": ["Category:Tripods"],
    "cup": ["Category:Cups"],
    "laptop": ["Category:Laptops"],
    "chair": ["Category:Chairs"],
    "backpack": ["Category:Backpacks"],
    "bicycle": ["Category:Bicycles"],
    "book": ["Category:Books"],
    "headphone": ["Category:Headphones"],
    "traffic light": ["Category:Traffic lights"],
}

BACKOFF = [0, 8, 20, 45, 90]


def api(params, retries=4):
    p = dict(params)
    p.setdefault("format", "json")
    url = API + "?" + urllib.parse.urlencode(p)
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=40) as r:
                return json.loads(r.read())
        except Exception:
            if attempt == retries - 1:
                return {}
            time.sleep(BACKOFF[min(attempt + 1, len(BACKOFF) - 1)])
    return {}


def category_files(cat, limit=60):
    d = api({"action": "query", "list": "categorymembers",
             "cmtitle": cat, "cmtype": "file", "cmlimit": limit})
    return [m["title"] for m in d.get("query", {}).get("categorymembers", [])]


def image_info(titles):
    out = {}
    for i in range(0, len(titles), 20):
        d = api({"action": "query", "titles": "|".join(titles[i:i + 20]),
                 "prop": "imageinfo", "iiprop": "url|size|extmetadata",
                 "iiurlwidth": 1024})
        for page in d.get("query", {}).get("pages", {}).values():
            info = (page.get("imageinfo") or [None])[0]
            if not info:
                continue
            meta = info.get("extmetadata", {})
            out[page["title"]] = {
                "thumb": info.get("thumburl") or info.get("url"),
                "width": info.get("width", 0),
                "page": info.get("descriptionurl", ""),
                "license": (meta.get("LicenseShortName", {}) or {}).get("value", ""),
                "author": re.sub(r"<[^>]+>", "", (meta.get("Artist", {}) or {}).get("value", ""))[:80],
            }
        time.sleep(1.0)
    return out


def download(url, path, retries=5):
    for attempt in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=60) as r:
                data = r.read()
            if len(data) < 3000:
                raise ValueError("文件过小")
            with open(path, "wb") as f:
                f.write(data)
            return True
        except urllib.error.HTTPError as e:
            if e.code == 429:
                wait = BACKOFF[min(attempt + 1, len(BACKOFF) - 1)]
                print(f"      限流，等待 {wait}s 重试 ({attempt+1}/{retries})")
                time.sleep(wait)
            elif attempt == retries - 1:
                return False
            else:
                time.sleep(BACKOFF[min(attempt + 1, len(BACKOFF) - 1)])
        except Exception:
            if attempt == retries - 1:
                return False
            time.sleep(BACKOFF[min(attempt + 1, len(BACKOFF) - 1)])
    return False


def existing_counts(out_dir):
    counts = {}
    if not os.path.isdir(out_dir):
        return counts
    for fn in os.listdir(out_dir):
        m = re.match(r"^\d+_(.+?)\.\w+$", fn)
        if m:
            key = m.group(1).replace("_", " ")
            counts[key] = counts.get(key, 0) + 1
    return counts


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default="data/raw/downloads")
    ap.add_argument("--per-cat", type=int, default=8)
    ap.add_argument("--only", default="", help="逗号分隔的类别名")
    ap.add_argument("--delay", type=float, default=1.8)
    args = ap.parse_args()

    os.makedirs(args.out, exist_ok=True)
    have = existing_counts(args.out)
    manifest_path = os.path.join(args.out, "_manifest.csv")
    rows = []
    if os.path.exists(manifest_path):
        with open(manifest_path, encoding="utf-8-sig") as f:
            rows = list(csv.DictReader(f))

    only = [x.strip() for x in args.only.split(",") if x.strip()] if args.only else None
    targets = {k: v for k, v in TARGETS.items() if (not only or k in only)}

    max_n = 0
    for r in rows:
        m = re.match(r"^(\d+)", r.get("file", ""))
        if m:
            max_n = max(max_n, int(m.group(1)))

    total_new = 0
    for cat, cats in targets.items():
        need = args.per_cat - have.get(cat, 0)
        if need <= 0:
            print(f"  {cat:<18} 已有 {have.get(cat,0)} 张，跳过")
            continue
        titles = []
        for cc in cats:
            titles += category_files(cc)
            if len(titles) >= need * 6:
                break
        seen, uniq = set(), []
        for t in titles:
            if t not in seen:
                seen.add(t)
                uniq.append(t)

        infos = image_info(uniq[: need * 6])
        got = 0
        for title, meta in infos.items():
            if got >= need:
                break
            url = meta.get("thumb")
            if not url or url.lower().endswith(".svg") or meta.get("width", 0) < 400:
                continue
            ext = os.path.splitext(url.split("?")[0])[1].lower()
            if ext not in (".jpg", ".jpeg", ".png", ".webp"):
                ext = ".jpg"
            fname = f"{max_n + total_new + 1:04d}_{cat.replace(' ', '_')}{ext}"
            path = os.path.join(args.out, fname)
            if download(url, path):
                total_new += 1
                got += 1
                rows.append({"file": fname, "category": cat, "title": title,
                             "license": meta.get("license", ""),
                             "author": meta.get("author", ""),
                             "source": meta.get("page", "")})
                print(f"  {cat:<18} [{got}/{need}] {fname}")
            time.sleep(args.delay)
        print(f"  {cat:<18} 本轮新增 {got} 张")

    with open(manifest_path, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=["file", "category", "title",
                                          "license", "author", "source"])
        w.writeheader()
        w.writerows(rows)

    print(f"\n本轮新增 {total_new} 张，清单共 {len(rows)} 条")


if __name__ == "__main__":
    main()