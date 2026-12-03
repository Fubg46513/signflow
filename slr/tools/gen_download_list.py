"""生成 CSL-Daily 骨架(.pose)的直链清单，供迅雷 / aria2 / curl 批量下载。

为什么需要这个脚本：
    HF 的 `resolve` 链接会 302 到带签名的 CDN（有效期 1 小时），而且仓库有
    20654 个文件、没有现成的"下载全部"按钮。这个脚本从 HF API 拉完整文件树
    （含每个文件的确切字节数），生成：
        hf_links/urls_all.txt      全部直链，一行一个（迅雷批量粘贴用）
        hf_links/batch_XXX.txt     分片，每片 N 个（迅雷一次别塞两万个）
        hf_links/manifest.csv      path,size  下完用它校验完整性
        hf_links/aria2_input.txt   aria2c -i 的输入（保留目录结构）

用法：
    python tools/gen_download_list.py                       # 全量 20654 个
    python tools/gen_download_list.py --skip-have           # 跳过本地已转好的 npz
    python tools/gen_download_list.py --per-batch 500       # 每片 500 个
    python tools/gen_download_list.py --verify D:\\csl_pose  # 下完校验
"""

from __future__ import annotations

import argparse
import csv
import json
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
REPO = "pedroodb/glosl-csldaily"
MIRROR = "https://hf-mirror.com"          # huggingface.co 在国内常 502，镜像稳定
UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) signflow-dl/1.0"
RESOLVE = "{mirror}/datasets/{repo}/resolve/main/{path}"


def _get(url: str, timeout: int = 90, retries: int = 4) -> tuple[bytes, dict]:
    """带重试的 GET，返回 (body, headers)。"""
    last = None
    for i in range(retries):
        try:
            req = urllib.request.Request(url, headers={"User-Agent": UA})
            with urllib.request.urlopen(req, timeout=timeout) as r:
                return r.read(), dict(r.headers)
        except urllib.error.HTTPError as e:
            last = f"HTTP {e.code}"
            if e.code in (429, 500, 502, 503, 504):
                time.sleep(3 * (i + 1))
                continue
            raise
        except Exception as e:                       # noqa: BLE001
            last = f"{type(e).__name__}: {e}"
            time.sleep(3 * (i + 1))
    raise RuntimeError(f"请求失败（{last}）：{url}")


def list_files(mirror: str) -> list[dict]:
    """递归遍历 poses/ 目录，返回 [{path, size}]，走 Link 分页。"""
    url = f"{mirror}/api/datasets/{REPO}/tree/main/poses?recursive=true"
    out: list[dict] = []
    page = 0
    while url:
        page += 1
        body, hdr = _get(url)
        items = json.loads(body)
        for it in items:
            if it.get("type") == "file" and it["path"].endswith(".pose"):
                out.append({"path": it["path"], "size": int(it.get("size") or 0)})
        print(f"  第 {page} 页 {len(items)} 条，累计 .pose {len(out)}", flush=True)
        link = hdr.get("Link") or hdr.get("link") or ""
        m = re.search(r"<([^>]+)>\s*;\s*rel=\"next\"", link)
        url = m.group(1) if m else ""
    return out


def verify(src: Path, manifest: Path) -> int:
    """按 manifest 校验下载结果：缺失 / 大小不符 / 无法解析。"""
    want = {}
    with manifest.open(encoding="utf-8") as f:
        for row in csv.DictReader(f):
            want[Path(row["path"]).name] = int(row["size"])

    got = {p.name: p for p in src.rglob("*.pose")}
    miss = [k for k in want if k not in got]
    bad_size, ok_n, bad_n = [], 0, 0
    for name, path in got.items():
        if name not in want:
            continue
        real = path.stat().st_size
        if real != want[name]:
            bad_size.append((name, real, want[name]))
            bad_n += 1
        else:
            ok_n += 1

    unknown = [n for n in got if n not in want]
    print(f"\n[校验] {src}")
    print(f"  应有 {len(want)}  实有 {len(got)}  大小一致 {ok_n}  大小不符 {bad_n}  缺失 {len(miss)}")
    if miss[:5]:
        print(f"  缺失示例：{', '.join(miss[:5])}")
    if bad_size[:5]:
        for n, r, w in bad_size[:5]:
            print(f"  大小不符：{n} 实 {r} 应 {w}")
    if unknown:
        print(f"  多余 {len(unknown)} 个（文件名对不上清单，可能是迅雷加了 (1) 后缀）：{unknown[:3]}")
    if not miss and not bad_size and not unknown:
        print("  完全一致 ✅")
    else:
        out = manifest.parent / "missing.txt"
        out.write_text("\n".join(miss), encoding="utf-8")
        print(f"  缺失清单已写 {out}（补下：把 urls_all.txt 里对应行重下）")
    return 0 if (not miss and not bad_size and not unknown) else 1


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", default=str(ROOT / "hf_links"))
    ap.add_argument("--mirror", default=MIRROR)
    ap.add_argument("--per-batch", type=int, default=500,
                    help="每个分片文件放多少个链接（迅雷一次塞太多会卡）")
    ap.add_argument("--skip-have", action="store_true",
                    help="跳过 data/csl/pose 里已有 npz 的片段")
    ap.add_argument("--verify", default="", help="校验某个已下载目录，不看清单")
    args = ap.parse_args()

    out = Path(args.out)
    manifest = out / "manifest.csv"

    if args.verify:
        sys.exit(verify(Path(args.verify), manifest))

    out.mkdir(parents=True, exist_ok=True)
    print(f"[1/3] 拉文件树  {args.mirror}")
    files = list_files(args.mirror)

    have: set[str] = set()
    if args.skip_have:
        pose_dir = ROOT / "data" / "csl" / "pose"
        have = {p.stem for p in pose_dir.glob("*.npz")}
        before = len(files)
        files = [f for f in files if Path(f["path"]).stem not in have]
        print(f"  跳过本地已有 {before - len(files)} 个（剩 {len(files)}）")

    total = sum(f["size"] for f in files)
    print(f"[2/3] 待下载 {len(files)} 个文件，合计 {total / 1e9:.1f} GB "
          f"（平均 {total / max(len(files), 1) / 1e6:.2f} MB/个）")

    with manifest.open("w", encoding="utf-8", newline="") as f:
        w = csv.writer(f)
        w.writerow(["path", "size"])
        for it in files:
            w.writerow([it["path"], it["size"]])

    urls = [RESOLVE.format(mirror=args.mirror, repo=REPO, path=it["path"]) for it in files]
    (out / "urls_all.txt").write_text("\n".join(urls) + "\n", encoding="utf-8")

    for old in out.glob("batch_*.txt"):
        old.unlink()
    n_b = 0
    for i in range(0, len(urls), args.per_batch):
        part = urls[i:i + args.per_batch]
        n_b += 1
        (out / f"batch_{n_b:03d}.txt").write_text("\n".join(part) + "\n", encoding="utf-8")

    aria = []
    for it, u in zip(files, urls):
        rel = it["path"].replace("/", "\\") if sys.platform == "win32" else it["path"]
        aria.append(u)
        aria.append(f"  out={rel}")
    (out / "aria2_input.txt").write_text("\n".join(aria) + "\n", encoding="utf-8")

    print(f"[3/3] 已写入 {out}")
    print(f"  urls_all.txt      {len(urls)} 行")
    print(f"  batch_001..{n_b:03d}.txt  每片 {args.per_batch} 个（共 {n_b} 片）")
    print(f"  manifest.csv      用于 --verify")
    print(f"  aria2_input.txt   备份方案")


if __name__ == "__main__":
    main()
