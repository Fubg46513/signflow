"""训练脚本。

用法：
    python -m signflow train --data data/raw --epochs 60

设计上刻意保持简单：单卡/CPU 都能跑，类别不均衡自动加权，按验证准确率存最优。
"""

from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np

from .dataset import ClipDataset, class_distribution, scan_dataset, split_items
from .model import build_model, count_params, save_checkpoint
from .normalize import CONF_TH


def _class_weights(items, num_classes: int):
    import torch

    counts = np.zeros(num_classes, dtype=np.float64)
    for _, label in items:
        counts[label] += 1
    counts[counts == 0] = 1.0
    w = 1.0 / counts
    w = w / w.sum() * num_classes
    return torch.tensor(w, dtype=torch.float32)


def evaluate(model, loader, device) -> tuple[float, float]:
    import torch

    model.eval()
    correct = total = 0
    loss_sum = 0.0
    crit = torch.nn.CrossEntropyLoss(reduction="sum")
    with torch.no_grad():
        for x, y in loader:
            x, y = x.to(device), y.to(device)
            logits = model(x)
            loss_sum += crit(logits, y).item()
            correct += (logits.argmax(1) == y).sum().item()
            total += y.numel()
    model.train()
    if total == 0:
        return 0.0, 0.0
    return correct / total, loss_sum / total


def train(
    data_dir: str,
    out: str = "weights/model.pt",
    seq_len: int = 40,
    epochs: int = 60,
    batch_size: int = 16,
    lr: float = 1e-3,
    weight_decay: float = 1e-4,
    val_ratio: float = 0.2,
    device: str = "cpu",
    mirror_p: float = 0.5,
    patience: int = 15,
    num_workers: int = 0,
    seed: int = 0,
) -> dict:
    import torch
    from torch.utils.data import DataLoader

    torch.manual_seed(seed)
    np.random.seed(seed)

    vocab, items = scan_dataset(data_dir)
    if len(items) < len(vocab):
        raise RuntimeError(f"样本太少（{len(items)} 条，{len(vocab)} 类），请先采集数据")

    dist = class_distribution(items, vocab)
    print(f"[数据] {len(items)} 条样本，{len(vocab)} 类：{dist}")

    train_items, val_items = split_items(items, val_ratio, seed=seed)
    print(f"[切分] train={len(train_items)}  val={len(val_items)}")

    ds_tr = ClipDataset(train_items, seq_len=seq_len, training=True, augment_cfg={"mirror_p": mirror_p})
    ds_va = ClipDataset(val_items or train_items, seq_len=seq_len, training=False)
    dl_tr = DataLoader(ds_tr, batch_size=batch_size, shuffle=True, num_workers=num_workers, drop_last=len(ds_tr) > batch_size)
    dl_va = DataLoader(ds_va, batch_size=batch_size, shuffle=False, num_workers=num_workers)

    model = build_model(len(vocab)).to(device)
    print(f"[模型] PoseTCN 参数量 {count_params(model)/1e6:.2f}M")

    crit = torch.nn.CrossEntropyLoss(weight=_class_weights(train_items, len(vocab)).to(device), label_smoothing=0.1)
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=weight_decay)
    sched = torch.optim.lr_scheduler.CosineAnnealingLR(opt, T_max=max(1, epochs))

    best_acc, best_epoch, bad = -1.0, -1, 0
    history = []
    for ep in range(1, epochs + 1):
        model.train()
        t0 = time.time()
        run_loss, seen = 0.0, 0
        for x, y in dl_tr:
            x, y = x.to(device), y.to(device)
            opt.zero_grad(set_to_none=True)
            logits = model(x)
            loss = crit(logits, y)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            run_loss += loss.item() * y.numel()
            seen += y.numel()
        sched.step()

        va_acc, va_loss = evaluate(model, dl_va, device)
        history.append({"epoch": ep, "train_loss": run_loss / max(seen, 1), "val_acc": va_acc, "val_loss": va_loss})
        print(f"epoch {ep:3d} | loss {run_loss/max(seen,1):.4f} | val_acc {va_acc*100:5.2f}% | {time.time()-t0:.1f}s")

        if va_acc > best_acc:
            best_acc, best_epoch, bad = va_acc, ep, 0
            save_checkpoint(
                out,
                model,
                vocab,
                meta={
                    "seq_len": seq_len,
                    "threshold": 0.55,
                    "ema": 0.6,
                    "min_steps": 4,
                    "val_acc": round(va_acc, 4),
                    "epoch": ep,
                    "num_points": model.num_points,
                    "channels": model.in_channels,
                    "conf_th": CONF_TH,
                },
            )
        else:
            bad += 1
            if bad >= patience:
                print(f"[早停] 连续 {patience} 轮无提升，停在第 {ep} 轮")
                break

    summary = {"best_acc": best_acc, "best_epoch": best_epoch, "vocab": vocab, "weights": str(out), "history": history}
    Path(out).with_suffix(".json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"[完成] 最佳验证准确率 {best_acc*100:.2f}% (epoch {best_epoch})，已保存 {out}")
    return summary
