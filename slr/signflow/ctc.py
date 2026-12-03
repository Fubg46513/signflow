"""CSL-Daily 连续手语识别：CTC 基线。

为什么用 CTC 而不是分类头：
    CSL-Daily 只给了整句的 gloss 序列（`今天 我 想 面`），**没有给每个词的起止时间**。
    分类头需要"一段视频 -> 一个词"的切分，这里拿不到。
    CTC 只需要"整段视频 -> 整串词"，靠单调对齐自己学出边界；
    副产品正好是我们要的：逐帧的 82 类概率分布 -> 每个词的置信度 + 起止时间。

标签空间：
    0 = <blank>（CTC 的空白符）
    1..V = 目标词表（CSL-Daily 最高频的 V 个 gloss）
    V+1 = <other>（词表外的所有词，把它们合并成一类，这样全部语料都能拿来训练）
"""

from __future__ import annotations

import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

from .keypoints import CHANNELS, NUM_POINTS
from .normalize import augment, normalize_sequence, to_model_input

BLANK = 0


# ----------------------------------------------------------------------------
# 模型
# ----------------------------------------------------------------------------
class TCNBlock(nn.Module):
    def __init__(self, ch: int, dilation: int, dropout: float) -> None:
        super().__init__()
        self.c1 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.b1 = nn.BatchNorm1d(ch)
        self.c2 = nn.Conv1d(ch, ch, 3, padding=dilation, dilation=dilation, bias=False)
        self.b2 = nn.BatchNorm1d(ch)
        self.drop = nn.Dropout(dropout)
        self.act = nn.ReLU(inplace=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        y = self.act(self.b1(self.c1(x)))
        y = self.drop(y)
        y = self.b2(self.c2(y))
        return self.act(x + y)


class PoseCTC(nn.Module):
    """[B, T, C, V] -> [B, T, num_classes] 逐帧 logits。

    感受野必须小于片段长度，否则每一帧都"看到整句"，
    模型没法在时间上定位，CTC 会塌缩成"只吐第一个词 + 一路空白"。
    默认 dilations=(1,2,4) → 感受野 1+4+8+16 = 29 帧，
    对 15fps、每词约 15 帧的 CSL-Daily 刚好是"一到两个词"的上下文。
    """

    def __init__(
        self,
        num_classes: int,
        num_points: int = NUM_POINTS,
        in_channels: int = CHANNELS,
        hidden: int = 192,
        layers: int = 3,
        dropout: float = 0.25,
        dilations: tuple[int, ...] | None = None,
        stride: int = 1,
        rnn_layers: int = 0,
    ) -> None:
        super().__init__()
        self.num_classes = num_classes
        self.num_points = num_points
        self.in_channels = in_channels
        self.stride = stride
        self.rnn_layers = rnn_layers
        ds = tuple(dilations) if dilations else tuple(2 ** i for i in range(layers))
        self.dilations = ds
        # stride>1 时用 3x1 卷积做时间降采样：词的时间跨度从 15 帧压到 7~8 个输出步，
        # CTC 只需要在这个更短的序列上找对齐，塌缩到"只吐一个词"的捷径变窄。
        self.stem = nn.Sequential(
            nn.Conv1d(in_channels * num_points, hidden, 3 if stride > 1 else 1,
                      stride=stride, padding=1 if stride > 1 else 0, bias=False),
            nn.BatchNorm1d(hidden),
            nn.ReLU(inplace=True),
        )
        self.tcn = nn.Sequential(*[TCNBlock(hidden, d, dropout) for d in ds])
        # 双向 LSTM：TCN 只看局部窗口（感受野 29 帧），而"这句话该吐几个词"
        # 需要看完整句的节奏。BiLSTM 补上这个全局视角，是抑制 CTC 塌缩最直接的一招。
        self.rnn = (
            nn.LSTM(hidden, hidden // 2, num_layers=rnn_layers, batch_first=True,
                    bidirectional=True, dropout=dropout if rnn_layers > 1 else 0.0)
            if rnn_layers > 0 else None
        )
        self.head = nn.Conv1d(hidden, num_classes, 1)

    def out_len(self, n: int) -> int:
        """输入 n 帧 -> 输出多少步（CTC 的 input_lengths 要用这个）。"""
        if self.stride == 1:
            return n
        return (n + 2 - 3) // self.stride + 1

    def receptive_field(self) -> int:
        return 1 + sum(4 * d for d in self.dilations)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        b, t, c, v = x.shape
        x = x.permute(0, 2, 3, 1).reshape(b, c * v, t)
        x = self.tcn(self.stem(x))
        if self.rnn is not None:
            y, _ = self.rnn(x.transpose(1, 2))
            x = y.transpose(1, 2)
        return self.head(x).transpose(1, 2)  # [B, T, K]


# ----------------------------------------------------------------------------
# 数据集
# ----------------------------------------------------------------------------
class GlossBank:
    """词表 <-> 类别下标的映射。"""

    def __init__(self, vocab: list[str], other: str | None = "<other>") -> None:
        """other=None 表示不给词表外的词留出口：它们直接从标签里消失，
        由 CTC 的 blank 覆盖那段没被标注的时间。这样模型没有
        "把一切都预测成 <other>" 的作弊选项。"""
        self.vocab = list(vocab)
        self.other = other
        self.labels = self.vocab + ([other] if other else [])
        self.index = {w: i + 1 for i, w in enumerate(self.vocab)}
        self.other_id = len(self.labels) if other else -1

    @property
    def num_classes(self) -> int:
        return len(self.labels) + 1  # + blank

    def encode(self, glosses: list[str]) -> list[int]:
        """gloss -> 类别 id，并合并相邻重复。

        合并的理由：词表外的词全部落到 <other>，一句里连着三四个 <other>
        在 CTC 里会被当成"重复标签"，要求模型在中间插 blank，
        白白吃掉对齐预算，而且这个区分本身没有意义。
        真正的重复（连续说同一个词）极少见，牺牲它换对齐质量是划算的。
        """
        ids: list[int] = []
        for g in glosses:
            i = self.index.get(g)
            if i is None:
                if self.other_id > 0:
                    ids.append(self.other_id)
                continue
            ids.append(i)
        return [c for i, c in enumerate(ids) if i == 0 or c != ids[i - 1]]

    def word_of(self, cls: int) -> str:
        return self.labels[cls - 1] if 1 <= cls <= len(self.labels) else ""

    def word_mask(self) -> np.ndarray:
        """[K] bool：哪些类别是要展示的"真词"（排除 blank 与 <other>）。"""
        m = np.zeros(self.num_classes, dtype=bool)
        m[1:1 + len(self.vocab)] = True
        return m


def load_pose(path: Path) -> np.ndarray:
    d = np.load(path)
    return np.asarray(d["kps"], dtype=np.float32)


class CslDataset(torch.utils.data.Dataset):
    def __init__(self, items: list[dict], pose_dir: Path, bank: GlossBank,
                 training: bool = True, max_frames: int = 400) -> None:
        self.items = items
        self.pose_dir = pose_dir
        self.bank = bank
        self.training = training
        self.max_frames = max_frames

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, i: int):
        rec = self.items[i]
        seq = load_pose(self.pose_dir / f"{rec['id']}.npz")
        if len(seq) > self.max_frames:
            seq = seq[: self.max_frames]
        if self.training:
            seq = augment(seq, np.random.default_rng())
        seq = normalize_sequence(seq)
        x = to_model_input(seq)                       # [T, C, P]
        y = self.bank.encode(rec["gloss"])
        if not y:
            y = [self.bank.other_id]
        return torch.from_numpy(x), torch.tensor(y, dtype=torch.long)


def collate(batch):
    xs, ys, xlen = [], [], []
    for x, y in batch:
        xs.append(x)
        ys.append(y)
        xlen.append(x.shape[0])
    tmax = max(xlen)
    padded = torch.zeros(len(xs), tmax, *xs[0].shape[1:])
    for i, x in enumerate(xs):
        padded[i, : x.shape[0]] = x
    return padded, torch.cat(ys), torch.tensor(xlen), torch.tensor([len(y) for y in ys])


# ----------------------------------------------------------------------------
# 解码
# ----------------------------------------------------------------------------
def frame_probs(logits: torch.Tensor) -> np.ndarray:
    """[T, K] logits -> [T, K] 概率。"""
    return torch.softmax(logits, dim=-1).numpy()


def ctc_greedy_decode(probs: np.ndarray, bank: GlossBank, fps: float,
                      blank: int = BLANK) -> list[dict]:
    """逐帧 argmax + 合并重复 + 去 blank，得到带时间与置信度的词序列。

    conf 用该词所有出现帧上的**几何平均**概率（对低概率帧更敏感，
    比算术平均更接近"整段都认得准"的直觉）。
    """
    frames = probs.argmax(axis=1)
    seq: list[dict] = []
    cur, start = None, 0
    for t, c in enumerate(frames):
        if c != cur:
            if cur is not None and cur != blank:
                seq.append({"cls": cur, "t0": start, "t1": t})
            cur, start = c, t
    if cur is not None and cur != blank:
        seq.append({"cls": cur, "t0": start, "t1": len(frames)})

    out = []
    for seg in seq:
        cls = seg["cls"]
        seg_p = probs[seg["t0"]:max(seg["t1"], seg["t0"] + 1), cls]
        conf = float(np.exp(np.mean(np.log(np.clip(seg_p, 1e-6, 1.0)))))
        out.append({
            "gloss": bank.word_of(cls),
            "cls": int(cls),
            "is_other": int(cls) == bank.other_id,
            "start": round(seg["t0"] / fps, 3),
            "end": round(max(seg["t1"], seg["t0"] + 1) / fps, 3),
            "conf": round(conf, 3),
        })
    return out


def topk_words(prob_frame: np.ndarray, bank: GlossBank, k: int = 3) -> list[tuple[str, float]]:
    """单帧上"真词"的前 k 个概率（demo 的实时概率条用）。"""
    mask = bank.word_mask()
    p = np.where(mask, prob_frame, -1.0)
    idx = np.argsort(-p)[:k]
    return [(bank.word_of(int(i)), float(prob_frame[i])) for i in idx]


def edit_distance(a: list[str], b: list[str]) -> int:
    prev = list(range(len(b) + 1))
    for i, x in enumerate(a, 1):
        cur = [i]
        for j, y in enumerate(b, 1):
            cur.append(min(prev[j] + 1, cur[j - 1] + 1, prev[j - 1] + (x != y)))
        prev = cur
    return prev[-1]


def wer(ref: list[str], hyp: list[str]) -> float:
    return edit_distance(ref, hyp) / max(len(ref), 1)


# ----------------------------------------------------------------------------
# 训练
# ----------------------------------------------------------------------------
def train(data_dir: str | Path, out: str | Path, epochs: int = 40, batch_size: int = 8,
          lr: float = 2e-3, hidden: int = 192, layers: int = 4, max_frames: int = 400,
          workers: int = 0, seed: int = 0, log_every: int = 5,
          device: str = "auto") -> dict:
    root = Path(data_dir)
    plan = json.loads((root / "plan.json").read_text(encoding="utf-8"))
    bank = GlossBank(plan["vocab"], plan["other"])
    pose_dir = root / "pose"

    tr_items = [r for r in plan["train"] if (pose_dir / f"{r['id']}.npz").exists()]
    dv_items = [r for r in plan["dev"] if (pose_dir / f"{r['id']}.npz").exists()]
    if not dv_items:  # 提取还没覆盖到 dev 时，先从 train 里切一小块当验证集
        dv_items = tr_items[-40:]
        tr_items = tr_items[:-40]
    print(f"[数据] train {len(tr_items)} / dev {len(dv_items)}  词表 {len(bank.vocab)} + other + blank = {bank.num_classes} 类")

    torch.manual_seed(seed)
    np.random.seed(seed)
    ds_tr = CslDataset(tr_items, pose_dir, bank, training=True, max_frames=max_frames)
    ds_dv = CslDataset(dv_items, pose_dir, bank, training=False, max_frames=max_frames)
    dl_tr = torch.utils.data.DataLoader(ds_tr, batch_size=batch_size, shuffle=True,
                                        collate_fn=collate, num_workers=workers, drop_last=False)
    dl_dv = torch.utils.data.DataLoader(ds_dv, batch_size=batch_size, shuffle=False,
                                        collate_fn=collate, num_workers=workers)

    dev = torch.device("cuda" if (device == "auto" and torch.cuda.is_available())
                       else ("cpu" if device == "auto" else device))
    model = PoseCTC(bank.num_classes, hidden=hidden, layers=layers).to(dev)
    print(f"[设备] {dev}")
    n_par = sum(p.numel() for p in model.parameters())
    print(f"[模型] PoseCTC {n_par/1e6:.2f}M 参数   hidden={hidden} layers={layers}")
    opt = torch.optim.AdamW(model.parameters(), lr=lr, weight_decay=1e-4)
    sched = torch.optim.lr_scheduler.OneCycleLR(
        opt, max_lr=lr, total_steps=max(epochs * len(dl_tr), 1), pct_start=0.3)
    ctc = nn.CTCLoss(blank=BLANK, zero_infinity=True)

    best = {"wer": 9.9, "epoch": -1}
    t0 = time.time()
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    for ep in range(1, epochs + 1):
        model.train()
        tot, n = 0.0, 0
        for x, y, xlen, ylen in dl_tr:
            x, y, xlen, ylen = x.to(dev), y.to(dev), xlen.to(dev), ylen.to(dev)
            logits = model(x)
            logp = logits.log_softmax(-1).transpose(0, 1)  # [T, B, K]
            loss = ctc(logp, y, xlen, ylen)
            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            opt.step()
            sched.step()
            tot += float(loss)
            n += 1
        if ep % log_every == 0 or ep == epochs or ep == 1:
            m = evaluate(model, dl_dv, bank, ds_dv.items)
            flag = ""
            if m["wer"] < best["wer"]:
                best = {"wer": m["wer"], "epoch": ep}
                torch.save({
                    "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    "vocab": bank.vocab,
                    "other": bank.other,
                    "arch": {"num_classes": bank.num_classes, "num_points": NUM_POINTS,
                             "in_channels": CHANNELS, "hidden": hidden, "layers": layers},
                    "meta": {"wer": m["wer"], "epoch": ep},
                }, out)
                flag = " *"
            print(f"epoch {ep:3d}  loss {tot/max(n,1):.3f}  dev WER {m['wer']*100:5.1f}%  "
                  f"({time.time()-t0:.0f}s){flag}", flush=True)
        else:
            print(f"epoch {ep:3d}  loss {tot/max(n,1):.3f}", flush=True)

    print(f"[完成] 最优 dev WER {best['wer']*100:.1f}% @ epoch {best['epoch']}  权重 {out}")
    return {"best_wer": best["wer"], "best_epoch": best["epoch"], "params": n_par}


@torch.no_grad()
def evaluate(model: nn.Module, dl, bank: GlossBank, items: list[dict], fps: float = 15.0) -> dict:
    model.eval()
    errs, total, exact = [], 0, 0
    for x, y, xlen, ylen in dl:
        logits = model(x)
        k = 0  # y 是本批次拼接后的目标，游标必须每批重置
        for b in range(x.shape[0]):
            n = int(ylen[b])
            ref = [bank.word_of(int(c)) for c in y[k:k + n]]
            k += n
            probs = frame_probs(logits[b, : int(xlen[b])])
            hyp = [w["gloss"] for w in ctc_greedy_decode(probs, bank, fps)]
            errs.append(edit_distance(ref, hyp))
            total += len(ref)
            exact += int(ref == hyp)
    return {
        "wer": sum(errs) / max(total, 1),
        "exact": exact / max(len(errs), 1),
        "n": len(errs),
    }


def load_ctc(path: str | Path):
    ckpt = torch.load(str(path), map_location="cpu", weights_only=False)
    a = ckpt["arch"]
    bank = GlossBank(ckpt["vocab"], ckpt.get("other", "<other>"))
    model = PoseCTC(
        a["num_classes"],
        hidden=a.get("hidden", 192),
        layers=a.get("layers", 4),
        dilations=(tuple(a["dilations"]) if a.get("dilations") else None),
        stride=a.get("stride", 1),
        rnn_layers=a.get("rnn_layers", 0),
    )
    model.load_state_dict(ckpt["state_dict"])
    model.eval()
    return model, bank, ckpt.get("meta", {})
