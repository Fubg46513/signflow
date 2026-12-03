# SignFlow-Suite 精简审查清单

判定标准：**是否参与 `demo/chain_showcase.mp4` 这条链路的生成**。
链路上真正的硬依赖只有 5 个文件路径：

| 用途 | 路径 | 体积 |
|---|---|---|
| 识别权重 | `slr/weights/csl_full.pt` | 14.2 MB |
| 标注/参考句 | `slr/data/csl/plan_full.json` + `annotations.csv` | 11.3 MB |
| 关键点 | `slr/data/csl/pose_full/*.npz` | 197 MB（用 5 段 ≈ 0.2 MB） |
| 原视频 | `slr/data/csl/videos/*.mp4` | 6.5 GB（用 5 段 ≈ 5.4 MB） |
| G2T 权重 | `g2t/model/best.pt` | 73 MB |
| TTS 权重 | `tts/models/zh_CN-huayan-medium.onnx` | 63 MB |

其余全部可以归入下面三类。**总计可移走 ≈ 7.0 GB（6.8G → 约 0.19G）**，
本文件只做清单，是否删除由你决定。

---

## A 类：纯调试残留，没有任何脚本引用（合计 ≈ 127 MB）

| ID | 内容 | 体积 | 为什么可以走 |
|---|---|---|---|
| A1 | `slr/bin/ffmpeg.exe` | 105.4 MB | 全仓库没有一处引用它，渲染走 `imageio_ffmpeg.get_ffmpeg_exe()` |
| A2 | `data/csl/` 下 `probe.pose` `probe_pose.jpg` `probe_ui*.jpg` `t.mp4` `pose_probe.npz` `montage.jpg` `hand_*.jpg` | 3.5 MB | 早期验证 pose 管线时手工导出的截图/样本 |
| A3 | `data/csl/_probe/`（3 个 npz） | 0.1 MB | 手工抽检用 |
| A4 | `slr/_f_*.jpg`、`scan_dev*.csv`、`scan_full.log` | 0.3 MB | 挑片段时的截图与扫描中间表（结论已写进 `demo/chain_showcase.json`） |
| A5 | `slr/tools/_ovf.py`、`_ovf2.py` | 0 KB | 一次性调参脚本，还写死引用 `plan_v40.json` |
| A6 | `csl_kw/rf29/sp80/v40/demo.pt` + 各自 history + 8 个 `*.log` | 17.3 MB | 24/80 词小词表与早期实验权重，全被 `csl_full.pt` 取代 |
| A7 | `tts/output/playback.wav` | 0.3 MB | Piper 试听产物，每次跑都会重新生成 |

> A6 附带好处：`csl_demo.py` 的候选顺序是 `csl_kw.pt → csl_full.pt`，删掉 24 词模型后
> 就不会再出现"误加载小词表、err 从 0/22 变 7/7"的老坑。

## B 类：被新版本取代的重复数据（合计 ≈ 134 MB）

| ID | 内容 | 体积 | 说明 |
|---|---|---|---|
| B1 | `data/csl/pose/`（6257 个 float16 npz） | 110.3 MB | `chain.py` 只用 `pose_full/`（float32 + 只含 kps）。注意它带 `fps` 键、是旧重采样公式算的，数值与新格式不一致，本来就不能混用 |
| B2 | `plan.json`(80词) `plan_kw.json`(24词) `plan_sp80.json`(80词) `plan_v40.json`(40词) | 7.8 MB | 小词表实验的切分，已被 `plan_full.json`（2000 词/20654 句）完全取代 |
| B3 | `_archive/` 里 `demo_old/`、`_ziptest/`、两个 autodl zip、`hf_links.zip`、`signflow_patch.tar.gz` | 16.2 MB | 历史交付快照与打废的包 |

> ⚠️ 删 B2 前需要改一行：`slr/tools/csl_train.py:72` 的 `--plan` 默认值还是 `plan.json`，
> 删了以后不带 `--plan` 训练会直接报错。改成 `plan_full.json` 即可（我可以顺手改）。
> `plan_demo.json`（60 段演示切分）建议保留，它是 `csl_demo.py` 的二级 fallback。

## C 类：体积大头，取决于你后面还要做什么

先纠正一个容易误判的事实：本机这 6260 段并不是全量 20654，而是 **train 6000 + dev 260**
（正好是早期 `plan_v40` 80 词实验用的那份子集），`pose_full/` 里也只有这 6260 段。

| ID | 内容 | 体积 | 保留 / 移走的取舍 |
|---|---|---|---|
| C1 | `videos/` 只留成片用到的 5 段 | 6496 MB | **移走后**：不能换片段重渲（`make_showcase.py --clips`）、不能重转 pose。视频在 CSL-Daily 原始包 + `gen_download_list.py` 还在，重下几分钟 |
| C2 | `pose_full/` 只留同样的 5 段 | 197 MB | **移走后**：`pipeline/scan_chain.py` 扫 dev 挑片段的功能失效 |
| C5 | `videos/` 保留 dev 260 段 + 成片 5 段（**与 C1 择一**） | 移走 6233 MB | 本机"挑片段→重渲"闭环完整保留 |
| C6 | `pose_full/` 保留 dev 260 段 + 成片 5 段（**与 C2 择一**） | 移走 189 MB | 同上，价格只有 9 MB |
| C3 | `data/real/`(CCTV 实拍 2 段) + `data/demo_raw/`(你好/再见/谢谢/_idle 自录) | 37.9 MB | ✅ **已移入 `_trash/20261202-224119/`**（演示效果差，定案删除） |
| C4 | `data/csl/_meta/*.pose`（3 个原始 .pose） | 4.2 MB | 已被对应 npz 取代；同目录的 `splits_glosl_v1.csv` **建议留**（重建 split 用） |

---

## 建议的组合

**已定案的口径：模型训练、数据处理、数据集三类内容全部保留，只清演示素材。**
因此 A、B、C1/C2/C5/C6、C4 全部保持原样，实际执行只有 C3。

| 状态 | 项 | 结果 |
|---|---|---|
| ✅ 已执行 | C3 | 37.9 MB 移入 `_trash/20261202-224119/`，`slr/data/` 下现在只剩 `csl/` |
| ✅ 已执行 | A1 `slr/bin/ffmpeg.exe` | 105.4 MB 移入 `_trash/20261202-224414/`（ffmpeg 实际来自 `site-packages/imageio_ffmpeg/binaries/`，已复核可用） |
| ✅ 已执行 | B3 `_archive` 旧交付包 | 16.2 MB 移入同目录，`_archive/` 只剩 `signflow_csl_demo_repro.zip` |
| ⏸ 保留 | A7 `tts/output/playback.wav` | 0.3 MB，`tts/play_tts.py` 独立试听脚本的落盘产物（5.94 s / 22050 Hz），链路不用，重跑脚本即重建 |

`_trash/` 当前共 153 MB，按"已清理"对待、暂不删；确认无误后整目录删除即永久生效。

> 删除 C3 的唯一副作用：`slr/tools/make_demo.py` 的 `--data` 默认值指向已移走的
> `data/demo_raw`，不传参数会报目录不存在（该脚本属于旧演示线，不影响 `pipeline/`）。
> `slr/tools/real_demo.py` 同理。两者随时可从 `_trash/` 搬回。

## 怎么执行

```bash
python cleanup.py                       # 预览，逐项列出文件数与体积
python cleanup.py --apply --only A1,B1  # 只处理勾选项：移动到 _trash/<时间戳>/，可整体回滚
```

脚本不调用 `rm`，只做 `shutil.move`，原相对路径完整保留在 `_trash/` 下。
确认无误后直接删掉 `_trash/` 即为永久清理。
