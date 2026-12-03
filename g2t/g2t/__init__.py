"""SignFlow 的 seq2seq 子模块：gloss token 序列 → 自然语言句子。

模块划分（一层一个文件，方便写论文时逐节对应）：
    data.py        语料契约、词表、数据集、batch 采样、数据体检
    noise.py       §6.4 的四种 token 噪声 + 置信度/时长扰动
    model.py       §6.2 的 Transformer（置信度嵌入、权重共享）
    decode.py      greedy / beam search（长度惩罚、n-gram 抑制）
    train.py       §6.3 训练循环与实验开关
    evaluate.py    §8.3 指标与错误分析
    stream.py      §6.5 草稿/定稿双通道
    serve.py       给前端/TTS 的 HTTP 接口
    bench.py       §7.1 延迟基准
"""

__version__ = "0.1.0"
