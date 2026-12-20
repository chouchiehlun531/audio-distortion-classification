# 音频失真类型识别 | Audio distortion classification

用 NumPy 实现频率轴一维卷积、反向传播与 Adam。任务是从短语音判断添加了哪一种处理，并研究时域特征对削波识别的作用。类别 0–4 依次是原始、硬削波、加性白噪声、50 Hz 工频干扰、低通衰减。原始仅表示未经额外处理。

## 复现实验

使用 Python 3.12 和 CPU。在项目根目录执行以下命令。首次运行需联网，或将指定版本的 GitHub 源码压缩包作为参数传入，例如 `python features.py ../fsdd.zip`。脚本直接读压缩包，不解压录音。

```sh
python3 -m venv .venv
source .venv/bin/activate
python -m pip install -r requirements.txt
python features.py
python train.py
python rotation.py
python verify.py
```

Windows 可用 .venv\Scripts\activate 激活环境。macOS 实验在训练前设置了 VECLIB_MAXIMUM_THREADS=1。浮点库差异可能影响最佳轮次。重新训练会覆盖 results 下的对应结果。只核对已保存的结果和梯度时，安装 NumPy 后直接运行 verify.py 即可。

## 数据与方法

使用 [Jakobovski 等人的 Free Spoken Digit Dataset](https://github.com/Jakobovski/free-spoken-digit-dataset/tree/26eb9aaf76e81b692f806f9140c2d2777410d7a1)，原数据及其音频改编适用 [CC BY-SA 4.0](https://creativecommons.org/licenses/by-sa/4.0/)。此处不分发录音。每条 8 kHz 语音按编号模 3 指定轻、中、重等级。白噪声与正弦干扰的信噪比为 25/15/5 dB，削波阈值为峰值的 0.65/0.45/0.25，低通截止频率为 2800/2000/1200 Hz。每条输出重新峰值归一化。固定随机种子 2026。

主实验使用 george、jackson、lucas 训练，nicolas 验证，theo、yweweler 测试。每次先按训练集统计量标准化，依据验证准确率保存最早达到最高值的轮次。三种子 7、17、27 的测试准确率均值依次为 Mel 线性分类 66.15%、Mel CNN 81.81%、线性频谱 CNN 81.70%、Mel 与时域融合 CNN 85.06%。额外六折按说话人字母顺序轮流测试，下一人验证，另外四人训练，种子 7。融合模型平均 80.75%，单折最低 48.92%。仅适用于该受控实验。

- results/metrics.json 保存各次最佳轮次、准确率、宏 F1、混淆矩阵及每轮训练损失和验证准确率。
- results/predictions.csv 保存每条测试预测，level 0/1/2 对应轻中重。原始样本没有实际失真等级。
- results/rotation.json 保存六折补充实验。矩阵按真实类别为行、预测类别为列。
- verify.py 对梯度作中心差分检查，从 60,000 条预测复算主要指标。合并种子统计时同一录音重复出现，不当作独立样本。

代码和实验整理使用 OpenAI Codex 协助完成。实现参考 [Adam](https://arxiv.org/abs/1412.6980) 和 [NumPy 文档](https://numpy.org/doc/stable/)，未使用预训练权重。
