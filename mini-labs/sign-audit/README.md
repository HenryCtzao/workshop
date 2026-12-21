# 交通标志分类 · 同序列泄漏检查

本实验独立于原课程团队提交。用同一 HOG + 1-NN 基线检验随机分帧和按拍摄序列划分验证集的差别。脚本由编码助手协助实现。未复制团队 Notebook，也未重新训练课程 CNN。

## 输入与复现

数据来自 Stallkamp、Schlipsing、Salmen 和 Igel 的 [GTSRB 官方存档](https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/published-archive.html)。仅需原始训练集压缩包。下载在项目目录以外，脚本核对 SHA-256 并直接按需读取，无需解压。使用 Python 3.13 与相邻视觉实验的固定依赖，PowerShell 示例从本目录执行。

    python -m pip install -r ../surface-check/requirements.txt
    $zip = Join-Path $env:TEMP GTSRB_Final_Training_Images.zip
    curl.exe -fL https://sid.erda.dk/public/archives/daaeac0d7ce1152aea9b61d9f1e19370/GTSRB_Final_Training_Images.zip -o $zip
    $env:OPENBLAS_NUM_THREADS = '2'
    python audit.py $zip

## 观察

训练档案含 43 类、39,209 帧、1,307 条序列。序列键包含类别目录和文件名最后一个下划线前的部分，避免跨类别编号碰撞。每条按顺序等距抽五帧，共 6,535 帧。灰度缩放到 32×32，计算梯度方向直方图，再按欧氏距离取最近邻。两种划分在每类保留相同验证样本量。每次训练 5,230 帧，验证 1,305 帧，使用 42、43、44 三个种子。

|协议|训练与验证共同出现的序列数|平均准确率|平均宏 F1|
|---|---|---:|---:|
|类内随机拆帧|877、896、888|82.76%|0.8261|
|按完整序列分组|0、0、0|71.03%|0.6854|

同一基线在序列隔离后平均准确率下降 11.72 个百分点，见 results.json 的逐种子输出。差值从未先行取整的均值计算。两种协议的验证样本构成不同，不能将全部差距归因于单一因素。没有使用官方测试集，也不能据此推断原课程模型的精度。

若要进一步写成研究报告，应在相同分组上重训普通 CNN 和 SE-CNN，固定增强配置与训练预算，记录多种子结果，最后只用一次官方测试集。工厂质检可类比地按工件、批次或采集时段隔离。
