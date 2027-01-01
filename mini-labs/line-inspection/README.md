# 工业零件表面缺陷检测与 CPU 推理核验

本项目用两套公开工业图像做两项实验。第一项检验给灰度网络增加局部对比通道是否有助于识别缺陷。第二项检验切换运行时、压缩模型后，报警与推理时延会怎样变化。代码和复现实验由编程助手协助完成，仅用于非商业学习研究。

## 快速检查

在本目录执行 `python evidence.py`。此命令只需 Python 标准库，根据仓库中的汇总文件核对验证集总数、报警变动、代价和量化准入规则。重新推理需要下方列出的数据和模型。

| 验证集 | 样本 | PyTorch 与 ORT 报警分歧 | ORT 的 C++ 与 Python 报警分歧 | C++ P50 / P95 |
|---|---:|---:|---:|---:|
| KSDD 第 0 折 | 56 | 1 | 0 | 69.41 / 159.60 ms |
| KSDD2 | 460 | 0 | 0 | 55.32 / 96.81 ms |

两组均采用对比通道、种子 17。比较 ONNX Runtime 1.23.2 CPU 两个接口，核对报警、复核位、分数和阳性像素数。两个接口的像素**数量**相同，未逐坐标比较它们的掩膜。另用 PyTorch 对照 ORT，第二组有 2 个像素翻转，共 25,436,160 个像素。第一组有一张图的判别分数离阈值不足 0.000001，浮点差异改变了报警。部署接口对距阈值不超过 0.002 的样本另加复核标记，保留原始分类与阈值。详见 [deployment.json](deployment.json)。

C++17 程序动态载入所安装的 ORT C API，检查张量尺寸与类型。每个模型预热 15 次，单线程、批量 1。只计推理调用，不含图像解码、缩放、进程通信和判定。测试机有其他负载，分位数不能用于承诺生产节拍。

### 较小的量化文件能否加速？

固定 KSDD2 的 460 张验证图和原始阈值。按种子 27 从拟合集抽 128 张图估计量化尺度。两个试验分别交替运行浮点和量化模型，以同一行的 FP32 作为基线。

| 试验 | 模型字节 FP32 → INT8 | P95 变化 | 漏检 | 误报 | 代价 5 FN + FP |
|---|---:|---:|---:|---:|---:|
| [原始 QDQ](int8-results.json) | 396590 → 140869 | 99.33 → 151.72 ms | 4 → 4 | 25 → 27 | 45 → 47 |
| [显式 QLinearConv](rewrite-results.json) | 396590 → 130930 | 221.03 → 399.98 ms | 4 → 4 | 25 → 27 | 45 → 47 |

两个试验中均新增 3 次误报、消除 1 次。原始图虽然含有 15 组量化卷积权重，[算子记录](operator-results.json)平均每帧只有 1 次 QLinearConv 和 14 次普通 Conv。按 [图改写方案](graph-study.md) 显式构造全部 15 个量化卷积后，事件数达到预期，延迟和代价依然未通过[事先设定的检查](quant-protocol.md)。本实验保留 FP32。受并发负载影响，不跨两次试验直接比较速度，也未在其他 CPU 上确认。

## 数据与方法

详见[原始评估计划](protocol.md)。脚本校验三份压缩包的 SHA-256，不执行归档中的 Python 或 Pickle 对象。

* KSDD 的 399 张 JPEG 中有 16 对内容完全重复且跨折。按文件名保留每对的第一份，计 383 张、50 个阳性、48 组零件。保留的两个阳性样本有不同版本的掩膜，另做 Dice 敏感性分析。原始图像和备选掩膜均留在本地。此去重改变了官方任务口径。
* KSDD2 基于文件编号保留训练区内连续的 20 张作为一个块，每五块取一块验证。没有可核验的实物 ID，不能据此断言实物独立。官方测试区共 1,004 张。非标准命名的一对拷贝不纳入。
* 将原图缩至宽 144、高 384，保留覆盖率至少 5% 的掩膜格点。用 9×9 绝对局部残差作固定规则。两种 96,985 参数的编码器—解码器第二通道分别为零和有符号局部残差。取响应图最高 24 个值的平均数为图像分数。阈值只从验证集选定。
* 每种网络取三个种子。各折按验证 AP 选模型。KSDD 整组留出，KSDD2 固定划分，另测一个 KSDD 模型直接迁移到 KSDD2 的效果。分割指标为阳性图的平均 Dice，单独计算，不依赖分类是否触发。
* 组间差值按相同索引配对重采样。KSDD 按折内零件、KSDD2 按图抽样。跨种子共用抽样索引，区间未计入模型重新训练的不确定性。

| 数据分区 | 拟合总数 / 阳性 | 验证总数 / 阳性 | 留出总数 / 阳性 |
|---|---:|---:|---:|
| KSDD 折 0 | 192 / 25 | 56 / 7 | 135 / 18 |
| KSDD 折 1 | 191 / 25 | 56 / 7 | 136 / 18 |
| KSDD 折 2 | 215 / 28 | 56 / 8 | 112 / 14 |
| KSDD2 | 1871 / 185 | 460 / 61 | 1004 / 110 |

## 复现

在独立虚拟环境运行。已测 Python 3.13、PyTorch 2.9.1 + CUDA 12.6、Zig 0.13.0 和 Windows x64。按设备安装兼容的 PyTorch 构建。使用独立运行目录，避免混用旧数据。下例为 PowerShell，若使用 GCC 或 Clang，可替换编译器。

~~~powershell
python -m pip install -r requirements.txt
$work = "local/work"
python data.py $work --download
python native.py $work --compiler zig --download-headers
python -m pytest -q
~~~

只复现部署研究可按下列步骤运行。原始 ONNX 文件和 JSON 参数需放在同一目录。没有可用编译器时，可用 `deploy.py --python-only` 只核对 Python 部分，此时不生成完整的部署证据。

~~~powershell
python fit.py $work --seed 17 --fold 0 --method contrast
python deploy.py $work --dataset ksdd
python deploy.py $work --dataset ksdd2
python make_report.py $work --stage validation
python int8.py $work
python operator_audit.py $work
python rewrite.py $work
python evidence.py --from-cache $work
$env:INSPECTION_CACHE = (Resolve-Path $work).Path
python -m pytest -q
~~~

默认报告保留每一行的分数、冻结阈值、标注和预测像素数等数值。每个方法在命中、漏检、误报、正常四类中各选一张存在的样本，错误选择离阈值最远的，正确选择离阈值最近的。各方法取并集，便于在同一张图上对比。可取消“只列出附图样本”查看所有数值。命令增加 `--full` 会嵌入所有图片与掩膜，文件较大。

运行后双击 `local/validation.html`。它根据验证图重新调用 ORT 并打包掩膜。用自己的测试图可执行 `python infer.py local/work/deploy/ksdd2-0-contrast-17.onnx example.png --mask local/predicted.png`。量化、算子审计、图改写和证据核对的命令会更新当前工作副本的汇总文件，建议在独立副本运行。

完整学习实验用 24 次训练。重复执行 fit 时跳过配置一致的已完成实验。可用 `--rest-ms` 在每个更新后短暂让出资源。改变设备和依赖版本可能产生数值差异。

~~~powershell
python fit.py $work
python benchmark.py $work --threads 1
python summary.py $work
python make_report.py $work
~~~

得到 `results.json` 和离线留出集查看器 `local/inspection.html`。实验级别结果表包含三折、固定测试分区、固定规则与迁移对照。阈值在查看留出集表现前固定。

## 来源与保留范围

* [ViCoS · KolektorSDD](https://www.vicos.si/resources/kolektorsdd/)，Tabernik、Šela、Skvarč 和 Skočaj 的表面缺陷分割研究。
* [ViCoS · KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)，Božič、Tabernik 和 Skočaj 的混合监督研究。

两套数据适用 [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/)。请遵守原作者条款。离线报告含缩放图像、标签和预测叠加，仅留作本地非商业研究。公开仓库提供代码、界面模板、实验方案与数字汇总。压缩包、逐图预测、权重、可执行文件和运行环境均留在仓库外。
