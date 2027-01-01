# 从相机报警到单件追溯

一个离线工位练习。用 Python、SQLite 和浏览器回答三个问题。重复发来的消息会不会算成新产品？一件产品复检后如何保留原来的结果？两个报警率同时升高的班次，应该先调查哪里？

代码由编码助手协助实现。演示数据来自固定种子的模拟器，另附接入相邻视觉实验 C++ 推理结果的可选入口。没有连接工厂、客户数据或控制设备。

## 两步运行

需要 Python 3.11 以上和 SQLite 3.37 以上。默认演示只用标准库。在本目录执行以下命令。

    python -m unittest -v
    python demo.py

首次运行后双击 `local/quality.html`。已有数据库时，换用空目录，例如 `python demo.py local/new`。生成的 SQLite 文件、基准和看板可单独留在本机，不必上传。

1. 点“超限”对比两个班次。第一个班次有 42 次报警，40 次误报，另有 1 件漏检。第二个班次只有 35 次报警，复核确认缺陷达到 38 件，其中 5 件漏检。可据此分别提出检查光照与定位、核对原料和工艺的调查假设。模拟数字不能证明实际根因。
2. 点“复核未齐”观察最后两个班次。报警产品得到优先复核，此时已复核产品中的缺陷占比有选择偏差。
3. 切换“复检样本”和“改判样本”。前者产生新的检测次数，后者在同一次检测上追加复核版本。历史保留原判。

## 数据与检查

|检查|固定种子 717 的实测结果|
|---|---|
|乱序输入|7,449 条消息，7,295 个不同事件，154 次重复|
|再次输入全部消息|新增 0，识别重复 7,449 次|
|20 个班次的首检|3,636 件，已复核 3,344 件|
|最新工位状态|正常 3,222 件，缺陷 122 件，待复核 292 件|
|基准与监测|前十班 1,840 件，126 次报警。后十班 2 班越界|

`schema.sql` 让工位、批次和件号共同确定产品。事件时间带时区，入库统一为 UTC，按北京时间 08 时和 20 时划分班次。机器检测和人工复核分开写入，先到的复核会暂挂。每次扫描只用最高复核版本，跨次复检不会覆盖首检。缺号的检测标成 incomplete。扫描阈值采用大于或等于。

一批输入用单事务写入。同 ID 且规范化内容相同则跳过。ID 冲突、相同业务键换 ID、时间顺序矛盾、非有限分数和损坏 JSON 使整批回滚。单元测试含八次并发重放、午夜换班、乱序改判与前后批次隔离。触发器防止应用误改历史，不提供外部防篡改保证。

## 查询和接入

    python ledger.py local/demo.sqlite3 history AOI-01 L01 U0010
    python ledger.py local/demo.sqlite3 report --baseline local/reference.json

新记录每行一个 JSON 对象，例子见下。先将两行存为 `local/input.jsonl`。

    {"id":"S1","station":"AOI-01","lot":"A","unit":"01","attempt":1,"kind":"scan","at":"2026-05-05T08:10:00+08:00","score":1.1,"cutoff":1.0,"model":"v1"}
    {"id":"R1","station":"AOI-01","lot":"A","unit":"01","attempt":1,"kind":"review","at":"2026-05-05T08:12:00+08:00","revision":1,"defect":false}

    python ledger.py local/new.db ingest local/input.jsonl
    python ledger.py local/new.db freeze "2026-05-06 08:00" local/new-ref.json
    python ledger.py local/new.db report --baseline local/new-ref.json --html local/new.html

只冻结分界时刻前的班次，后续输入不会重写保存的基准文件。按工位、模型版本和阈值分别统计。控制图采用 [NIST 比例控制图](https://www.itl.nist.gov/div898/handbook/pmc/section3/pmc332.htm) 的二项近似，监测的事件为机器报警。基准比例为 p、当班样本量为 n，上下限为 p ± 3√(p(1−p)/n)。本例在任一类期望数小于 5 时不作超限判断。相关批次、相机更换、标签延迟和样本选择都会影响解释。一个样本无法建立有效基准。

## 用真实图像跑通 C++ 到 SQLite

完成 [表面质检实验](../line-inspection/README.md) 的 KSDD2、种子 17、局部对比网络导出并编译原生接口后，沿用该环境。以下参数为相邻实验的私有工作目录。

    python replay.py ../line-inspection/local/cache

脚本通过标准输入调用 C++，每张验证图产生一次检测和一次以原标注代替人工复核的事件，逆序入库后正序重放。所用工位、序列号和四个班次全部是模拟字段。图像来自 [KolektorSDD2](https://www.vicos.si/resources/kolektorsdd2/)，请遵循原始研究数据的 CC BY-NC-SA 4.0 许可。没有用这些班次拟合产线基准。

本机回放 460 张验证图，920 条事件。命中 57、漏检 4、误报 25、正常 374。再次写入新增 0 条，数据库计数与推理输出逐项一致。验证集参与选择检查点和阈值，泛化指标请看相邻实验的独立测试。
