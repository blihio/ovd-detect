# C：命名校准、融合与拒识实验

对应 GitHub #6、#8；个人报告见 [MEMBER_C_REPORT.md](MEMBER_C_REPORT.md)。

## 当前状态

2026-12-08 按组长要求，从 `main@5e14b56` 新建 `feat/c-calibration`，
保留主分支批量 caption、18 场景先验、half、提议源与预处理接口。
整合后的真实实验摘要见 [closed_summary.md](member_c_results/closed_summary.md)，
实验预设见 [MEMBER_C_PROTOCOL.md](MEMBER_C_PROTOCOL.md)。

原始 logits、JSON/GZ 和逐图日志仅保存在本机 D 盘，未提交到 Git。
仓库 `docs/member_c_results/` 只包含摘要、运行清单和环境锁三份文件。
这些指标来自组长的模型预标数据，数据问题见 [核对记录](MEMBER_C_DATA_REVIEW.md)。

本机 RTX 3050 Laptop GPU（4096 MiB），CUDA 已可用。独立环境、三个模型、安装包、
下载临时文件与原始日志均在 `D:\Codex\ovd-detect`。PyTorch=2.6.0+cu124，
torchvision=0.21.0+cu124，transformers=4.57.1。测试数组仅用于回归，不混入实验结果。

本次完整运行命令（脚本包含原始清单、环境及源码哈希，支持完成项续跑）：

```powershell
$env:TEMP="D:\Codex\ovd-detect\tmp"
$env:TMP=$env:TEMP
$env:HF_HOME="D:\Codex\ovd-detect\hf-cache"
$env:TORCH_HOME="D:\Codex\ovd-detect\torch-cache"
$env:MPLCONFIGDIR="D:\Codex\ovd-detect\mpl-cache"
& "D:\Codex\ovd-detect\venv\Scripts\python.exe" tools/run_member_c.py --data data/testset/annotations.json --model-root D:/Codex/ovd-detect/models --out D:/Codex/ovd-detect/results/member_c_integrated_20261208
```

## 1. 检查环境

在仓库根目录运行，建议使用独立虚拟环境，按 #1 配好 CUDA 版 PyTorch，再安装：

```powershell
$env:PYTHONUTF8="1"
python -m pip install -r requirements-experiments.txt
python tools/check_environment.py --require-cuda --out results/member_c/environment.json
python tests/smoke.py
python tests/test_hierarchy_attr.py
python -m unittest discover -s tests -p test_calibration_fusion.py -v
```

权重优先使用 B 共享的 HuggingFace 缓存，不需要为了纯逻辑测试下载模型。
`check_environment.py` 只读取环境，缺少 CUDA 时返回非零，不会下载任何权重。
首次正式推理应先确认模型缓存齐全，并观察 4GB 显存是否足够。
CLIP 图像 batch 默认 16，BLIP batch 默认 4，检测和通用提议复用同一模型实例。

## 2. 固定词表与图像级划分

以下假设收到组长的 `data/testset/annotations.json` 和对应图片：

```powershell
python tools/export_lexicon.py --size 500 --out data/member_c/lexicon500.txt
python tools/export_lexicon.py --size 182 --out data/member_c/lexicon182.txt
python tools/split_dataset.py --data data/testset/annotations.json --out data/member_c --seed 42
```

默认 30% 图像用于验证，70% 用于独立测试；相同图片的全部候选框只能属于同一组。
划分清单和种子写入 `split.json`；两个标注清单引用原图片的绝对路径，不复制图像。
迁移到另一台机器后需重新生成清单。

500 类由原始 182 类与固定的跨领域干扰词组成。100、182、500 是嵌套前缀，
没有读取测试集标签来决定保留哪些词。覆盖率随规模变化，必须与 mAP 一起报告，
不能把覆盖更多类别与命名校准的收益混为一谈。
主表 mAP 始终使用同一测试子集的全部 GT 类别作分母；`known_only_mAP` 单独记录词表内口径。

## 3. 收集一次模型证据

```powershell
python run_eval.py --data data/member_c/validation.json --mode full --device cuda --half --detector-short-side 512 --no-prior --lexicon-file data/member_c/lexicon500.txt --save-evidence --out results/c_val
python run_eval.py --data data/member_c/test.json --mode full --device cuda --half --detector-short-side 512 --no-prior --lexicon-file data/member_c/lexicon500.txt --save-evidence --out results/c_test
```

两组必须使用相同检测器、提示词、CLIP 模型、模板和词表。缓存包含每个候选的**完整**
500 维 logits、框、检测器证据和 caption 证据，而非只有 top-5，避免截断 softmax 分母。
默认仍用原始 margin 分数，保存证据不会隐式更改工作点。

固定 `--no-prior` 是为了在词表实验中保持候选集合一致；上下文会随图改变词表，
不适合直接复用同一个温度文件。caption 默认开启。内存不够可两条命令都加
`--no-caption`，但此时实验只能声称比较已有的两个源，不能声称完成三源消融。
上下文先验通过缩小词表影响检索，并不是一个额外、独立的数值投票源。

## 4. CPU 校准、网格搜索与独立测试

```powershell
python tools/tune_naming_fusion.py --data data/testset/annotations.json --validation results/c_val/result.json --test results/c_test/result.json --out results/member_c_integrated_20261208
```

工具对每个词表规模独立进行以下操作：

1. 仅用验证图像中 IoU≥0.5 且标签在词表内的候选拟合温度，以多类 NLL 为目标。
2. 比较原 margin、未校准 softmax 和校准 softmax。温度缩放保持类别排序，
   检测 mAP 的变化只能来自置信度排序、拒识或融合的变化。
3. 在验证集搜索 max / weighted_mean / noisy_or、β=0.05…0.30（步长 0.05）、
   拒识阈值 0.60…0.95（步长 0.05），以已知类别检测 F1 选择工作点，接受未知类计入误检。
4. 冻结参数，在测试图像上输出校准对照、三种策略各自的最佳工作点和逐源移除结果。
   校准前后对照复用已选融合参数；逐源移除不重新调参，用于测量该固定系统的依赖性。
5. 输出命名可靠性图、验证集阈值—召回/误检曲线、词表规模曲线及错误样例记录。

有共同图像 ID、词表/模型/模板不一致、收集配置不一致时会拒绝运行。
缺少相应 logits 的词表规模会明确跳过；没有匹配的已知验证候选时会报错。
批处理标签规范名需要与组长标注保持一致。离线回放使用原始标签，
不能把 `--canon`、`--canon-gt` 或 `--attr-gate` 的缓存用于这套实验，工具会主动拒绝。

主要输出：

| 文件 | 用途 |
|---|---|
| `experiments.json` | 验证集网格、测试指标、ECE/Brier、词表覆盖率、unknown 统计与样例 |
| `summary.md` | 可粘贴进报告的独立测试集对比表 |
| `temperature_100/182/500.json` | 各词表拟合温度，绑定模型、模板和有序词表 |
| `reliability_*.png` | 测试候选置信度与实际正确率对比 |
| `thresholds_*.png` | 验证集阈值—召回率/误检数曲线 |
| `vocabulary.png` | 测试 mAP 与候选词表规模的关系 |

在单独的 182 类推理中复用温度文件示例：

```powershell
python run_eval.py --data data/member_c/test.json --mode full --device cuda --half --detector-short-side 512 --no-prior --lexicon-file data/member_c/lexicon182.txt --naming-confidence softmax --calibration results/member_c/temperature_182.json --out results/c_calibrated
```

该命令只演示加载温度，融合和拒识参数仍是默认值。实际部署应把 `experiments.json`
中该规模的 `selected` 映射到 `--fusion-strategy`、`--agreement-bonus`、`--reject-threshold`。

## 5. unknown 的评测口径

unknown 是**标注物体的类别不在当前命名词表中**；未匹配任何物体的候选是 background，
单独统计。拒识正确率是在已生成的融合区域上计算，无法反映根本没有提议的物体。
检测 Precision/Recall/F1 则采用按图片、按类别、一对一 IoU≥0.5 匹配。
分母为空的比例显示为空值，不能写成 100%。

若整个数据集的类别都在 500 类词表内，不能据此宣称测到了未知目标拒识。
应在实验前固定一组未知类，另做一轮词表排除实验，例如：

```powershell
python tools/export_lexicon.py --size 500 --exclude-label oscilloscope --exclude-label drone --out data/member_c/open_lexicon500.txt
```

以这个词表重新收集验证/测试证据，两条收集命令均改用 `--prompt-style generic`，
避免把排除类别名称通过检测器提示词传进去；保留这些类的 GT，再运行相同工具。
排除类仅为操作示例；必须先确认数据包含这些物体，并在看到测试结果前固定方案。
排除版的 182 前缀会变化，不能冒充原始 182 类词表的结果。
`cases` 每组最多存三例；不足三例就如实说明，必要时补充真实样本并重新固定划分。
图片按 `image_id` 回查，候选框、预测名、GT 名与分数均保留，人工检查后再截图入报告。

## 6. 指标修复与比较限制

原评测把同类框跨图拼接后匹配，会把 A 图预测误配到 B 图 GT；现已修正为全局排序、
图内匹配。`--limit` 也只评测实际处理图像的 GT。
所有基线必须使用修正后的评测重跑，旧数字与新数字不能直接比较。
本成员的独立测试子集指标不能直接与全组全量主表对比；组内统一主表仍遵守
[EVAL_PROTOCOL.md](EVAL_PROTOCOL.md)，其全部方法须采用同一评测子集。

max 使用 max(w·p)，weighted_mean 使用 Σ(w·p)/Σw，noisy_or 使用 1−Π(1−w·p)，
三者统一乘一致性增益并截断至 1；这些是融合分数，不保证已校准。
同源重复证据只计一次，只有获胜类别的支持框参与坐标融合；参数实验不会修改缓存对象。

所有统计以本次实测摘要为准；不能沿用旧分支的数字或案例判定。
后续人工修订统一 GT 后需另行重跑；封面姓名、学号和组号由本人补填。
