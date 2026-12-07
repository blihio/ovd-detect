# 评测协议（Evaluation Protocol）

> 这份文档的作用：让四个人跑出来的数字**可比**。
> 任何一条被破坏，报告里的对比表就不成立。

---

## 1. 固定不变的五个量

| 项 | 取值 | 为什么必须固定 |
|---|---|---|
| 测试集 | `data/testset/annotations.json` | 换集等于换题目，不可比 |
| 提示词 | 数据集的全部类别，顺序固定 | 提示词写法会显著影响开放词表模型 |
| 分数阈值 | `0.30` | 阈值一变，精度/召回全线漂移 |
| IoU 阈值 | `0.5` | 0.5 与 0.75 的 AP 能差一倍 |
| 评测脚本 | `run_eval.py` | 各人自写评测会引入实现差异 |

**单图耗时**另记一项，用于「精度—速度」权衡，不参与主排名。

---

## 2. 统一命令

```powershell
$env:HF_ENDPOINT="https://hf-mirror.com"

# 闭集反例
python run_eval.py --data data\testset\annotations.json --mode closed --detector yolo --out results\closed

# 基线
python run_eval.py --data data\testset\annotations.json --mode baseline --detector gdino  --out results\baseline_gdino
python run_eval.py --data data\testset\annotations.json --mode baseline --detector owlv2  --out results\baseline_owlv2

# 中间态
python run_eval.py --data data\testset\annotations.json --mode proposal --out results\proposal

# 本方案
python run_eval.py --data data\testset\annotations.json --mode full --out results\full
```

消融只改一个开关，**其余参数一律不动**：

```powershell
python run_eval.py ... --mode full --no-prior    --out results\ablate_noprior
python run_eval.py ... --mode full --no-caption  --out results\ablate_nocaption
python run_eval.py ... --mode full --canon       --out results\ablate_canon
```

---

## 3. 同义词归并的口径规则（重要）

`--canon` 会把 `mug` / `tumbler` 归并到 `cup`。这**改变标签空间**，因此必须遵守：

1. 只归并预测 → GT 仍是原始标签，此时部分预测会被判为错（因为 GT 里可能写的是 `mug`）
2. 预测和 GT 都归并（`--canon --canon-gt`）→ 口径自洽，但**改变了题目**

**正确做法是两套都报**，并在报告里写清楚：

| 口径 | 命令 | 用途 |
|---|---|---|
| A 原始标签 | 不加 `--canon` | 与其他组对比时用这套 |
| B 归并后 | `--canon --canon-gt` | 说明近义词抖动带来的损失 |

只报 B 不报 A，等于改了题目再报分数，不可取。

---

## 4. 分桶误差分析

光有总 mAP 说明不了问题。把预测按四个维度拆开，才能回答「哪里最弱」。

| 维度 | 分桶 | 数据来源 |
|---|---|---|
| 类别频率 | common / rare | 标注里的 `rare` 字段 |
| 目标尺度 | small(<32²) / medium / large | 由 GT 框面积算 |
| 场景 | 教室 / 实验室 / 宿舍 / 街道 / 食堂 | 文件名前缀或人工标注 |
| 退化程度 | 清晰 / 暗光 / 模糊 / 遮挡 | 人工标注子集 |

实现见 `tools/bucket_eval.py`，输出 `results/buckets.md`。

**要回答的问题**：哪个维度掉得最多？为什么？

---

## 5. 模块上限实验（归因）

```powershell
python tools\oracle_eval.py --data data\testset\annotations.json --out results\oracle
```

用 GT 框直接驱动命名模块，得到命名上限：

- 上限 ≥ 60% → 瓶颈在**定位**，投入应放提议召回
- 上限 < 40% → 瓶颈在**命名**，投入应放词表与校准

这一步把「端到端 mAP 低」拆解为可归因的两部分，是报告里最能体现方法论的一节。

---

## 6. 复现检查清单

每个结果目录下必须有：

- [ ] `result.json`（含 config、metrics、per_image 耗时）
- [ ] `summary.md`
- [ ] 与环境信息（GPU 型号、torch 版本、是否 fp16）

汇总：

```powershell
python tools\make_table.py results\*
```

---

## 7. 禁止事项

1. ❌ 换子集后与别人全量结果对比 —— 要么都用全量，要么都用同一子集
2. ❌ 调低基线阈值来衬托自己 —— 阈值必须一致
3. ❌ 只报最好的一组
4. ❌ 用模型自动标注的数据当 GT 却不在报告里说明
5. ❌ 修改 `metrics.py` 的打分逻辑而不通知全组

## 8. 命名校准实验与指标修复通知

成员 C 的提交修复两项评测错误：`evaluate()` 现在保留图片 ID，预测不能匹配另一张图的 GT；
`run_eval.py --limit` 仅使用实际处理子集的 GT。评测定义仍为 VOC 全点插值 AP、IoU=0.5。
合并后请全组重跑基线及本方案，旧版数字不能直接与新版比较；具体回归案例见
`tests/test_calibration_fusion.py`。PR 说明同步列出此项变动供组内审核。

校准和融合调参必须划分独立验证/测试图像，温度与工作点只在验证集选择。
成员 C 的子集消融与全组全量主表分开报告；任何横向比较仍要求全部方法使用相同图片。
操作命令与口径见 [MEMBER_C_EXPERIMENTS.md](MEMBER_C_EXPERIMENTS.md)。
