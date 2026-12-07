---
title: [P1][GPU] 属性约束验证器：CLIP 零样本属性判别
labels: ["P1", "module:A", "gpu"]
assignee: A
estimate: 4h
---

> **运行环境**：2GB 显存够用。CLIP ViT-B/32 fp16 约 350MB，
> batch 设 4~8、图像长边 640 即可。**不要**在本机跑 OWLv2/SAM。
>
> 这是 A 从「打杂」转向技术模块的关键任务。

## 问题
提示词「找出红色的杯子」被解析成 `{noun: cup, color: red}` 之后，
检测器只能保证框里是杯子，**不能保证是红的**。
不做属性验证的话，「红色的杯子」和「杯子」在系统里没有区别。

## 已给的骨架
`ovd/attributes.py` 已实现：
- `AttributeVerifier.probabilities()`：对每个候选框，构造互斥描述
  `"a red cup" / "a blue cup" / ...`，算图像—文本相似度并 softmax
- `decide()` / `apply_attribute_gate()`：纯逻辑的判别与过滤（已有单测）
- `tests/test_hierarchy_attr.py` 中 20 条断言已通过

## 你要做的
- [ ] 把 `AttributeVerifier` 接入 `pipeline.py`，加开关 `--attr-gate`
- [ ] 构造属性测试子集：10–20 张有明确颜色/状态的图（红杯子、蓝书、黑键盘…）
- [ ] 评测属性过滤的 Precision / Recall（人工核对被拒框对错）
- [ ] 调阈值（0.3 / 0.5 / 0.7），画「阈值—保留率—正确率」曲线
- [ ] 端到端消融：开/关属性门控的 mAP 变化
- [ ] 记录显存占用，确认 2GB 能稳定跑

## 验收标准
- [ ] `--attr-gate` 开关可用
- [ ] 属性过滤 P/R 有数字
- [ ] 阈值曲线一张
- [ ] 端到端消融一行数字
- [ ] 显存占用 < 1.8GB

## 个人创新点（写进你的报告）
用互斥候选集 + softmax 做零样本属性判别（而非粗糙的正负例二分类），
并给出阈值选择依据；把「任意提示」从「只认类别」推进到「认属性」。
