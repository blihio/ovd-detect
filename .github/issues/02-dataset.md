---
title: [P0][数据] 测试集构建：网络采集 + 批量整理 + 标注
labels: ["P0", "data", "cpu"]
assignee: A
estimate: 1.5h
---

> **运行环境**：本任务**不需要 GPU**，普通笔记本即可完成。
> 不要在本机跑模型推理，交给 B/C/D。

## 目标
凑齐 100–120 张「任意场景 + 含生僻类别」的测试图并完成标注。
**不必现拍**，网上找图 + 按需裁剪即可，但必须遵守 `docs/DATA_GUIDE.md`。

## 任务清单
- [ ] 四人各找 30 张，放 `data/raw/downloads/`（不入 git）
- [ ] 覆盖 10 个生僻类：示波器 / 消防栓 / 快递柜 / 空调外机 / 无人机 / 投影仪 / 白板 / 三脚架 / 灭火器 / 电烙铁
- [ ] 场景均衡：教室、实验室、宿舍、校园街道、食堂
- [ ] 另找 12 张退化图（暗光/逆光/模糊/雨雾）给 issue #09
- [ ] `python tools\prepare_images.py --src data\raw\downloads --dst data\raw\images`
- [ ] makesense.ai 标注，标签英文且与 `ovd/lexicon.py` 对齐
- [ ] 导出 COCO JSON → `tools\convert_coco.py` 转换，`--rare` 填生僻类
- [ ] 抽 5 张跑可视化自检

## 验收标准
- [ ] `data/testset/annotations.json` 存在，图片 ≥ 100，类别 ≥ 15
- [ ] `mAP_rare` 覆盖类别 ≥ 5，每类标注框 ≥ 5
- [ ] 无白底商品图（有则报告注明）
- [ ] **打包发给 B/C/D**（他们不参与标注，但要用来跑实验）
