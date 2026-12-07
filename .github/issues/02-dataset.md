---
title: [P0][数据] 数据集构建：网络采集 + 批量整理 + 标注
labels: ["P0", "data"]
assignee: B
estimate: 1.5h
---

## 目标
凑齐 100–120 张「任意场景 + 含生僻类别」的测试图并完成标注。
**不必现拍**，从网上找图并按需裁剪即可，但必须遵守 `docs/DATA_GUIDE.md` 的采集原则。

## 任务清单
- [ ] 全员各找 30 张图，放到 `data/raw/downloads/`（不要提交到 git）
- [ ] 覆盖 10 个生僻类别：示波器 / 消防栓 / 快递柜 / 空调外机 / 无人机 / 投影仪 / 白板 / 三脚架 / 灭火器 / 电烙铁
- [ ] 各场景均衡：教室、实验室、宿舍、校园街道、食堂
- [ ] 每人另找 3 张退化图（暗光、逆光、模糊、雨雾）给 issue #09 用
- [ ] 跑 `tools/prepare_images.py` 统一尺寸、去重、重命名
- [ ] 用 makesense.ai 标注，标签**英文**且与 `ovd/lexicon.py` 对齐
- [ ] 导出 COCO JSON，用 `tools/convert_coco.py` 转成本项目格式，`--rare` 填生僻类
- [ ] 抽 5 张做可视化自检，确认框和标签对得上

## 验收标准
- [ ] `data/testset/annotations.json` 存在，类别数 ≥ 15，图片数 ≥ 100
- [ ] `mAP_rare` 覆盖的类别 ≥ 5 个，每类标注框 ≥ 5 个
- [ ] 没有白底商品图（若有，需在报告说明）
- [ ] 随机抽检 5 张可视化无误

## 参考命令
```powershell
python tools\prepare_images.py --src data\raw\downloads --dst data\raw\images --max-side 1280
python tools\convert_coco.py --coco data\raw\labels.json --images data\raw\images --out data\testset --copy --rare oscilloscope,"fire hydrant","parcel locker",drone,projector
python run_eval.py --data data\testset\annotations.json --mode full --limit 5 --out results\_check --save-vis
```

## 备注
素材仅用于课程作业，不公开再分发；报告里注明图片来源。
