# 成员 C 对测试集 v1 的视觉核对

2026-12-08 使用原标注生成 7 张拼版，逐页查看全部 100 张图片。
没有修改共享 GT，也没有将此检查称为完整人工重标。

下面是可以回查的具体问题，不能只用“GT 当预测时 AP=1”证明标注正确：

| 图片 | 原类别 | 视觉发现 |
|---|---|---|
| `0001_oscilloscope.jpg` | oscilloscope | 主要内容是波形截图，不是示波器设备外观 |
| `0002_oscilloscope.jpg` | oscilloscope | 波形截图，目标定义与设备检测不同 |
| `0003_oscilloscope.jpg` | oscilloscope | 波形截图，标注区域接近图像主体 |
| `0003_parcel_locker.jpg` | parcel locker | 铁路场景中的设施，框内没有可确认的快递柜 |
| `0004_parcel_locker.jpg` | parcel locker | 黑白人物漫画，框并非快递柜 |
| `0005_parcel_locker.jpg` | parcel locker | 木棚/储物小屋，非通常定义的快递柜 |
| `0006_parcel_locker.jpg` | parcel locker | 锁具局部特写，非完整快递柜 |
| `0064_parcel_locker.jpg` | parcel locker | 人物及历史场景，框内没有可确认的快递柜 |
| `0007_drone.jpg` | drone | 无人机遥控装置，类别更接近 controller |
| `0052_headphone.jpg` | headphone | 音频插头及线材，非完整耳机 |
| `0074_projector.jpg` | projector | 合盖的笔记本电脑，非投影仪 |
| `0083_tripod.png` | tripod | 抽象三脚结构示意图，需与真实设备场景分开理解 |

还有多目标只标部分、近重复图片、白底产品图、书封/图表等情况。
例如 `0001_cup.jpg` 有多个杯子但最多保留两框，额外正确预测可能被算作误检。
`0071_projector.png` 为带透明度的图像；原代码直接 `convert('RGB')` 后整图变黑，
不能仅根据黑色预览断言原文件没有图形。本次在推理前统一合成到白底，保持原尺寸与框。

自动检查还发现 5 个框有 −0.1 到 −0.6 像素的边界值；这属于小幅越界，
与上述语义错类分开处理。当前实验为保持全组相同口径保留原数值。

因此应把结果明确写为“对组长发布的预标测试集 v1 的评测”，
披露标注器与主检测器同源的偏差；人工修订版需要全组统一后另行重跑。
本次协议已将未知类固定为 bicycle 与 fire extinguisher，避免拿有明显错类的
parcel locker / 波形截图作为未知物体案例。
