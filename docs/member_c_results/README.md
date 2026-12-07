# 成员 C 真实实验数据

数据版本为 main 的 4f80c3f，固定 30/70 图像划分。模型推理参数、文件哈希和环境见 run_manifest.json、model_provenance.json、environment.json。
closed_experiments.json 是普通词表实验；open_experiments.json 的未知类固定为 bicycle / fire extinguisher，使用 generic 提示，未把类别名提示给检测器。

四个 *.json.gz 包含原始运行输出、完整 CLIP logits 和各源框。解压后可直接交给 tools/tune_naming_fusion.py 回放；原始副本及日志保留在 D:/Codex/ovd-detect/results/member_c。
校准文件绑定的是实际本地模型路径、模板和有序词表；在其他机器改用不同模型路径时需检查绑定并重新拟合/收集，不能静默套用。

指标是对模型预标数据的测试结果，不能视为独立人工 GT 下的泛化性能。主 mAP 使用全部测试 GT 类别；Precision/Recall/F1 是当前命名词表内 GT 的检测口径，接受词表外类别计误检。known_only_mAP 单列。
open_set 的 known_accepted 只表示拒识决定接受了已知物体，并不保证类别名正确。区域统计与 GT 级覆盖/端到端召回分开。

selected_cases.json 和 ../assets/member_c/open_cases.png 包含真实输出中核对的三个正确拒识案例及三个错误决定（一个未知漏拒、两个已知误拒），未把背景框当作未知物体。
