# Backflip 2000轮消融对照

三个新实验均已完成2000次PPO更新；所有组8192环境、seed 0、GP=0。以下来自同协议训练日志的末轮测试记录。

| 指标 | 完整A+B | 无A | 无B | 无A、B |
| --- | ---: | ---: | ---: | ---: |
| Root位置 | 0.05440 | 0.12256 | 0.06094 | 0.07763 |
| Root旋转 | 0.03033 | 0.12703 | 0.10307 | 0.11579 |
| Body位置 | 0.03734 | 0.06927 | 0.05959 | 0.06511 |
| Body旋转 | 0.17010 | 0.30609 | 0.24487 | 0.27675 |
| 关节速度 | 0.97935 | 1.78123 | 1.44644 | 1.43574 |
| Root速度 | 0.27595 | 0.37287 | 0.26501 | 0.28150 |
| Root角速度 | 0.23157 | 0.91608 | 0.78795 | 0.67503 |
| 训练片段长度 | 59.37464 | 58.61446 | 26.25380 | 34.13054 |
| 起始相位测试长度 | 60.00000 | 60.00000 | 26.00061 | 28.00000 |
| 随机相位测试长度 | 59.28622 | 58.40175 | 23.96342 | 31.77668 |

A为物理误差表示及非负单调权重约束；B为训练期对角归一化。B-off采用与对应B-on相同的初始有效权重。

完整版本总体领先。无A仍完成60步，但七项ERR全部较差；无B和无A、B约在26、28步提前结束，不能将其局部较低ERR当成全动作优势。末段五次记录的均值支持同一结论。

去掉B后，最后一次压力检查中，no_b和no_ab的实测归一化输入梯度最大L2范数约为10.214、9.174；抽样即时奖励精确为0的比例约39.72%、34.08%。这直接显示敏感度增大与奖励数值饱和；不能据此将全部控制退化归因于单一机制。

归因限制：单seed；A同时改变输入表示、归一化及权重符号约束；原Head正则保留但在无B时从近似常数变为有效约束；完整版本曾在断电后续训一次，累计预算一致。本报告没有运行新的独立评测。

## 来源

- [full日志](/home/y/my_project/MimicKit/output/paper_benchmark/dare_cmnn64_group_rms_backflip_2000_8192_seed0_20261113/train_metrics.jsonl:21)
- [no_a日志](/home/y/my_project/MimicKit/output/paper_benchmark/dare_ablation_backflip_matched_init_2000_8192_seed0_20261114/formal/no_a/train_metrics.jsonl:21)
- [no_b日志](/home/y/my_project/MimicKit/output/paper_benchmark/dare_ablation_backflip_matched_init_2000_8192_seed0_20261114/formal/no_b/train_metrics.jsonl:21)
- [no_ab日志](/home/y/my_project/MimicKit/output/paper_benchmark/dare_ablation_backflip_matched_init_2000_8192_seed0_20261114/formal/no_ab/train_metrics.jsonl:21)
