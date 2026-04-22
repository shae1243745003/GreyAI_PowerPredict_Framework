# 智慧电网负荷预测实验框架 (Grey-AI Baseline)

## 项目简介
这是一个针对《统计预测与决策》课程设计的微型开源框架。
目标是让学生通过**代码注入**的方式，将传统的灰色预测模型（Grey Model）与现代深度学习（LSTM）结合。

## 目录结构
- `models/`: 存放神经网络基线模型。
- `data_provider/`: 数据加载与预处理逻辑（学生主要修改点）。
- `run_experiment.py`: 实验启动主脚本。

## 实验任务
1. 阅读 `data_provider/dataset.py`。
2. 实现一个 `GreyModel` 类，完成 GM(1,1) 的推导。
3. 在 `__getitem__` 中剥离趋势，使 LSTM 仅学习残差。
4. 运行 `run_experiment.py` 并可视化融合结果。

## 依赖环境
- Python 3.8+
- PyTorch
- NumPy, Pandas, Scikit-learn
