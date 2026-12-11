# SASRL-AIC 核心算法源码

阶段感知安全强化学习与在线阻抗调节的核心算法源码。

| 文件 | 内容 |
| --- | --- |
| `main.py` | 控制器运行入口，可使用已有 SAC 模型；未指定模型时使用标称增益 |
| `train.py` | SAC 策略训练入口 |
| `rl_gain_tuning.py` | SAC 策略、观测、阶段安全滤波和在线调参环境 |
| `RL_line_reward_and_pinv.py` | 默认机器人环境、力–阻抗控制、能量更新与主动通道缩放 |
| `RL_line_reward.py` | 原环境选择接口保留的另一种控制实现 |
| `gain_mapping.py` | 动作到物理增益的有界映射 |
| `energy_parameters.py` | 共享能量参数 |
| `experiment_protocol.py` | 训练和控制器依赖的共享配置 |
| `requirements.txt` | Python 依赖 |
| `gufic_env/` | 必需的机器人状态、运动学和滤波工具 |

## 安装

使用 Python 3.10 或更新版本，在虚拟环境中运行：

```sh
python -m pip install -r requirements.txt
```

## 运行前准备

本仓库只提供算法源码，不包含 MuJoCo 场景 XML、机器人网格或预训练模型，不能直接启动仿真。运行前需自行提供与控制器匹配的模型资源，并配置模型路径。

当前默认路径为 `mujoco_models/Indy7_wiping.xml`（相对于仓库根目录），XML 引用的网格也需同时提供。使用其他模型时，还需保证模型中的关节、刚体、传感器及接触对象名称与控制器访问接口匹配。

准备好模型资源后，可使用以下命令。

## 运行控制器

```sh
python main.py
```

未提供训练模型时，上述命令使用标称增益，运行带阶段安全层和能量调节的仿真控制链路；不代表训练后的 SAC 策略。

使用自己训练的模型：

```sh
python main.py --model-path results_rl/train/best_det_eval_model.zip
```

`main.py` 不保存结果文件。

## 训练

```sh
python train.py --total-timesteps 100000 --seed 42 --det-eval-interval 1000 --checkpoint-interval 0 --early-stop-patience-evals 0 --output-dir results_rl/train
```

训练过程会在指定目录生成模型、日志和训练曲线；这些输出不包含在本源码包中，并已由 `.gitignore` 排除。训练沿用原实现：预训练时关闭部署阶段安全层和能量调节，运行时启用。

本包不含 MuJoCo 场景与网格、预训练模型、实验结果、论文图表、测试、多种子汇总或对比实验脚本。原有核心算法保持不变，`train.py` 来自原训练脚本，`main.py` 为新增运行入口。

当前未指定开源许可证。
