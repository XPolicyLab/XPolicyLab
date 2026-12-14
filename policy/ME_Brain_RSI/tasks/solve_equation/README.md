# 方程任务

`solve_equation` 属于 Open 维度。本轮 agent track 不评测该任务。任务使用 `arx_x5`、`joint` 动作和单环境批量接口。机器人模型、字形模板和策略资源随仓库提供。

先按 [Meta SAM3 安装说明](https://github.com/facebookresearch/sam3#installation) 准备支持 CUDA 的 Python 3.12 环境和 PyTorch。在同一策略环境安装 SAM3 与其余依赖，使用兼容 NumPy 1.26 的 Pinocchio 和 OpenCV 版本。

```bash
cd XPolicyLab/policy/ME_Brain_RSI
git clone https://github.com/facebookresearch/sam3.git model_assets/sam3-source
python -m pip install -e model_assets/sam3-source -e ../.. \
  scipy pillow 'pin==2.7.0' 'opencv-python-headless<4.12' 'setuptools<82'
python -m pip check
```

先在 [Meta 的 Hugging Face 模型页](https://huggingface.co/facebook/sam3) 申请访问权限，再下载原生权重文件。方程任务的 SAM3 服务读取 `sam3.pt`：

```bash
hf auth login
hf download facebook/sam3 sam3.pt --local-dir model_assets/equation
export ME_BRAIN_EQUATION_SAM3_CHECKPOINT="$PWD/model_assets/equation/sam3.pt"
export ME_BRAIN_POLICY_PYTHON="$(command -v python)"

EVAL_ENV_TYPE=sim EVAL_NUM=1 ROBODOJO_NUM_ENVS=1 \
  bash eval.sh RoboDojo solve_equation none arx_x5 joint 0 0 0 uv base
```

将最后的 `base` 换成部署 RoboDojo 模拟器的 Conda 环境名称。策略启动时会从本地权重启动 SAM3 服务。可在运行输出中的 `equation_sam.log` 查看加载状态。

也可用 `ME_BRAIN_RUNTIME_CONFIG`，在 `tasks.solve_equation.environment` 中设置 `ME_BRAIN_EQUATION_SAM3_CHECKPOINT`。相对路径以 `ME_Brain_RSI` 目录为基准。已有旧资源包的环境可以继续使用 `equation_assets_root` 或 `ME_BRAIN_EQUATION_ASSETS`，其中的权重位于 `resources/68f08b08211ab2e3/assets/sam3.pt`。显式设置权重文件时优先读取该文件。
