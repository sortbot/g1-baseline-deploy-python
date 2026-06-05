"""
================================================================================
                    策略转换脚本 (convert_policy.py)
================================================================================

【功能】
将训练端保存的 checkpoint (model_xxxx.pt) 转换为部署端使用的 TorchScript 模型

【背景知识】

1. 训练端保存格式:
   训练时使用 rsl_rl 框架，保存的 checkpoint 包含:
   - model_state_dict: 网络权重 (包括 actor, critic, normalizer)
   - optimizer_state_dict: 优化器状态
   - iter: 训练迭代次数
   - ... 其他训练状态

2. 部署端需要格式:
   - TorchScript 格式 (.pt)，可以不依赖 Python 运行
   - 只需要 actor 部分的权重
   - 可能需要包装 history buffer

【转换策略】

方案A: 直接导出 LSTM 策略 (推荐，如果部署支持)
   - 使用 torch.jit.script 导出完整 LSTM 网络
   - 部署时管理 hidden state

方案B: 展开为 History Buffer (本文件使用)
   - 将 LSTM 展开为固定长度的历史窗口
   - 用 MLP 处理拼接的历史观测
   - 更简单，但可能损失表达能力

【Sim2Real 关键】
转换时必须确保:
1. 网络结构与训练时一致
2. Normalizer 的 mean/std 正确加载
3. 输入/输出维度匹配

================================================================================
"""

import torch
import torch.nn as nn

# ============================================================================
# 加载训练 checkpoint
# ============================================================================
# 训练时保存的模型文件
# 包含完整的训练状态: 网络权重、优化器状态等
#
# 【文件来源】
# 训练端运行 on_policy_runner.py 的 save() 方法生成
# 路径示例: /home/ax/Desktop/第一轮训练/model_4999.pt
ckpt = torch.load('/home/ax/Desktop/第一轮训练/model_4999.pt', map_location='cpu', weights_only=False)

# ============================================================================
# 常量定义 (必须与训练端一致！)
# ============================================================================
# 单帧观测维度
# 3(ang_vel) + 3(gravity) + 3(cmd) + 29(pos) + 29(vel) + 29(action) = 96
NUM_OBS = 96

# 历史帧数
# 这里使用5帧历史，将 LSTM 的时序建模展开为固定窗口
# 【注意】如果训练时使用 LSTM，这里的 HISTORY_LEN 需要根据
# LSTM 的有效记忆长度来设定
HISTORY_LEN = 5


class ActorMLP(nn.Module):
    """
    Actor 网络 (MLP 版本)

    【网络结构】
    输入: NUM_OBS × HISTORY_LEN = 96 × 5 = 480 维
    隐藏层: 512 → 256 → 128
    输出: 29 维 (关节动作)

    【激活函数】
    ELU (Exponential Linear Unit)
    - 正值部分: f(x) = x
    - 负值部分: f(x) = α(e^x - 1), 这里 α=1

    ELU 相比 ReLU 的优点:
    - 负值部分有梯度，避免"死神经元"
    - 输出均值更接近0，有助于学习

    【必须与训练端一致！】
    这里的网络结构必须与训练端 rsl_rl_ppo_cfg.py 中的
    actor_hidden_dims 和 activation 一致
    """
    def __init__(self):
        super().__init__()
        self.actor = nn.Sequential(
            # 第一层: 480 → 512
            nn.Linear(NUM_OBS * HISTORY_LEN, 512), nn.ELU(alpha=1.0),
            # 第二层: 512 → 256
            nn.Linear(512, 256), nn.ELU(alpha=1.0),
            # 第三层: 256 → 128
            nn.Linear(256, 128), nn.ELU(alpha=1.0),
            # 输出层: 128 → 29 (无激活函数)
            nn.Linear(128, 29),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        Args:
            x: 输入观测，形状 (batch, NUM_OBS × HISTORY_LEN)

        Returns:
            动作，形状 (batch, 29)
        """
        return self.actor(x)


class PolicyWrapper(torch.nn.Module):
    """
    策略包装器

    【功能】
    1. 接收单帧观测 (96维)
    2. 内部维护历史缓冲区 (5帧)
    3. 输出动作 (29维)

    【History Buffer 原理】

    传统 LSTM 策略:
        obs_t → LSTM(hidden_t-1) → hidden_t → MLP → action_t

    History Buffer 策略:
        [obs_t-4, obs_t-3, obs_t-2, obs_t-1, obs_t] → MLP → action_t

    将 LSTM 的隐式时序建模转换为显式的历史窗口
    优点: 部署简单，不需要管理 hidden state
    缺点: 需要更大的输入维度，可能损失长程依赖

    【内存布局】
    history buffer 形状: (1, NUM_OBS × HISTORY_LEN)
    内容: [obs_t-4 | obs_t-3 | obs_t-2 | obs_t-1 | obs_t]

    更新时: 左移 NUM_OBS 个元素，新观测放在最右边
    """
    def __init__(self, actor: ActorMLP):
        super().__init__()
        self.actor = actor
        self.num_obs: int = NUM_OBS
        self.history_len: int = HISTORY_LEN

        # 历史缓冲区
        # 使用 register_buffer 注册，这样会被 state_dict 保存
        # 并且在 torch.jit.trace 时会被正确处理
        self.register_buffer('history', torch.zeros(1, NUM_OBS * HISTORY_LEN))

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """
        前向传播

        【数据流】
        1. 将输入 reshape 为 (1, num_obs)
        2. 更新历史缓冲区 (FIFO)
        3. 将历史缓冲区送入 actor 网络
        4. 返回动作

        Args:
            obs: 当前帧观测，形状 (1, NUM_OBS) 或 (NUM_OBS,)

        Returns:
            动作，形状 (1, 29)
        """
        obs = obs.view(1, self.num_obs)

        # 更新历史缓冲区:
        # 左移历史 (去掉最旧的 num_obs 个元素)
        # 右边放新观测
        # history = [old_t-4 | old_t-3 | old_t-2 | old_t-1 | obs_t]
        #         → [old_t-3 | old_t-2 | old_t-1 | obs_t   | ???  ]  (shift)
        #         → [old_t-3 | old_t-2 | old_t-1 | obs_t   | obs_t]  (cat)
        self.history = torch.cat([self.history[:, self.num_obs:], obs], dim=1)

        return self.actor(self.history)

    def reset(self) -> None:
        """
        重置历史缓冲区

        【调用时机】
        - 机器人启动时
        - Episode 结束时 (如果需要)
        """
        self.history.zero_()


# ============================================================================
# 加载权重
# ============================================================================
# 创建 actor 网络实例
actor = ActorMLP()

# 从 checkpoint 中提取 actor 相关的权重
# checkpoint 中的 key 示例:
# - 'actor.0.weight': 第一层权重
# - 'actor.0.bias': 第一层偏置
# - 'memory_a.rnn.weight_ih_l0': LSTM 权重 (如果有)
# - 'actor_obs_normalizer._mean': normalizer 的均值
#
# 我们只需要 'actor' 开头的权重
actor_state = {k: v for k, v in ckpt['model_state_dict'].items() if 'actor' in k}

# 加载权重
# 【注意】如果网络结构与训练时不同，这里会报错
actor.load_state_dict(actor_state)

# 设置为评估模式 (禁用 dropout 等)
actor.eval()

# ============================================================================
# 包装策略
# ============================================================================
# 用 PolicyWrapper 包装 actor，添加历史缓冲区
wrapper = PolicyWrapper(actor)
wrapper.eval()

# ============================================================================
# 导出 TorchScript
# ============================================================================
# 使用 torch.jit.trace 导出
# trace 会记录一次前向传播的所有操作，生成计算图
#
# 【trace vs script】
# - trace: 记录一次执行，适合简单的数据流
# - script: 解析 Python 代码，适合有控制流的模型
#
# 【注意】
# trace 时 history buffer 的更新会被记录
# 这意味着模型在推理时会自动维护历史
dummy = torch.randn(1, NUM_OBS)
traced = torch.jit.trace(wrapper, dummy)

# 保存 TorchScript 模型
traced.save('policy/g1/policy.pt')
print('Policy saved with history wrapper!')

# ============================================================================
# 验证
# ============================================================================
# 简单测试：输入随机观测，检查输出形状
test_input = torch.randn(1, NUM_OBS)
output = traced(test_input)
print(f'Input: {test_input.shape} -> Output: {output.shape}')
# 期望输出: Input: torch.Size([1, 96]) -> Output: torch.Size([1, 29])
