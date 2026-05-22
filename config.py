# Copyright (c) 2022-2025, The unitree_rl_gym Project Developers.
# All rights reserved.
# Original code is licensed under BSD-3-Clause.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
# Modifications are licensed under BSD-3-Clause.
#
# This file contains code derived from unitree_rl_gym Project (BSD-3-Clause license)
# with modifications by Legged Lab Project (BSD-3-Clause license).

"""
================================================================================
                        配置加载模块 (config.py)
================================================================================

【功能】
从 YAML 文件加载机器人部署配置，并转换为 Python 对象供 deploy.py 使用

【使用方法】
    config = Config("configs/g1.yaml")
    print(config.num_obs)        # 96
    print(config.action_scale)   # 0.25

【配置文件结构】
参见 configs/g1.yaml 的详细注释

================================================================================
"""

import numpy as np
import yaml


class Config:
    """
    配置类

    【作用】
    将 YAML 配置文件解析为 Python 对象，方便在代码中访问

    【属性分类】
    1. 控制参数: control_dt
    2. 通信参数: msg_type, imu_type, lowcmd_topic, lowstate_topic
    3. 模型参数: policy_path, history_length
    4. 关节参数: joint2motor_idx, kps, kds, default_joint_pos
    5. 缩放参数: ang_vel_scale, dof_pos_scale, dof_vel_scale, action_scale
    6. 维度参数: num_actions, num_obs
    7. 指令参数: command_scale, command_range
    """

    def __init__(self, file_path) -> None:
        """
        从 YAML 文件加载配置

        Args:
            file_path: YAML 配置文件路径 (如 "configs/g1.yaml")
        """
        with open(file_path) as f:
            config = yaml.load(f, Loader=yaml.FullLoader)

            # ==================================================================
            # 控制频率
            # ==================================================================
            # 控制周期 (秒)，决定策略推理频率
            # 50Hz 控制: control_dt = 0.02
            self.control_dt = config["control_dt"]

            # ==================================================================
            # 通信协议
            # ==================================================================
            # 消息类型: "hg" (G1人形) 或 "go" (四足/H1)
            self.msg_type = config["msg_type"]

            # IMU 位置: "pelvis" (骨盆) 或 "torso" (躯干)
            # 如果是 torso，需要根据腰部角度进行坐标变换
            self.imu_type = config["imu_type"]

            # 弱电机列表 (某些电机控制能力较弱，需要特殊处理)
            # H1 的手臂电机 [10-19] 是弱电机
            self.weak_motor = []
            if "weak_motor" in config:
                self.weak_motor = config["weak_motor"]

            # DDS 话题名称
            self.lowcmd_topic = config["lowcmd_topic"]    # 发送指令的话题
            self.lowstate_topic = config["lowstate_topic"]  # 接收状态的话题

            # ==================================================================
            # 策略模型
            # ==================================================================
            # TorchScript 模型路径
            # 使用 torch.jit.load() 加载
            self.policy_path = config["policy_path"]

            # ==================================================================
            # 关节映射与控制增益
            # ==================================================================
            # 关节索引到电机ID的映射
            # policy 输出的第 i 个动作对应 joint2motor_idx[i] 号电机
            self.joint2motor_idx = config["joint2motor_idx"]

            # PD 控制增益
            # kp: 位置增益，值越大位置跟踪越紧
            # kd: 速度增益，值越大阻尼越强
            self.kps = config["kps"]
            self.kds = config["kds"]

            # 默认关节位置 (弧度)
            # 策略输出 action=0 时的关节位置
            # target_pos = default_joint_pos + action * action_scale
            self.default_joint_pos = np.array(config["default_joint_pos"], dtype=np.float32)

            # 躯干电机索引 (仅当 imu_type="torso" 时使用)
            # 用于 IMU 坐标变换
            if "torso_idx" in config:
                self.torso_idx = config["torso_idx"]

            # ==================================================================
            # 缩放因子 (Sim2Real 关键！)
            # ==================================================================
            # 这些值必须与训练端的设置完全一致！

            # 角速度缩放 (IMU 陀螺仪数据)
            self.ang_vel_scale = config["ang_vel_scale"]

            # 关节位置缩放
            # 注意: 实际使用的是 (joint_pos - default_pos) * scale
            self.dof_pos_scale = config["dof_pos_scale"]

            # 关节速度缩放
            self.dof_vel_scale = config["dof_vel_scale"]

            # 动作缩放
            # 网络输出 × action_scale = 关节位置偏移
            self.action_scale = config["action_scale"]

            # 速度指令缩放
            # 遥控器输入 × command_scale = 速度指令
            self.command_scale = np.array(config["command_scale"], dtype=np.float32)

            # ==================================================================
            # 维度参数
            # ==================================================================
            # 动作空间维度 = 可控关节数
            self.num_actions = config["num_actions"]

            # 观测空间维度
            # G1: 3(ang_vel) + 3(gravity) + 3(cmd) + 29(pos) + 29(vel) + 29(action) = 96
            self.num_obs = config["num_obs"]

            # 观测历史长度
            # 1: 只用当前帧
            # >1: 使用多帧历史 (用于 MLP 或 TCN)
            self.history_length = config["history_length"]

            # 速度指令范围
            # 限制遥控器输入，确保安全
            self.command_range = config["command_range"]
