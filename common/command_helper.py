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
                        电机指令辅助模块 (command_helper.py)
================================================================================

【功能】
创建和初始化发送给机器人的电机指令消息

【电机控制模式】
Unitree 机器人支持多种电机控制模式:

1. 位置控制 (最常用):
   torque = kp * (q_target - q_current) + kd * (dq_target - dq_current) + tau_ff
   - q_target: 目标位置
   - kp: 位置增益
   - dq_target: 目标速度 (通常为0)
   - kd: 速度增益/阻尼
   - tau_ff: 前馈力矩

2. 阻尼模式 (安全停止):
   kp = 0, kd > 0
   电机会缓慢停止，用于紧急情况

3. 零力矩模式:
   kp = 0, kd = 0, tau = 0
   电机完全自由，可以手动移动

【消息协议】
- HG 协议: 用于 G1 人形机器人
- GO 协议: 用于 Go1/Go2/B2 四足机器人

================================================================================
"""

from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG


class MotorMode:
    """
    电机控制模式

    【G1/H1 人形机器人特有】
    人形机器人的某些关节使用特殊的控制模式:

    - PR (Series): 串联控制，用于俯仰/滚转关节
    - AB (Parallel): 并联控制，用于 A/B 轴关节

    这与电机的物理安装方式有关。
    """
    PR = 0  # Series Control - 串联控制 (Pitch/Roll 关节)
    AB = 1  # Parallel Control - 并联控制 (A/B 轴关节)


def create_damping_cmd(cmd: LowCmdGo | LowCmdHG):
    """
    创建阻尼模式指令 (安全停止)

    【用途】
    紧急停止时使用。所有电机进入阻尼模式，机器人会缓慢停止运动。

    【参数设置】
    - q = 0: 目标位置无效 (因为 kp=0)
    - dq = 0: 目标速度
    - kp = 0: 无位置控制
    - kd = 10: 阻尼系数，让电机缓慢停止
    - tau = 0: 无前馈力矩

    【行为】
    torque = kd * (0 - dq_current)
    电机会以 kd 为阻尼系数减速停止

    Args:
        cmd: 电机指令消息 (HG 或 GO 协议)

    Returns:
        修改后的指令消息
    """
    size = len(cmd.motor_cmd)
    for i in range(size):
        cmd.motor_cmd[i].q = 0      # 目标位置 (无效)
        cmd.motor_cmd[i].dq = 0     # 目标速度
        cmd.motor_cmd[i].kp = 0     # 位置增益 = 0，禁用位置控制
        cmd.motor_cmd[i].kd = 10    # 阻尼系数，让电机缓慢停止
        cmd.motor_cmd[i].tau = 0    # 前馈力矩
    return cmd


def create_zero_cmd(cmd: LowCmdGo | LowCmdHG):
    """
    创建零力矩指令

    【用途】
    让机器人完全松弛，可以手动移动关节。
    用于调试和初始化阶段。

    【参数设置】
    所有参数都为 0，电机不施加任何力矩。

    【警告】
    使用此模式时，机器人会倒下！仅在有支撑时使用。

    Args:
        cmd: 电机指令消息

    Returns:
        修改后的指令消息
    """
    size = len(cmd.motor_cmd)
    for i in range(size):
        cmd.motor_cmd[i].q = 0
        cmd.motor_cmd[i].dq = 0
        cmd.motor_cmd[i].kp = 0
        cmd.motor_cmd[i].kd = 0
        cmd.motor_cmd[i].tau = 0
    return cmd


def init_cmd_hg(cmd: LowCmdHG, mode_machine: int, mode_pr: int):
    """
    初始化 HG 协议指令 (用于 G1 人形机器人)

    【用途】
    设置 HG 协议特有的字段，并将所有电机初始化为零状态。

    【HG 协议特有字段】
    - mode_machine: 机器状态模式 (从 low_state 读取)
    - mode_pr: PR/AB 控制模式选择
    - motor_cmd[i].mode = 1: 使能电机

    Args:
        cmd: HG 协议电机指令消息
        mode_machine: 机器状态模式
        mode_pr: PR 控制模式

    Returns:
        初始化后的指令消息
    """
    cmd.mode_machine = mode_machine  # 机器状态
    cmd.mode_pr = mode_pr            # PR/AB 模式
    size = len(cmd.motor_cmd)
    for i in range(size):
        cmd.motor_cmd[i].mode = 1    # 使能电机
        cmd.motor_cmd[i].q = 0       # 目标位置
        cmd.motor_cmd[i].dq = 0      # 目标速度
        cmd.motor_cmd[i].kp = 0      # 位置增益
        cmd.motor_cmd[i].kd = 0      # 速度增益
        cmd.motor_cmd[i].tau = 0     # 前馈力矩
    return cmd


def init_cmd_go(cmd: LowCmdGo, weak_motor: list):
    """
    初始化 GO 协议指令 (用于四足机器人或 H1)

    【用途】
    设置 GO 协议特有的字段，处理弱电机的特殊模式。

    【GO 协议特有字段】
    - head[0], head[1]: 消息头标识 (0xFE, 0xEF)
    - level_flag: 控制等级 (0xFF = 低级控制)
    - gpio: GPIO 状态

    【电机模式】
    - mode = 0x0A (10): 标准电机模式
    - mode = 0x01 (1): 弱电机模式 (用于手臂等小力矩电机)

    【弱电机说明】
    某些机器人 (如 H1) 的手臂电机功率较小，
    需要使用不同的控制模式以避免过载。

    Args:
        cmd: GO 协议电机指令消息
        weak_motor: 弱电机索引列表 (如 [10, 11, 12, ...])

    Returns:
        初始化后的指令消息
    """
    # GO 协议消息头
    cmd.head[0] = 0xFE  # 消息头标识1
    cmd.head[1] = 0xEF  # 消息头标识2
    cmd.level_flag = 0xFF  # 低级控制模式
    cmd.gpio = 0  # GPIO 状态

    size = len(cmd.motor_cmd)
    for i in range(size):
        if i in weak_motor:
            # 弱电机使用模式 1
            cmd.motor_cmd[i].mode = 1
        else:
            # 标准电机使用模式 0x0A
            cmd.motor_cmd[i].mode = 0x0A
        cmd.motor_cmd[i].q = 0
        cmd.motor_cmd[i].dq = 0
        cmd.motor_cmd[i].kp = 0
        cmd.motor_cmd[i].kd = 0
        cmd.motor_cmd[i].tau = 0
    return cmd
