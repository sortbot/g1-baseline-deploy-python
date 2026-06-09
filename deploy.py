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
                        部署端核心控制脚本 (deploy.py)
================================================================================

【学习指南】
这是整个部署系统的核心文件。理解这个文件需要搞清楚以下几个关键问题:

1. 观测向量怎么组装的 (96维各段从哪来)
2. action 怎么发给机器人的 (action_scale, PD控制)
3. 历史观测怎么管理的 (history buffer)

【数据流概览】
    传感器数据 (IMU, 关节编码器)
           ↓
    观测向量组装 (96维)
           ↓
    神经网络策略推理
           ↓
    动作输出 (29维)
           ↓
    PD控制计算目标位置
           ↓
    发送电机指令

【Sim2Real 核心对应】
训练端的每个设定都必须在部署端一一对应:
- num_obs: 96 (观测维度)
- num_actions: 29 (动作维度)
- action_scale: 0.25 (动作缩放)
- 各种 scale 值 (ang_vel_scale, dof_pos_scale, dof_vel_scale)
- history_length: 历史帧数

================================================================================
"""

import os
import sys
import time
from threading import Lock

import numpy as np
import torch

# ============================================================================
# Unitree SDK 导入
# ============================================================================
# DDS 通信相关
from unitree_sdk2py.core.channel import (
    ChannelFactoryInitialize,  # 初始化DDS通信工厂
    ChannelPublisher,          # 发布者 (发送电机指令)
    ChannelSubscriber,         # 订阅者 (接收机器人状态)
)

# 消息类型定义 (两种协议: go 和 hg)
# - go: 用于 Go1/Go2/B2 等四足机器人
# - hg: 用于 H1/G1 等人形机器人
from unitree_sdk2py.idl.default import (
    unitree_go_msg_dds__LowCmd_,    # Go协议的低级指令消息
    unitree_go_msg_dds__LowState_,  # Go协议的低级状态消息
    unitree_hg_msg_dds__LowCmd_,    # HG协议的低级指令消息
    unitree_hg_msg_dds__LowState_,  # HG协议的低级状态消息
)
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowCmd_ as LowCmdGo
from unitree_sdk2py.idl.unitree_go.msg.dds_ import LowState_ as LowStateGo
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowCmd_ as LowCmdHG
from unitree_sdk2py.idl.unitree_hg.msg.dds_ import LowState_ as LowStateHG
from unitree_sdk2py.utils.crc import CRC  # CRC校验，确保通信数据完整性
from unitree_sdk2py.utils.thread import RecurrentThread  # 定时循环线程

# ============================================================================
# 本地工具模块导入
# ============================================================================
from common.command_helper import (
    MotorMode,           # 电机控制模式 (PR=串联, AB=并联)
    create_damping_cmd,  # 创建阻尼模式指令 (安全停止)
    init_cmd_go,         # 初始化Go协议指令
    init_cmd_hg,         # 初始化HG协议指令
)
from common.remote_controller import KeyMap, RemoteController  # 遥控器处理
from common.rotation_helper import get_gravity_orientation, transform_imu_data  # IMU处理
from config import Config  # 配置加载


class Controller:
    """
    机器人控制器主类

    【职责】
    1. 加载训练好的策略模型 (TorchScript格式)
    2. 实时接收机器人状态 (IMU、关节位置/速度)
    3. 组装观测向量并运行策略推理
    4. 将动作转换为电机指令并发送

    【控制频率】
    - 策略推理: 50Hz (control_dt=0.02s)
    - 电机指令发布: 500Hz (确保实时性)

    【线程模型】
    - run_thread: 策略推理线程 (50Hz)
    - publish_thread: 指令发布线程 (500Hz)
    - 状态订阅: SDK内部回调线程
    """

    def __init__(self, config: Config, net: str) -> None:
        """
        初始化控制器

        Args:
            config: 配置对象 (从g1.yaml加载)
            net: 网络接口名称 (如 "eno1", "eth0")
        """
        # ====================================================================
        # 1. 初始化DDS通信
        # ====================================================================
        # 参数0表示使用默认域ID，net是网络接口
        ChannelFactoryInitialize(0, net)

        # ====================================================================
        # 2. 状态变量初始化
        # ====================================================================
        self.first_run = True  # 首次运行标志，用于初始化历史缓冲区
        self.config = config
        self.remote_controller = RemoteController()  # 遥控器状态解析器

        # ====================================================================
        # 3. 加载策略模型
        # ====================================================================
        # 使用 torch.jit.load 加载 TorchScript 模型
        # 模型路径在 g1.yaml 中配置: policy_path: "policy/g1/policy.pt"
        #
        # 【重要】查看模型结构的方法:
        #   policy = torch.jit.load('policy/g1/policy.pt')
        #   print(list(policy.named_buffers()))    # 查看buffer (如normalizer的mean/std)
        #   print(list(policy.named_parameters())) # 查看参数 (网络权重)
        self.policy = torch.jit.load(config.policy_path).eval()

        # ====================================================================
        # 4. 定时线程设置
        # ====================================================================
        # run_thread: 策略推理，频率由 control_dt 决定 (50Hz when dt=0.02)
        self.run_thread = RecurrentThread(interval=self.config.control_dt, target=self.run)
        # publish_thread: 指令发布，固定500Hz确保实时性
        self.publish_thread = RecurrentThread(interval=1 / 500, target=self.publish)
        self.cmd_lock = Lock()  # 指令锁，防止多线程竞争

        # ====================================================================
        # 5. 观测和动作数组初始化
        # ====================================================================
        # 关节位置/速度数组 (从机器人读取)
        self.joint_pos = np.zeros(config.num_actions, dtype=np.float32)  # 29维
        self.joint_vel = np.zeros(config.num_actions, dtype=np.float32)  # 29维
        # 上一步动作 (用于构建观测)
        self.action = np.zeros(config.num_actions, dtype=np.float32)     # 29维

        # [DEBUG] 控制环计时探针 (env DEBUG_TIMING=1 开启; 关闭时仅一个布尔判断, 对 V9 零影响)
        # 用途: 诊断 V10 "Python 转不了身" 是否源于控制环掉频/感知延迟 (静态接口已证一致)
        self._timing_on = bool(os.environ.get("DEBUG_TIMING"))
        self._t_last_run = None    # 上次 run() 进入时刻
        self._t_first_run = None   # 首次 run() 时刻 (算总平均 Hz)
        self._timing_n = 0         # 已计步数
        self._loop_dt_sum = 0.0    # 累计循环间隔 (s)
        self._loop_dt_max = 0.0    # 最大循环间隔 (s)
        self._infer_ms_sum = 0.0   # 累计推理耗时 (ms)
        self._infer_ms_max = 0.0   # 最大推理耗时 (ms)
        self._tick_last = None     # 上一步 low_state.tick
        self._tick_stale = 0       # tick 未推进的步数 (策略复用了旧 IMU/关节状态的次数)

        # ====================================================================
        # 6. 观测向量和历史缓冲区
        # ====================================================================
        # 当前帧观测 (96维)
        # 组成: [角速度3 + 重力方向3 + 速度指令3 + 关节位置29 + 关节速度29 + 上一动作29]
        self.current_obs = np.zeros(config.num_obs, dtype=np.float32)

        # 历史观测缓冲区
        # 形状: (history_length, num_obs)
        # 对于G1: history_length=1，即只用当前帧
        # 对于H1: history_length=10，用10帧历史
        self.current_obs_history = np.zeros((config.history_length, config.num_obs), dtype=np.float32)

        # ====================================================================
        # 7. 速度指令范围裁剪
        # ====================================================================
        # 从遥控器获取的速度指令需要限制在安全范围内
        # 这些值必须与训练端的 command_range 一致
        self.clip_min_command = np.array(
            [
                self.config.command_range["lin_vel_x"][0],  # 前向速度下限 -0.4 m/s
                self.config.command_range["lin_vel_y"][0],  # 横向速度下限 -0.4 m/s
                self.config.command_range["ang_vel_z"][0],  # 旋转速度下限 -1.57 rad/s
            ],
            dtype=np.float32,
        )
        self.clip_max_command = np.array(
            [
                self.config.command_range["lin_vel_x"][1],  # 前向速度上限 0.7 m/s
                self.config.command_range["lin_vel_y"][1],  # 横向速度上限 0.4 m/s
                self.config.command_range["ang_vel_z"][1],  # 旋转速度上限 1.57 rad/s
            ],
            dtype=np.float32,
        )

        # ====================================================================
        # 8. 策略预热 (Warmup)
        # ====================================================================
        # 在正式控制前运行50次推理，确保:
        # - JIT编译完成
        # - CUDA内存分配完成 (如果使用GPU)
        # - 消除首次推理的延迟尖峰
        for _ in range(50):
            with torch.inference_mode():
                obs = self.current_obs_history.reshape(1, -1).astype(np.float32)
                self.policy(torch.from_numpy(obs))

        # ====================================================================
        # 9. 通信协议选择与初始化
        # ====================================================================
        if config.msg_type == "hg":
            # HG协议: 用于G1人形机器人
            self.low_cmd = unitree_hg_msg_dds__LowCmd_()    # 指令消息
            self.low_state = unitree_hg_msg_dds__LowState_()  # 状态消息
            self.mode_pr_ = MotorMode.PR  # 串联控制模式

            # 创建发布者和订阅者
            self.lowcmd_publisher_ = ChannelPublisher(config.lowcmd_topic, LowCmdHG)
            self.lowcmd_publisher_.Init()

            self.lowstate_subscriber = ChannelSubscriber(config.lowstate_topic, LowStateHG)
            self.lowstate_subscriber.Init(self.LowStateHandler, 10)  # 回调函数，队列深度10

        elif config.msg_type == "go":
            # Go协议: 用于四足机器人或某些人形配置
            self.low_cmd = unitree_go_msg_dds__LowCmd_()
            self.low_state = unitree_go_msg_dds__LowState_()

            self.lowcmd_publisher_ = ChannelPublisher(config.lowcmd_topic, LowCmdGo)
            self.lowcmd_publisher_.Init()

            self.lowstate_subscriber = ChannelSubscriber(config.lowstate_topic, LowStateGo)
            self.lowstate_subscriber.Init(self.LowStateHandler, 10)
        else:
            raise ValueError("Invalid msg_type")

        # ====================================================================
        # 10. 启动流程
        # ====================================================================
        self.wait_for_low_state()  # 等待与机器人建立连接

        # 初始化电机指令
        if config.msg_type == "hg":
            self.low_cmd = init_cmd_hg(self.low_cmd, self.mode_machine_, self.mode_pr_)
        elif config.msg_type == "go":
            self.low_cmd = init_cmd_go(self.low_cmd, weak_motor=self.config.weak_motor)

        self.publish_thread.Start()  # 开始发布指令
        self.wait_for_start()        # 等待START按钮

        self.move_to_default_pos()   # 移动到默认站立姿态
        self.wait_for_control()      # 等待A按钮开始控制

        print("Start Control!")
        self.run_thread.Start()      # 开始策略控制循环

    def LowStateHandler(self, msg: LowStateHG):
        """
        机器人状态回调函数

        【调用时机】
        由SDK内部线程在收到机器人状态消息时调用

        【处理内容】
        1. 保存最新状态消息
        2. 解析遥控器数据
        """
        self.low_state = msg
        self.remote_controller.set(self.low_state.wireless_remote)

    def publish(self):
        """
        发布电机指令 (500Hz)

        【注意】
        - 使用锁保护指令数据
        - 每次发送前计算CRC校验
        """
        with self.cmd_lock:
            self.low_cmd.crc = CRC().Crc(self.low_cmd)
            self.lowcmd_publisher_.Write(self.low_cmd)

    def stop(self):
        """
        紧急停止

        【动作】
        1. 停止发布线程
        2. 发送阻尼指令 (所有电机进入阻尼模式，缓慢停止)
        3. 退出程序

        【触发条件】
        遥控器按下 SELECT 按钮
        """
        print("Select Button detected, Exit!")
        self.publish_thread.Wait()
        with self.cmd_lock:
            self.low_cmd = create_damping_cmd(self.low_cmd)
            self.low_cmd.crc = CRC().Crc(self.low_cmd)
            self.lowcmd_publisher_.Write(self.low_cmd)
        time.sleep(0.2)
        sys.exit(0)

    def wait_for_low_state(self):
        """
        等待与机器人建立连接

        【原理】
        检查 low_state.tick 是否非零，非零表示已收到有效状态
        """
        while self.low_state.tick == 0:
            time.sleep(self.config.control_dt)
        self.mode_machine_ = self.low_state.mode_machine
        print("Successfully connected to the robot.")

    def wait_for_start(self):
        """
        等待START按钮信号

        【状态】零力矩状态
        此时机器人没有施加力矩，可以手动摇晃测试通信
        """
        print("Enter zero torque state.")
        # AUTO_START 环境变量: 用于自动化测试
        if os.environ.get("AUTO_START"):
            print("AUTO_START enabled, skipping button wait (3s delay)...")
            time.sleep(3.0)
            return
        print("Waiting for the start signal to move to default pos...")
        while self.remote_controller.button[KeyMap.start] != 1:
            if self.remote_controller.button[KeyMap.select] == 1:
                self.stop()
            time.sleep(self.config.control_dt)

    def move_to_default_pos(self):
        """
        平滑移动到默认站立姿态

        【原理】
        在2秒内线性插值从当前位置移动到目标位置
        alpha = i / num_step，从0到1
        pos = init_pos * (1 - alpha) + target_pos * alpha

        【注意】
        此时使用位置控制 (kp, kd)，而非策略控制
        """
        print("Moving to default pos.")
        total_time = 2  # 总时间2秒
        num_step = int(total_time / self.config.control_dt)  # 步数

        dof_idx = self.config.joint2motor_idx  # 关节到电机的索引映射
        dof_size = len(dof_idx)

        # 记录初始位置
        init_dof_pos = np.zeros(dof_size, dtype=np.float32)
        for i in range(dof_size):
            init_dof_pos[i] = self.low_state.motor_state[dof_idx[i]].q

        # 线性插值移动
        for i in range(num_step):
            if self.remote_controller.button[KeyMap.select] == 1:
                self.stop()
            alpha = i / num_step
            with self.cmd_lock:
                for j in range(dof_size):
                    motor_idx = dof_idx[j]
                    target_pos = self.config.default_joint_pos[j]
                    # 位置插值
                    self.low_cmd.motor_cmd[motor_idx].q = init_dof_pos[j] * (1 - alpha) + target_pos * alpha
                    self.low_cmd.motor_cmd[motor_idx].dq = 0  # 目标速度为0
                    self.low_cmd.motor_cmd[motor_idx].kp = self.config.kps[j]  # 位置增益
                    self.low_cmd.motor_cmd[motor_idx].kd = self.config.kds[j]  # 速度增益
                    self.low_cmd.motor_cmd[motor_idx].tau = 0  # 前馈力矩为0
            time.sleep(self.config.control_dt)

    def wait_for_control(self):
        """
        等待A按钮开始策略控制

        【状态】默认姿态站立状态
        机器人已站立，等待开始策略控制
        """
        print("Enter default pos state.")
        if os.environ.get("AUTO_START"):
            print("AUTO_START enabled, starting control (2s delay)...")
            time.sleep(2.0)
            return
        print("Waiting for the Button A signal to Start Control...")
        while self.remote_controller.button[KeyMap.A] != 1:
            if self.remote_controller.button[KeyMap.select] == 1:
                self.stop()
            time.sleep(self.config.control_dt)

    def run(self):
        """
        策略控制主循环 (50Hz)

        【这是整个文件最核心的函数！】

        【数据流】
        1. 读取传感器数据 (关节位置/速度, IMU)
        2. 组装观测向量 (96维)
        3. 运行策略推理
        4. 计算目标关节位置
        5. 发送电机指令

        ============================================================
        观测向量组装详解 (96维 for G1)
        ============================================================
        索引范围          | 内容              | 维度 | 缩放因子
        ------------------|-------------------|------|------------------
        [0:3]             | 角速度            | 3    | ang_vel_scale
        [3:6]             | 重力方向          | 3    | 无
        [6:9]             | 速度指令          | 3    | command_scale
        [9:38]            | 关节位置-默认位置 | 29   | dof_pos_scale
        [38:67]           | 关节速度          | 29   | dof_vel_scale
        [67:96]           | 上一步动作        | 29   | 无
        ============================================================
        总计: 3 + 3 + 3 + 29 + 29 + 29 = 96 维

        【Sim2Real关键】
        这里的观测组装顺序和缩放因子必须与训练端 velocity_env_cfg.py
        中的 ObservationsCfg 完全一致！
        """
        # [DEBUG] 控制环计时: 本次 run() 与上次的真实间隔应 ≈ control_dt=0.02s (50Hz)
        if self._timing_on:
            _t_now = time.perf_counter()
            if self._t_last_run is not None:
                _dt = _t_now - self._t_last_run
                self._loop_dt_sum += _dt
                self._loop_dt_max = max(self._loop_dt_max, _dt)
            else:
                self._t_first_run = _t_now
            self._t_last_run = _t_now
            # lowstate 新鲜度: tick 未推进 = 本步策略复用了上一步的 IMU/关节状态
            _tick = self.low_state.tick
            if self._tick_last is not None and _tick == self._tick_last:
                self._tick_stale += 1
            self._tick_last = _tick

        # ================================================================
        # Step 1: 读取关节状态
        # ================================================================
        # 通过 joint2motor_idx 映射将电机索引转换为关节索引
        # joint2motor_idx 定义在 g1.yaml 中
        for i in range(len(self.config.joint2motor_idx)):
            self.joint_pos[i] = self.low_state.motor_state[self.config.joint2motor_idx[i]].q   # 位置 (rad)
            self.joint_vel[i] = self.low_state.motor_state[self.config.joint2motor_idx[i]].dq  # 速度 (rad/s)

        # ================================================================
        # Step 2: 读取IMU数据
        # ================================================================
        quat = self.low_state.imu_state.quaternion  # 四元数 [w, x, y, z]
        ang_vel = np.array([self.low_state.imu_state.gyroscope], dtype=np.float32)  # 角速度 [wx, wy, wz]

        # 如果IMU安装在躯干而非骨盆，需要进行坐标变换
        # H1机器人的IMU在躯干，需要考虑腰部偏航角的影响
        if self.config.imu_type == "torso":
            waist_yaw = self.low_state.motor_state[self.config.torso_idx].q
            waist_yaw_omega = self.low_state.motor_state[self.config.torso_idx].dq
            quat, ang_vel = transform_imu_data(
                waist_yaw=waist_yaw, waist_yaw_omega=waist_yaw_omega, imu_quat=quat, imu_omega=ang_vel
            )

        # ================================================================
        # Step 3: 计算重力方向向量
        # ================================================================
        # 将四元数转换为重力在机器人坐标系中的方向
        # 这告诉策略机器人的倾斜程度
        gravity_orientation = get_gravity_orientation(quat)

        # ================================================================
        # Step 4: 缩放传感器数据
        # ================================================================
        # 【重要】这些缩放因子必须与训练端一致！
        # 关节位置: 减去默认位置后乘以缩放因子
        joint_pos = (self.joint_pos - self.config.default_joint_pos) * self.config.dof_pos_scale
        # 关节速度: 直接乘以缩放因子
        joint_vel = self.joint_vel * self.config.dof_vel_scale
        # 角速度: 直接乘以缩放因子
        ang_vel = ang_vel * self.config.ang_vel_scale

        # ================================================================
        # Step 5: 处理遥控器指令
        # ================================================================
        # 遥控器摇杆映射:
        # - ly (左摇杆Y): 前后速度
        # - lx (左摇杆X): 左右速度 (注意取负)
        # - rx (右摇杆X): 旋转速度 (注意取负)
        command = np.array(
            [self.remote_controller.ly, -self.remote_controller.lx, -self.remote_controller.rx], dtype=np.float32
        )
        command *= self.config.command_scale  # 应用命令缩放
        command = np.clip(command, self.clip_min_command, self.clip_max_command)  # 限制在安全范围

        # ================================================================
        # Step 6: 组装观测向量 (96维)
        # ================================================================
        num_actions = self.config.num_actions  # 29
        self.current_obs[:3] = ang_vel                                      # [0:3]   角速度
        self.current_obs[3:6] = gravity_orientation                         # [3:6]   重力方向
        self.current_obs[6:9] = command                                     # [6:9]   速度指令
        self.current_obs[9 : 9 + num_actions] = joint_pos                   # [9:38]  关节位置
        self.current_obs[9 + num_actions : 9 + num_actions * 2] = joint_vel # [38:67] 关节速度
        self.current_obs[9 + num_actions * 2 : 9 + num_actions * 3] = self.action  # [67:96] 上一动作

        # ================================================================
        # Step 7: 更新历史缓冲区
        # ================================================================
        # 历史缓冲区管理: FIFO队列
        # - history_length=1: 只用当前帧，无需历史
        # - history_length>1: 滑动窗口，新观测加到末尾，旧的移出
        if self.first_run:
            # 首次运行: 用当前观测填充整个历史
            self.current_obs_history[:] = self.current_obs.reshape(1, -1)
            self.first_run = False
        else:
            # 后续运行: 滑动窗口更新
            # [1:] 去掉最旧的，然后在末尾加上新的
            self.current_obs_history = np.concatenate(
                (self.current_obs_history[1:], self.current_obs.reshape(1, -1)), axis=0
            )

        # ================================================================
        # Step 8: 策略推理
        # ================================================================
        # 将历史观测展平为1D向量
        # history_length=1: (1, 96) 单帧，直接 reshape（V9 走此分支，行为不变）
        # history_length>1: per-term 展平以匹配 IsaacLab。
        #   IsaacLab 对每个 obs term 各自展平自己的 [H, dim]（oldest-first）再按 term 顺序拼接：
        #   [ang_vel×H, gravity×H, cmd×H, jpos×H, jvel×H, act×H]
        #   注意：整帧 reshape(=TIME-MAJOR) 与 .T.reshape(=逐标量) 均错误，会导致 action 发散。
        #   切片顺序复用 Step 6 (上方) 的 current_obs 装配顺序。
        if self.config.history_length > 1:
            h = self.current_obs_history  # (H, 96), oldest-first
            n = self.config.num_actions   # 29
            obs = np.concatenate([
                h[:, 0:3].reshape(-1),                  # ang_vel × H
                h[:, 3:6].reshape(-1),                  # projected_gravity × H
                h[:, 6:9].reshape(-1),                  # velocity_commands × H
                h[:, 9:9 + n].reshape(-1),              # joint_pos_rel × H
                h[:, 9 + n:9 + 2 * n].reshape(-1),      # joint_vel_rel × H
                h[:, 9 + 2 * n:9 + 3 * n].reshape(-1),  # last_action × H
            ]).reshape(1, -1).astype(np.float32)
        else:
            obs = self.current_obs_history.reshape(1, -1).astype(np.float32)

        # 运行策略推理
        # 输入: 观测向量 (带clip防止异常值)
        # 输出: 动作向量 (29维，归一化到约[-1, 1])
        #
        # 【数据流】
        # obs → [Normalizer] → [LSTM/MLP] → action
        #
        # 注意: normalizer 的 mean/std 已经烘焙到 TorchScript 模型中
        if self._timing_on:
            _t_infer0 = time.perf_counter()
        self.action = self.policy(torch.from_numpy(obs).clip(-100, 100)).clip(-100, 100).detach().numpy().squeeze()
        if self._timing_on:
            _infer_ms = (time.perf_counter() - _t_infer0) * 1000.0
            self._infer_ms_sum += _infer_ms
            self._infer_ms_max = max(self._infer_ms_max, _infer_ms)
            self._timing_n += 1
            if self._timing_n % 50 == 0:
                _elapsed = (self._t_last_run - self._t_first_run) if (self._t_first_run and self._t_last_run) else 0.0
                _hz = self._timing_n / _elapsed if _elapsed > 0 else 0.0
                _loop_n = max(1, self._timing_n - 1)
                print(
                    f"[TIMING] n={self._timing_n} "
                    f"loop_dt avg={1000.0 * self._loop_dt_sum / _loop_n:.2f}ms max={1000.0 * self._loop_dt_max:.2f}ms "
                    f"infer avg={self._infer_ms_sum / self._timing_n:.2f}ms max={self._infer_ms_max:.2f}ms "
                    f"effHz={_hz:.1f} stale_ticks={self._tick_stale}",
                    flush=True,
                )

        # ================================================================
        # Step 9: 计算目标关节位置并发送指令
        # ================================================================
        # 【PD控制公式】
        # target_pos = default_pos + action * action_scale
        # torque = kp * (target_pos - current_pos) + kd * (0 - current_vel)
        #
        # action_scale=0.25 意味着网络输出1时，关节偏移0.25 rad (约14度)
        target_dof_pos = self.config.default_joint_pos + self.action * self.config.action_scale

        with self.cmd_lock:
            for i in range(len(self.config.joint2motor_idx)):
                # 只设置目标位置，kp/kd 在 move_to_default_pos 中已设置
                self.low_cmd.motor_cmd[self.config.joint2motor_idx[i]].q = target_dof_pos[i]


if __name__ == "__main__":
    """
    主程序入口

    【使用方法】
    python deploy.py --net eno1 --config_path configs/g1.yaml

    【启动流程】
    1. 机器人进入调试模式 (L2+R2)
    2. 连接到机器人网络端口
    3. 运行脚本
    4. 零力矩状态 (可以手动摇晃测试)
    5. 按START按钮移动到默认姿态
    6. 放下机器人
    7. 按A按钮开始策略控制
    8. 使用摇杆控制移动
    9. 按SELECT退出并进入阻尼模式
    """
    import argparse

    parser = argparse.ArgumentParser()
    parser.add_argument("--net", type=str, default="eno1", help="network interface")
    parser.add_argument("--config_path", type=str, default="configs/g1.yaml", help="configuration file path")
    args = parser.parse_args()

    config = Config(args.config_path)
    controller = Controller(config, args.net)

    try:
        while True:
            if controller.remote_controller.button[KeyMap.select] == 1:
                print("Select Button detected, Exit!")
                break
            time.sleep(0.01)
    finally:
        # 清理: 停止线程，发送阻尼指令
        controller.run_thread.Wait()
        controller.publish_thread.Wait()
        with controller.cmd_lock:
            controller.low_cmd = create_damping_cmd(controller.low_cmd)
            controller.low_cmd.crc = CRC().Crc(controller.low_cmd)
            controller.lowcmd_publisher_.Write(controller.low_cmd)
        time.sleep(0.2)
        print("Exit")
