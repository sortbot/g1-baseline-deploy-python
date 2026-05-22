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
                        IMU 数据处理模块 (rotation_helper.py)
================================================================================

【功能】
1. 从四元数计算重力在机器人坐标系中的方向
2. 处理 IMU 安装位置不同导致的坐标变换

【数学背景】

四元数表示旋转: q = [w, x, y, z]
其中 w 是实部，(x, y, z) 是虚部

世界坐标系下的重力向量: g_world = [0, 0, -1]
机器人坐标系下的重力向量: g_robot = R^T * g_world

其中 R 是机器人姿态的旋转矩阵

【Sim2Real 关键】
重力方向是观测向量的一部分 (obs[3:6])
这告诉策略机器人当前的倾斜程度，对平衡控制至关重要

================================================================================
"""

import numpy as np
from scipy.spatial.transform import Rotation as R


def get_gravity_orientation(quaternion):
    """
    从四元数计算重力在机器人坐标系中的方向向量

    【原理】
    世界坐标系中重力方向是 [0, 0, -1] (向下)
    我们需要知道这个向量在机器人坐标系中的表示

    设机器人姿态四元数为 q，对应的旋转矩阵为 R
    则: g_robot = R^T * g_world = R^T * [0, 0, -1]

    为了避免构造完整旋转矩阵，我们直接用四元数公式计算

    【四元数到旋转矩阵的公式】
    R = | 1-2(qy²+qz²)   2(qxqy-qzqw)   2(qxqz+qyqw) |
        | 2(qxqy+qzqw)   1-2(qx²+qz²)   2(qyqz-qxqw) |
        | 2(qxqz-qyqw)   2(qyqz+qxqw)   1-2(qx²+qy²) |

    由于 g_world = [0, 0, -1]，我们只需要 R^T 的第三列取负:
    g_robot = -[R[0,2], R[1,2], R[2,2]]^T
            = -[2(qxqz+qyqw), 2(qyqz-qxqw), 1-2(qx²+qy²)]^T

    但实际代码使用了稍微不同的公式（可能是坐标系约定不同）:
    g[0] = 2*(-qz*qx + qw*qy)
    g[1] = -2*(qz*qy + qw*qx)
    g[2] = 1 - 2*(qw² + qz²)

    Args:
        quaternion: 四元数 [w, x, y, z] (注意顺序！Unitree 使用 wxyz 格式)

    Returns:
        gravity_orientation: 重力方向向量 [gx, gy, gz] (3维)
                           当机器人水平站立时，约等于 [0, 0, -1]
                           当机器人前倾时，gx > 0
                           当机器人左倾时，gy > 0
    """
    # 解包四元数 (wxyz 格式)
    qw = quaternion[0]
    qx = quaternion[1]
    qy = quaternion[2]
    qz = quaternion[3]

    gravity_orientation = np.zeros(3)

    # 计算重力在机器人坐标系中的方向
    # 这些公式是从四元数旋转公式推导而来
    # 具体推导请参考四元数旋转矩阵
    gravity_orientation[0] = 2 * (-qz * qx + qw * qy)   # 前后倾斜分量
    gravity_orientation[1] = -2 * (qz * qy + qw * qx)   # 左右倾斜分量
    gravity_orientation[2] = 1 - 2 * (qw * qw + qz * qz)  # 垂直分量

    return gravity_orientation


def transform_imu_data(waist_yaw, waist_yaw_omega, imu_quat, imu_omega):
    """
    IMU 坐标变换 (仅当 IMU 安装在躯干时使用)

    【背景】
    - G1 的 IMU 安装在骨盆 (pelvis)，直接使用 IMU 数据即可
    - H1 的 IMU 安装在躯干 (torso)，需要考虑腰部偏航角的影响

    【问题】
    当 IMU 在躯干时，IMU 测量的是躯干的姿态
    但策略需要的是骨盆的姿态（因为腿是连接在骨盆上的）

    骨盆和躯干之间有一个腰部偏航关节
    设腰部偏航角为 θ，则:
        R_pelvis = R_torso * R_waist^T

    其中 R_waist 是绕 z 轴旋转 θ 角的旋转矩阵

    【角速度变换】
    ω_pelvis = R_waist * ω_torso - [0, 0, ω_waist]

    其中 ω_waist 是腰部偏航角速度

    Args:
        waist_yaw: 腰部偏航角 (rad)
        waist_yaw_omega: 腰部偏航角速度 (rad/s)
        imu_quat: IMU 四元数 [w, x, y, z]
        imu_omega: IMU 角速度 [wx, wy, wz]

    Returns:
        pelvis_quat: 骨盆姿态四元数 [w, x, y, z]
        pelvis_omega: 骨盆角速度 [wx, wy, wz]
    """
    # 腰部偏航的旋转矩阵 (绕 z 轴)
    RzWaist = R.from_euler("z", waist_yaw).as_matrix()

    # 躯干姿态旋转矩阵
    # 注意: scipy 使用 xyzw 格式，而 Unitree 使用 wxyz
    # 所以需要重新排列: [w,x,y,z] → [x,y,z,w]
    R_torso = R.from_quat([imu_quat[1], imu_quat[2], imu_quat[3], imu_quat[0]]).as_matrix()

    # 骨盆姿态: R_pelvis = R_torso * R_waist^T
    R_pelvis = np.dot(R_torso, RzWaist.T)

    # 骨盆角速度: ω_pelvis = R_waist * ω_torso - [0, 0, ω_waist]
    # 变换角速度到骨盆坐标系，并减去腰部旋转的贡献
    w = np.dot(RzWaist, imu_omega[0]) - np.array([0, 0, waist_yaw_omega])

    # 将骨盆旋转矩阵转回四元数
    # scipy 返回 xyzw，需要转回 wxyz: [x,y,z,w] → [w,x,y,z]
    pelvis_quat = R.from_matrix(R_pelvis).as_quat()[[3, 0, 1, 2]]

    return pelvis_quat, w
