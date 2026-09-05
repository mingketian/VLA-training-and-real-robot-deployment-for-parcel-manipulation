#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
ROS2 Humble 机器人通信脚本
功能：
1. 订阅 /robot_state 话题获取机器人状态
2. 循环调用 VLA 模型推理服务（state -> action）
3. 发布推理得到的 action 到 /robot_action 话题
"""

import sys

sys.path.append('/home/siasun/hmx/Isaac-GR00T/gr00t/policy/ros2_eval/src/robot_vla_agent/robot_vla_agent/sia_api/')
sys.path.append('/home/siasun/hmx/Isaac-GR00T/gr00t/policy/ros2_eval/src/robot_vla_agent/robot_vla_agent/sia_api/ducocobotdrapi/DucoCobotAPI_py/gen_py')
sys.path.append('/home/siasun/hmx/Isaac-GR00T/gr00t/policy/ros2_eval/src/robot_vla_agent/robot_vla_agent/sia_api/ducocobotdrapi/DucoCobotAPI_py/lib')
from process_hand_rad import other_finger_list,thumb_cebai_list,thumb_wanqu_list
from gr00t.policy.server_client import PolicyClient
import rclpy
from rclpy.node import Node
from rclpy.executors import MultiThreadedExecutor
import threading
import time
import pyrealsense2 as rs
import numpy as np
import cv2

# arm corr
# from gr00t.policy.ros2_eval.src.robot_vla_agent.robot_vla_agent.sia_api.robot_vla_agent.DucoCobotAPI_py.DucoCobot import DucoCobot
# from DucoCobot import DucoCobot
from ducocobotdrapi.DucoCobotAPI_py.DucoCobot import DucoCobot
ip = '192.168.1.236'
port_list = [7003,7004]

duco_cobot_left = DucoCobot(ip, 7003)
duco_cobot_right = DucoCobot(ip, 7004)

# Connect!
rlt_left = duco_cobot_left.open()
print("open:", rlt_left)
rlt_right = duco_cobot_right.open()
print("open:", rlt_right)

rlt_left = duco_cobot_left.power_on(True)
print("power_on:", rlt_left)
rlt_left = duco_cobot_left.enable(True)
print("enable:", rlt_left)

rlt_right = duco_cobot_right.power_on(True)
print("power_on:", rlt_right)
rlt_right = duco_cobot_right.enable(True)
print("enable:", rlt_right)
left_arm_state = duco_cobot_left.get_actual_joints_position()
# right_arm_state = duco_cobot_right.get_actual_joints_position()
print('left arm:', left_arm_state)

# print('right arm:', right_arm_state)
# left_arm_state = [0.5351568630122756, 1.03466192718588, -0.6422054308941938, 0.7051923952070638, 1.9991267004434121, 0.5696145710883229, 0.13401027981184365]
# duco_cobot_left.servoj(left_arm_state, 1, 10, True)

# ====================== 请根据你的实际消息类型修改 ======================
# 替换为你的机器人状态 消息类型/路径
import math

from duco_msg.msg import CmdSet as hand_set_msg
from duco_msg.msg import DataAct as hand_get_msg

from waist_interface.msg import WaistCtl as waist_set_msg
from waist_interface.msg import WaistSts as waist_get_msg

# 替换为你的机器人动作 消息类型/路径
from std_msgs.msg import String  # 默认示例类型，务必修改！
# ======================================================================
from rclpy.qos import QoSProfile, QoSReliabilityPolicy, QoSDurabilityPolicy

# 定义兼容的 QoS（关键！）
qos_profile = QoSProfile(
    reliability=QoSReliabilityPolicy.BEST_EFFORT,
    durability=QoSDurabilityPolicy.VOLATILE,
    depth=10
)

class RobotVLAController(Node):
    def __init__(self):
        # 节点名称
        super().__init__('robot_vla_inference_node')
        # save first state
        self.cur_state_left_hand = None
        self.cur_state_right_hand = None
        self.cur_state_waist = None

        # 初始化变量（线程安全存储最新状态）
        self.latest_robot_state = None
        self.state_lock_left_hand = threading.Lock()
        self.state_lock_right_hand = threading.Lock()
        self.state_lock_waist = threading.Lock()

        # ====================== 1. 订阅机器人状态话题 ======================
        self.left_hand_state_subscriber = self.create_subscription(
            hand_get_msg,                # 消息类型（必须修改）  # TODO
            '/left_data_act',        # 状态话题名称
            self.state_callback_left_hand_get,   # 回调函数
            # 10,                     # 队列长度
            qos_profile
        )
        self.right_hand_state_subscriber = self.create_subscription(
            hand_get_msg,                # 消息类型（必须修改）  # TODO
            '/right_data_act',        # 状态话题名称
            self.state_callback_right_hand_get,   # 回调函数
            # 10,                     # 队列长度
            qos_profile
        )
        self.waist_state_subscriber = self.create_subscription(
            waist_get_msg,                # 消息类型（必须修改）  # TODO
            '/waist_sts',        # 状态话题名称
            self.state_callback_waist_get,   # 回调函数
            1                     # 队列长度
        )        
        # ====================== 2. 创建动作发布者 ======================
        self.left_hand_action_publisher = self.create_publisher(
            hand_set_msg,                # 消息类型（必须修改）  # TODO
            '/left_cmd_set',       # 动作话题名称
            1
        )
        self.right_hand_action_publisher = self.create_publisher(
            hand_set_msg,                # 消息类型（必须修改）  # TODO
            '/right_cmd_set',       # 动作话题名称
            1
        )
        self.waist_action_publisher = self.create_publisher(
            waist_set_msg,                # 消息类型（必须修改）  # TODO
            '/waist_ctl',       # 动作话题名称
            1
        )          
        # ====================== 3. 启动独立推理线程 ======================
        # self.inference_running = True
        # self.inference_thread = threading.Thread(
        #     target=self.vla_inference_loop,
        #     daemon=False
        # )
        # self.inference_thread.start()
        
        self.get_logger().info("✅ ROS2 VLA 机器人控制节点启动完成")
        self.get_logger().info("📥 订阅话题: /robot_state")
        self.get_logger().info("📤 发布话题: /robot_action")
        self.get_logger().info("🧠 正在运行 VLA 模型推理循环...")
        self.left_hand_state_flag = False
        self.right_hand_state_flag = False
        self.waist_state_flag = False


    # ====================== 状态订阅回调函数 ======================
    def state_callback_left_hand_get(self, msg):
        """接收机器人最新状态"""
        with self.state_lock_left_hand:
            self.cur_state_left_hand = msg.curposact  # 根据你的消息结构修改获取方式
        # self.get_logger().debug(f"收到机器人状态: {self.latest_robot_state}")
        self.left_hand_state_flag = True
        # print('right hand get:',self.cur_state_left_hand)
    
    def state_callback_right_hand_get(self, msg):
        """接收机器人最新状态"""
        with self.state_lock_right_hand:
            self.cur_state_right_hand = msg.curposact  # 根据你的消息结构修改获取方式
        # self.get_logger().debug(f"收到机器人状态: {self.latest_robot_state}")
        self.right_hand_state_flag = True
        # print('left hand get:',self.cur_state_right_hand)

    def state_callback_waist_get(self, msg):
        """接收机器人最新状态"""
        with self.state_lock_waist:
            self.cur_state_waist = msg.act_ang  # 根据你的消息结构修改获取方式
        # self.get_logger().debug(f"收到机器人状态: {self.latest_robot_state}")
        self.waist_state_flag = True
        # print('waist get:', self.cur_state_waist)

slow_flag = False

def save_image(image, save_path="/home/siasun/hmx/Isaac-GR00T/camera_image.jpg"):
    """
    保存图像到本地
    :param image: 图像 numpy 数组
    :param save_path: 保存路径 + 文件名
    """
    cv2.imwrite(save_path, image)
    print(f"✅ 图像已保存：{save_path}")


def get_rgb_image(pipline_name):
    """
    单次调用：获取一帧 RGB 图像数据
    返回：numpy数组 (height, width, 3) BGR格式
    """
    # 配置
    # pipeline = rs.pipeline()
    # config = rs.config()
    # config.enable_device(camera_num)
    # config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)

    # 启动 → 取帧 → 停止
    # pipline_name.start(config)
    frames = pipline_name.wait_for_frames()
    color_frame = frames.get_color_frame()
    # pipeline.stop()
    res = np.asanyarray(color_frame.get_data())
    
    # 返回图像数据（这就是你要的 RGB 数据）
    return res

def transform_hand_idx2rad(hand_idx_list):
    # other_finger_list,thumb_cebai_list,thumb_wanqu_list
    # thumb zuihou cebai !!
    # four finger [170,90]
    # thump mcp [130,170]
    # thump cebai [165,85]

    # tmp_list = [0,0,0,0,0,0]
    # tmp_list[0] = 170-other_finger_list[hand_idx_list[0]]
    # tmp_list[1] = 170-other_finger_list[hand_idx_list[1]]
    # tmp_list[2] = 170-other_finger_list[hand_idx_list[2]]
    # tmp_list[3] = 170-other_finger_list[hand_idx_list[3]]
    # tmp_list[4] = thumb_wanqu_list[hand_idx_list[4]]-130
    # tmp_list[5] = 165-thumb_cebai_list[hand_idx_list[5]]
    # tmp_list = [math.radians(x) for x in tmp_list]

    tmp_list = [hand_idx_list]
    return tmp_list

import os
from pathlib import Path
global_infer_cnt = 0
cur_test_num = len(os.listdir('/home/siasun/hmx/Isaac-GR00T/right_image'))

def get_all_state(ros2_node,left_pipeline,top_pipeline,head_pipeline):
    global global_infer_cnt,cur_test_num

    node = ros2_node
    # get image
    camera_num_dict = {
    'left_hand_camera':'315122270876',
    'right_hand_camera':'315122271297',
    'head_camera':'335622070672',
    'top_camera':'335522071338'
    }
    
    # left_hand_camera_data = get_rgb_image(camera_num_dict['left_hand_camera'])
    # head_camera_data = get_rgb_image(camera_num_dict['head_camera'])
    # top_camera_data = get_rgb_image(camera_num_dict['top_camera'])
    left_hand_camera_data = get_rgb_image(left_pipeline)
    head_camera_data = get_rgb_image(head_pipeline)
    top_camera_data = get_rgb_image(top_pipeline)
    save_image(left_hand_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/left_image.jpg")
    save_image(head_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/head_image.jpg")
    save_image(top_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/top_image.jpg")
    tmp_path = Path(f'/home/siasun/hmx/Isaac-GR00T/right_image/{cur_test_num}')
    tmp_path.mkdir(exist_ok=True)
    # save_image(left_hand_camera_data, save_path=f"/home/siasun/hmx/Isaac-GR00T/right_image/{cur_test_num}/{global_infer_cnt}.jpg")
    save_image(left_hand_camera_data, save_path=f"/home/siasun/hmx/Isaac-GR00T/right_image/{cur_test_num}/{global_infer_cnt}_right.jpg")
    save_image(top_camera_data, save_path=f"/home/siasun/hmx/Isaac-GR00T/right_image/{cur_test_num}/{global_infer_cnt}_top.jpg")

    global_infer_cnt += 1
    # get hand state and waist state
    # while rclpy.ok():
    st = time.time()
    while not (node.left_hand_state_flag and node.right_hand_state_flag):
        # rclpy.spin_once(node,timeout_sec=0.1)
        # rclpy.spin_once(node,timeout_sec=0.1)
        # rclpy.spin_once(node,timeout_sec=0.1)

        rclpy.spin_once(node)
        rclpy.spin_once(node)
        rclpy.spin_once(node)
    end = time.time()
    print('get all state use time:', end - st)
    node.left_hand_state_flag = False
    node.right_hand_state_flag = False
    node.waist_state_flag = False
    with node.state_lock_left_hand:
        cur_left_hand_state = node.cur_state_left_hand[3]
    with node.state_lock_right_hand:
        cur_right_hand_state = node.cur_state_right_hand[3]

    # transform idx to rad
    cur_left_hand_state = np.array(transform_hand_idx2rad(cur_left_hand_state))
    cur_right_hand_state = np.array(transform_hand_idx2rad(cur_right_hand_state))
    global duco_cobot_left,duco_cobot_right
    # get arm state
    # left_arm_state = np.array(duco_cobot_left.get_actual_joints_position())
    # right_arm_state = np.array(duco_cobot_right.get_actual_joints_position())
    # 更改为获得末端位姿
    # left_arm_state = np.array(duco_cobot_left.get_tcp_pose())
    # right_arm_state = np.array(duco_cobot_right.get_tcp_pose())
    left_arm_state = np.array(duco_cobot_left.get_tcp_pose_coord("",""))
    right_arm_state = np.array(duco_cobot_right.get_tcp_pose_coord("",""))

    
    print('left arm state:', left_arm_state)
    cur_obs = {
    "video":{
        "ego_view":np.expand_dims(np.expand_dims(top_camera_data, axis=0),axis=1),
        # "head_view":np.expand_dims(np.expand_dims(head_camera_data, axis=0),axis=1),
        # "left_view":np.expand_dims(np.expand_dims(left_hand_camera_data, axis=0),axis=1),
        "right_view":np.expand_dims(np.expand_dims(left_hand_camera_data, axis=0),axis=1),

    },
    "state":{
        "left_arm": np.expand_dims(np.expand_dims(left_arm_state,axis=0),axis=1).astype(np.float32),
        "left_hand": np.expand_dims(np.expand_dims(cur_left_hand_state,axis=0),axis=1).astype(np.float32),
        "right_arm": np.expand_dims(np.expand_dims(right_arm_state,axis=0),axis=1).astype(np.float32),
        "right_hand": np.expand_dims(np.expand_dims(cur_right_hand_state,axis=0),axis=1).astype(np.float32),

    },
    "language":{
        # "annotation.human.task_description":[["Use your right hand to grab a bag from the tabletop."]],
        "annotation.human.task_description":[["Pick up the plastic bag from the tabletop one by one."]],

        # "annotation.human.task_description":[["Use your left hand to pick up the white bag from the desk in front of you and place it on the desk to your left. Make sure not to clench your hand empty-handedly; confirm that you have grasped the bag before picking it up."]],

    }
    }
    # print(cur_obs['video']['ego_view'].shape)
    # print(cur_obs['video']['head_view'].shape)
    # print(cur_obs['video']['left_view'].shape)
    # print(cur_obs['state']['left_arm'].shape)
    # print(cur_obs['state']['right_arm'].shape)
    # print(cur_obs['state']['left_hand'].shape)
    # print(cur_obs['state']['right_hand'].shape)
    # print(cur_obs['state']['waist'].shape)
    return cur_obs

def get_action(cur_state,use_policy):
    # use gr00t client
    print('get action!!')
    action, info = use_policy.get_action(cur_state)
    print('get action finished !!')

    return action,info

def arm_safe_detect(input_rad_list):
    safe_list = [[-173,173],[-88,88],[-173,173],[2,118],[-173,173],[-58,58],[-58,58]]
    tmp_list = []
    for idx in range(7):
        if input_rad_list[idx] < math.radians(safe_list[idx][0]):
            print(f'joint {idx}, low warning!!!')
            # input_rad_list[idx] = math.radians(safe_list[idx][0])
            tmp_list.append(math.radians(safe_list[idx][0]))
        elif input_rad_list[idx] > math.radians(safe_list[idx][1]):
            print(f'joint {idx}, high warning!!!')
            # input_rad_list[idx] = math.radians(safe_list[idx][1])
            tmp_list.append(math.radians(safe_list[idx][1]))
        else:
            tmp_list.append(input_rad_list[idx])

    return tmp_list

def transform_rad2idx_right(input_hand_rad):
    input_hand_rad = [math.degrees(x) for x in input_hand_rad]
    print('!!!! tgt hand degrees:', input_hand_rad)

    if input_hand_rad[0] > 25:
        input_hand_rad = [80,80,80,80,35,60]
    else:
        input_hand_rad = [0,0,0,0,0,60]

    print('!!!!! right hand degrees:', input_hand_rad)
    yingshe_list = [[0,81],[0,81],[0,81],[0,81],[0,36],[0,63]]
    # four finger [170,90]
    # thump mcp [130,170]
    # thump cebai [165,85]
    tmp_list = []
    for idx in range(4):
        if input_hand_rad[idx] > 80:
            input_hand_rad[idx] = 80
        if input_hand_rad[idx] < 0:
            input_hand_rad[idx] = 0
        tgt_val = round(170-input_hand_rad[idx],2)
        diffs = [abs(x - tgt_val) for x in other_finger_list]
        # 找到最小差值的索引
        idx = diffs.index(min(diffs))
        tmp_res = idx
        tmp_list.append(tmp_res)
    
    # for idx in range(4):
    #     if input_hand_rad[2] > 15:
    #         tmp_list.append(0)
    #     else:
    #         tmp_list.append(800)

    # if input_hand_rad[2] > 15:
    #     tmp_list.append(0)
    # else:
    #     tmp_list.append(800)

    if input_hand_rad[4] > 40:
        input_hand_rad[4] = 40
    if input_hand_rad[4] < 0:
        input_hand_rad[4] = 0
    tgt_val = round(130+input_hand_rad[4],2)
    diffs = [abs(x - tgt_val) for x in thumb_wanqu_list]
    idx = diffs.index(min(diffs))
    tmp_res = idx
    tmp_list.append(tmp_res) 


    if input_hand_rad[5] > 80:
        input_hand_rad[5] = 80
    if input_hand_rad[5] < 0:
        input_hand_rad[5] = 0
    tgt_val = round(165-input_hand_rad[5],2)
    diffs = [abs(x - tgt_val) for x in thumb_cebai_list]
    idx = diffs.index(min(diffs))
    tmp_res = idx
    tmp_list.append(tmp_res) 
    # other_finger_list,thumb_cebai_list,thumb_wanqu_list
    return [int(x) for x in tmp_list]


def transform_rad2idx_left(input_hand_rad):
    
    input_hand_rad = [math.degrees(x) for x in input_hand_rad]
    if input_hand_rad[0] > 10:
        input_hand_rad = [75,75,75,75,30,60]
    else:
        input_hand_rad = [0,0,0,0,0,0]
    # print('!!!!! hand degrees:', input_hand_rad)
    yingshe_list = [[0,81],[0,81],[0,81],[0,81],[0,36],[0,63]]
    # four finger [170,90]
    # thump mcp [130,170]
    # thump cebai [165,85]
    tmp_list = []
    for idx in range(4):
        if input_hand_rad[idx] > 80:
            input_hand_rad[idx] = 80
        if input_hand_rad[idx] < 0:
            input_hand_rad[idx] = 0
        tgt_val = round(170-input_hand_rad[idx],2)
        diffs = [abs(x - tgt_val) for x in other_finger_list]
        # 找到最小差值的索引
        idx = diffs.index(min(diffs))
        tmp_res = idx
        tmp_list.append(tmp_res)
    
    # for idx in range(4):
    #     if input_hand_rad[2] > 15:
    #         tmp_list.append(0)
    #     else:
    #         tmp_list.append(800)

    # if input_hand_rad[2] > 15:
    # if input_hand_rad[2] > 15:

    #     tmp_list.append(0)
    # else:
    #     tmp_list.append(1000)

    if input_hand_rad[4] > 40:
        input_hand_rad[4] = 40
    if input_hand_rad[4] < 0:
        input_hand_rad[4] = 0
    tgt_val = round(130+input_hand_rad[4],2)
    diffs = [abs(x - tgt_val) for x in thumb_wanqu_list]
    idx = diffs.index(min(diffs))
    tmp_res = idx
    tmp_list.append(tmp_res) 


    if input_hand_rad[5] > 80:
        input_hand_rad[5] = 80
    if input_hand_rad[5] < 0:
        input_hand_rad[5] = 0
    tgt_val = round(165-input_hand_rad[5],2)
    diffs = [abs(x - tgt_val) for x in thumb_cebai_list]
    idx = diffs.index(min(diffs))
    tmp_res = idx
    tmp_list.append(tmp_res) 
    # other_finger_list,thumb_cebai_list,thumb_wanqu_list
    return [int(x) for x in tmp_list]

from scipy.signal import savgol_filter
from scipy.interpolate import interp1d
def smooth_joint_angles(angles_array, method='savgol'):
    """
    对(16,7)的关节角度数组逐列平滑，返回同形状的平滑数组
    :param angles_array: 输入数组，shape=(16,7)
    :param method: 平滑方法，可选 'savgol'（推荐）、'moving_avg'
    :return: 平滑后的数组，shape=(16,7)
    """
    smoothed_array = np.zeros_like(angles_array)  # 初始化同形状数组
    
    # 遍历每一列（每个关节角度）
    for col in range(angles_array.shape[1]):
        joint_data = angles_array[:, col]  # 取出当前关节的16个数据点
        
        if method == 'savgol':
            # Savitzky-Golay滤波（适配16个点：窗口5，2阶多项式）
            smoothed = savgol_filter(joint_data, window_length=9, polyorder=2)
            # smoothed = savgol_filter(joint_data, window_length=9, polyorder=2)  # 0413 right
            # smoothed = savgol_filter(joint_data, window_length=5, polyorder=2)  # 0413 right
            
            # smoothed = savgol_filter(joint_data, window_length=25, polyorder=2)  # 0413 right
        elif method == 'moving_avg':
            # 移动平均滤波（窗口3，边缘填充避免长度缩短）
            padded = np.pad(joint_data, (1,1), mode='edge')  # 边缘填充1个点
            smoothed = np.convolve(padded, np.ones(3)/3, mode='valid')
        else:
            raise ValueError("method可选 'savgol' 或 'moving_avg'")
        
        smoothed_array[:, col] = smoothed  # 将平滑后的数据放回对应列
    
    return smoothed_array


def publish_action(node, cur_action, cur_cmd_cnt):
    global duco_cobot_left,duco_cobot_right

    # publish hand action
    # /left_cmd_set duco_msg/msg/CmdSet "{run: true, posset: [1000, 1000, 1000, 1000, 1000, 1000]}"
    left_hand_action = cur_action['left_hand']
    right_hand_action = cur_action['right_hand']
    # left_hand_action = cur_action['right_hand']
    # right_hand_action = cur_action['left_hand']
    cur_left_msg = hand_set_msg()
    cur_right_msg = hand_set_msg()
    # publish waist action
 
    # publish arm action
    left_arm_action = cur_action['left_arm']
    right_arm_action = cur_action['right_arm']
    cmd_cnt = cur_cmd_cnt
    for step in range(0,50,1):
    # for step in range(left_arm_action.shape[0]):
    # for step in [31]:

    # for step in range(0,25):
    # for step in [0,10,20,30,40]:

        single_left_arm_action = left_arm_action[step,:].tolist()


        # single_left_arm_action = arm_safe_detect(single_left_arm_action)  # TODO: 更改为笛卡尔坐标系，安全值需要通过示教器进行更改
        single_right_arm_action = right_arm_action[step,:].tolist()
        # single_right_arm_action = arm_safe_detect(single_right_arm_action)

        single_left_hand_action = left_hand_action[step,:].tolist()
        single_right_hand_action = right_hand_action[step,:].tolist()
        # print(f'Are you sure to run the step?left_arm:{single_left_hand_action} right_hand:{single_right_hand_action}')

        # print('left position:', single_left_arm_action, [math.degrees(x) for x in single_left_arm_action[-3:]])
        # print('right position:', single_right_arm_action,[math.degrees(x) for x in single_right_arm_action[-3:]])
        # print('left position:', single_left_arm_action)
        # print('cur value left pos:', duco_cobot_left.get_tcp_pose())
        print('##########')
        print(f'right position: {step}', ["{:.3f}".format(x) for x in single_right_arm_action[:3]],["{:.3f}".format(math.degrees(x)) for x in single_right_arm_action[3:]])
        print(f'cur value right pos: {step}', ["{:.3f}".format(x) for x in duco_cobot_right.get_tcp_pose_coord("","")[:3]],["{:.3f}".format(math.degrees(x)) for x in duco_cobot_right.get_tcp_pose_coord("","")[3:]])
        # input('single run!')
        single_left_hand_action = transform_rad2idx_left(single_left_hand_action)
        single_right_hand_action = transform_rad2idx_right(single_right_hand_action)

        

        # print(f'Are you sure to run the step?left_arm:{single_left_arm_action},right_arm:{single_right_arm_action},waist:{single_waist_action},left_hand:{single_left_hand_action}')
        # print(f'Are you sure to run the step?left_arm:{single_left_arm_action}  {single_waist_action}')


        
        cur_left_msg.run = True
        # print(type(single_left_hand_action), type(single_left_hand_action[0]), single_left_hand_action)

        cur_left_msg.posset = single_left_hand_action
        # cur_left_msg.posset = [1000,1000,1000,1000,1000,1000]

        cur_right_msg.run = True
        cur_right_msg.posset = single_right_hand_action

        
        cmd_cnt += 1
        # duco_cobot_left.servoj(single_left_arm_action, 1, 10, False)
        # duco_cobot_right.servoj(single_right_arm_action, 1, 10, False)
        # duco_cobot_left.movej_pose(single_left_arm_action, 1, 1, 0, "", "", "", True)
        # duco_cobot_right.movej_pose(single_right_arm_action, 1, 1, 0, "", "", "", True)

        
        # duco_cobot_left.movel(single_left_arm_action, 1, 1, 0, [], "", "", True, None)
        # duco_cobot_right.movel(single_right_arm_action, 1, 1, 0, [], "", "", True, None)
        # duco_cobot_left.servoj_pose(single_left_arm_action, 1, 1, "", "", "", False)  # 更改为基于末端位姿的servo
        # duco_cobot_right.servoj_pose(single_right_arm_action, 1, 1, "", "", "", False)  # 更改为基于末端位姿的servo
        # time.sleep(0.1)
        # 0624
        duco_cobot_left.servoj_pose(single_left_arm_action, 1, 10, "", "", "", False)
        duco_cobot_right.servoj_pose(single_right_arm_action, 1, 10, "", "", "", False)
        # time.sleep(0.05)

        node.left_hand_action_publisher.publish(cur_left_msg)
        node.right_hand_action_publisher.publish(cur_right_msg)
        cur_right_arm_state = duco_cobot_right.get_actual_joints_position()
        with open("/home/siasun/hmx/Isaac-GR00T/right_arm_action_data.txt", "a", encoding="utf-8") as f:
            f.write(','.join([str(x) for x in single_right_arm_action]) + ',' + ','.join([str(x) for x in cur_right_arm_state]) + '\n')
        # print('!!!! cur step joint state:',duco_cobot_left.get_actual_joints_position())
        # time.sleep(0.05)

    return cmd_cnt




def main(args=None):

    camera_num_dict = {
    'left_hand_camera':'315122270876',
    'right_hand_camera':'315122271297',
    'head_camera':'335622070672',
    'top_camera':'335522071338'
    }
    left_pipeline = rs.pipeline()
    left_config = rs.config()
    # left_config.disable_all_streams()  
    left_config.enable_device('315122271297')
    # left_config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)
    left_config.enable_stream(rs.stream.color, 424, 240, rs.format.rgb8, 30)

    left_pipeline.start(left_config)
    for _ in range(10):
        left_pipeline.wait_for_frames()
    top_pipeline = rs.pipeline()
    top_config = rs.config()
    # top_config.disable_all_streams()  
    top_config.enable_device('335522071338')
    # top_config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)
    top_config.enable_stream(rs.stream.color, 424, 240, rs.format.rgb8, 30)

    top_pipeline.start(top_config)
    for _ in range(10):
        top_pipeline.wait_for_frames()

    head_pipeline = rs.pipeline()
    head_config = rs.config()
    # head_config.disable_all_streams()  
    head_config.enable_device('052622074745')
    # head_config.enable_stream(rs.stream.color, 424, 240, rs.format.bgr8, 30)
    head_config.enable_stream(rs.stream.color, 424, 240, rs.format.rgb8, 30)

    head_pipeline.start(head_config)

    # policy = PolicyClient(host="localhost", port=5555)
    policy = PolicyClient(host="192.168.0.87", port=5555)
    # policy = PolicyClient(host="192.168.0.101", port=5555)
    # policy = PolicyClient(host="192.168.0.237", port=5555)



    rclpy.init(args=args)
    node = RobotVLAController()
    cmd_cnt = 0
    duco_cobot_right.stop(True)
    # rlt = duco_cobot_left.movej2([0.939,0.516,-0.6,1.86,1.69,0.22,0.11], 5, 1, 0, True,None)
    rlt = duco_cobot_left.movej2([0.57,0.753,-0.56,1.397,1.77,-0.02,0.01], 5, 1, 0, True,None)
    print('run here')

    # rlt = duco_cobot_left.movej2([0.3077398,0.70322620,-0.64659166,1.07602027,1.88740976,-0.23704361,0.10826301], 5, 1, 0, True,None)

    # rlt = duco_cobot_right.movej2([-0.31309743,0.92588078,0.41616773,0.92533416,-1.97647492,-0.21269031,-0.03983026], 5, 1, 0, True,None)

    # rlt = duco_cobot_right.movej2([-0.493,0.8,0.45,1.367,-1.862,0.046,-0.07], 5, 1, 0, True,None)
    # rlt = duco_cobot_right.movej2([-0.57,0.8,0.45,1.0,-1.862,0.046,-0.07], 5, 1, 0, True,None)
    
    
    # rlt = duco_cobot_right.movej2([-0.31309743,0.92588078,0.41616773,1.0,-1.97647492,0.0,-0.03983026], 5, 1, 0, True,None)
    rlt = duco_cobot_right.movej2([-0.52,0.87,0.43,1.335,-1.896,-0.07,-0.07], 5, 1, 0, True,None)

    # 测试那种方式运动到目标位姿是正确的
    # cur_pos = duco_cobot_right.get_tcp_pose()
    # cur_pos = duco_cobot_right.get_tcp_pose_coord("","")
    # print('cur', cur_pos)
    # rlt = duco_cobot_right.movel([-0.429,0.152,0.077,-1.23,0.59,2.79], 1, 1, 0, [], "", "", True, None)
    # duco_cobot_right.movej_pose2([-0.429,0.152,0.077,-1.23,0.59,2.79], 1, 1, 0, "", "", "", True)
    # cur_pos[1] = cur_pos[1] - 0.01
    # tgt_pos = cur_pos
    # print('tgt', tgt_pos)
    # input('make sure?')
    # duco_cobot_right.movel(tgt_pos, 1, 1, 0, "", "", "", True)
    # duco_cobot_right.servoj_pose(tgt_pos, 1, 10, "", "", "", True)

    # cur_joint_list = duco_cobot_right.get_actual_joints_position()
    # print('cur joint:', cur_joint_list)
    # cur_eef = duco_cobot_right.cal_fkine(cur_joint_list, [0.0,0.0,0.0,0.0,0.0,0.0], [])
    # print('cur eef:', cur_eef)
    
    # duco_cobot_right.movel(cur_eef, 1, 1, 0, [], "", "", True, None)
    # input('stop here')
    print('movej pose finish')
    # ['-0.429', '0.152', '0.077'] ['-71.275', '34.977', '160.311']
    

    # for _ in range(30):
    #     camera_num_dict = {
    #     'left_hand_camera':'315122270876',
    #     'right_hand_camera':'315122271297',
    #     'head_camera':'335622070672',
    #     'top_camera':'335522071338'
    #     }
    #     # left_hand_camera_data = get_rgb_image(camera_num_dict['left_hand_camera'])
    #     # head_camera_data = get_rgb_image(camera_num_dict['head_camera'])
    #     # top_camera_data = get_rgb_image(camera_num_dict['top_camera'])
    #     left_hand_camera_data = get_rgb_image(left_pipeline)
    #     head_camera_data = get_rgb_image(head_pipeline)
    #     top_camera_data = get_rgb_image(top_pipeline)
    #     save_image(left_hand_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/left_image.jpg")
    #     save_image(head_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/head_image.jpg")
    #     save_image(top_camera_data, save_path="/home/siasun/hmx/Isaac-GR00T/top_image.jpg")
    
    
    try:
        while rclpy.ok():
            # break
            # st = time.time()
            # while not (node.left_hand_state_flag and node.right_hand_state_flag and node.waist_state_flag):
            #     rclpy.spin_once(node)
            #     rclpy.spin_once(node)
            #     rclpy.spin_once(node)
            # end = time.time()
            # print('get all state use time:', end - st)
            # node.left_hand_state_flag = False
            # node.right_hand_state_flag = False
            # node.waist_state_flag = False
            

            cur_obs = get_all_state(node,left_pipeline,top_pipeline,head_pipeline)
            # print(cur_obs)
            cur_action, info = get_action(cur_obs, policy)
            for k,v in cur_action.items():
                cur_action[k] = np.squeeze(v,axis=0)
                print(k, v.shape)
            # input('stop !!!!!')
            # step1: sample


            # for k,v in cur_action.items():
            #     if 'waist' in k or 'arm' in k:
            #         cur_action[k] = cur_action[k][::5, :]
            #         cur_action[k] = smooth_joint_angles(cur_action[k])
            #     elif 'hand' in k:
            #         cur_action[k] = cur_action[k][::5, :]
            #     print(k,v.shape)

            # for k,v in cur_action.items():
            #     if 'waist' in k or 'arm' in k:
            #         cur_action[k] = smooth_joint_angles(cur_action[k])
            #     print(k,v.shape)
            # def publish_action(node, cur_action, cur_cmd_cnt):

            input('continue ? ')
            cmd_cnt = publish_action(node, cur_action, cmd_cnt)
            # change_flag = input('stop !!!!!  change slow flag')
            # if change_flag == 'y':
            #     slow_flag = True
            # time.sleep(0.1)
            
    finally:
        # node.stop_inference()
        node.destroy_node()
        rclpy.shutdown()


if __name__ == '__main__':
    main()
