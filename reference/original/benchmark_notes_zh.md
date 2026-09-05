# RTX 4090 推理 VLA 模型评估指标

显存就是 GPU 上的内存（VRAM）
模型推理时，显存主要被这几类东西占用：
1. 模型权重
2. 输入图像 tensor
3. 中间激活 activation
4. attention cache / KV cache
5. action 输出 tensor
6. CUDA / PyTorch / flash-attn 临时工作区

VLA 模型的核心组成
多帧图像 + 语言指令 + 机器人状态
动作序列 action chunk
1. ViT 视觉编码器
输入：机器人摄像头图像
输出：图像特征
2. LLM 基座
理解语言指令
融合视觉特征
做任务推理
3. Action 动作预测头
把多模态特征变成机器人 action
如果 action_horizon=8，就是一次输出未来 8 步动作

部署复现跑通
模型：Isaac GR00T-N1.7-3B
Backbone：Cosmos-Reason2-2B
GPU：单张 NVIDIA RTX A6000 48GB
路径：
/home/siasuns2/models/GR00T-N1.7-3B
/home/siasuns2/models/Cosmos-Reason2-2B

运行模式：PyTorch
GPU：CUDA_VISIBLE_DEVICES=1
数据集：demo_data/droid_sample
embodiment-tag：OXE_DROID_RELATIVE_EEF_RELATIVE_JOINT
跑了baseline h=8

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
## 1. 显存占用指标（这个 VLA 模型放到 GPU 上到底占多少显存？不同精度、不同输入帧数、不同图像分辨率下，会不会爆显存？）
1. 基础权重显存

   * FP16/FP8/INT4/INT8/GGUF/AWQ/GPTQ 下整体模型权重占用
   * 拆分单模块显存：ViT 视觉编码器、LLM 基座、Action 动作预测头各自显存开销

结果：
1. FP16/BF16 baseline 推理运行时显存：
- action_horizon=8 时峰值 GPU 显存约 6.48 GB
- 平均 GPU 显存约 2.02 GB
- 结果文件：
  benchmark_results/gpu_n17_baseline_h8_summary.txt
  benchmark_logs/gpu_n17_baseline_h8.csv

2. 模块参数显存拆分：
- Action Head: 1.620B params, FP32 6.0369 GB, FP16/BF16 3.0184 GB
- LLM Backbone: 1.117B params, FP32 4.1594 GB, FP16/BF16 2.0797 GB
- Vision Encoder / ViT: 0.407B params, FP32 1.5160 GB, FP16/BF16 0.7580 GB
- Total: 3.144B params, FP32 11.7124 GB, FP16/BF16 5.8562 GB
- 结果文件：
  benchmark_results/n17_param_memory.txt
  benchmark_results/n17_weight_memory_matrix.csv

3. 不同精度理论权重占用：
- FP32: 11.7124 GB
- FP16/BF16: 5.8562 GB
- FP8: 2.9281 GB
- INT8: 2.9281 GB
- INT4: 1.4640 GB
- GGUF/AWQ/GPTQ Q4 theoretical: 1.4640 GB

4. INT8/INT4 实际加载：
- INT8: 加载成功，model footprint 约 3.53 GB，max allocated 约 4.18 GB
- INT4: 加载成功，model footprint 约 2.36 GB，max allocated 约 3.22 GB
- 结果文件：
  benchmark_results/n17_int8_load_attempt.txt
  benchmark_results/n17_int4_load_attempt.txt
  benchmark_results/n17_int8_memory.txt
  benchmark_results/n17_int4_memory.txt

5. GGUF/AWQ/GPTQ：
- 当前不是完整 GR00T-N1.7 VLA 的直接可运行格式；
- 记录为 Q4 理论权重占用，可作为 LLM-backbone-only 或自定义转换的后续方向；
- 结果文件：
  benchmark_results/n17_quantization_support_matrix.md

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
2. 多帧图像输入显存

   * 单帧 / 多帧堆叠（时序视频输入，机器人连续画面）：1/4/8/16 帧 RGB 图像编码显存占用
   输入帧数越多，显存增长多少？
   推理速度变慢多少？
   会不会 OOM？
   * 图像分辨率影响：224×224、384×384、512×512、720P 输入下编码器峰值显存

结果：
扫描当前帧数和 resize 配置
benchmark_results/n17_frame_resolution_config_scan.txt

做 1/4/8/16 单帧 / 多帧堆叠测试full VLA 推理测试
测试方式：
基于 /home/siasuns2/models/GR00T-N1.7-3B 创建了不同帧数的配置变体：
/home/siasuns2/models/GR00T-N1.7-3B_frames1
/home/siasuns2/models/GR00T-N1.7-3B_frames4
/home/siasuns2/models/GR00T-N1.7-3B_frames8
/home/siasuns2/models/GR00T-N1.7-3B_frames16
通过修改 video.delta_indices 控制输入时序窗口：
1 帧：[0]
4 帧：[-3, -2, -1, 0]
8 帧：[-7, -6, -5, -4, -3, -2, -1, 0]
16 帧：[-15, ..., 0]
每个配置均使用：
demo_data/droid_sample
traj-ids 1 2
action_horizon=8
inference-mode pytorch
GPU1 记录 nvidia-smi 显存曲线
benchmark_results/n17_frame_count_summary.txt
benchmark_results/n17_frame_count_summary.csv
benchmark_logs/infer_n17_frames1.log
benchmark_logs/infer_n17_frames4.log
benchmark_logs/infer_n17_frames8.log
benchmark_logs/infer_n17_frames16.log
benchmark_logs/gpu_n17_frames1.csv
benchmark_logs/gpu_n17_frames4.csv
benchmark_logs/gpu_n17_frames8.csv
benchmark_logs/gpu_n17_frames16.csv

图像分辨率 224/384/512/720P 编码器峰值显存 （用 Cosmos/Qwen3-VL backbone 直接做 synthetic RGB image forward，测不同分辨率的峰值显存）
测试方式：
单独加载 Cosmos/Qwen3-VL encoder。
使用 synthetic RGB image 测试不同分辨率下的 encoder forward。
记录 torch.cuda.max_memory_allocated() 和 torch.cuda.max_memory_reserved()。

benchmark_results/n17_resolution_summary.csv
benchmark_results/n17_resolution_summary.txt

总结：1/4/8/16 帧都跑通，帧数越多，显存和时延都明显上升；1→16 帧峰值显存从 6.43GB 上升到 8.08GB，平均推理时间从 0.1555s 上升到 0.4147s；没有 OOM。
分辨率 224/384/512/720p 也都跑通，峰值 allocated 显存从约 3.997GB 到 4.326GB

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

## 2. 推理速度性能指标
1. 端到端整链推理时延

   * 首动作 / 首文本 token 时延：输入图像 + prompt 后第一个动作指令输出耗时
   * E2E Latency：完整一帧图像→输出动作序列总耗时（机器人实时控制核心指标）

2. 稳态生成速度

   * 动作生成速度（Action Step/s）：每秒可输出多少步连续动作指令

3. 时序多帧场景

   * 滑动窗口时序推理速度：窗口 4/8/16 帧时速度衰减比例

4. 动作序列长度影响
   * 输出 1/5/20/50 步长动作序列时显存增长、时延上升曲线

1. 首动作时延 / 首文本 token 时延：
- 对于 GR00T-N1.7 VLA 动作模型，主要输出是动作序列，不是文本 token，因此“首文本 token”在本任务中不作为核心指标；对应测量为“首动作时延”。
- 使用单条 trajectory、action_horizon=8、steps=8、skip_timing_steps=0，只运行 1 次 inference call。
- 首动作时延：0.7138 s
- Total inference steps: 1
- Avg / Min / Max / P90 inference time 均为 0.7138 s
- Model loading time: 9.8443 s
- Dataset loader creation: 0.0005 s
- 该测试用于衡量输入图像 + prompt 后第一次输出动作指令的耗时。
- 结果文件：
  benchmark_logs/infer_n17_first_action_h8.log
  benchmark_results/n17_first_action_summary.txt

2. E2E Latency：完整图像输入到动作序列输出耗时
- baseline 使用 GR00T-N1.7-3B，action_horizon=8，PyTorch inference。
- baseline 正式运行中，平均单次 inference latency 约 0.1934 s，P90 latency 约 0.2813 s。
- horizon sweep 中 H=8 的平均单次 inference latency 为 0.1856 s，P90 latency 为 0.2815 s。
- 这里的 E2E Latency 指 standalone inference 脚本中的“输入图像/状态/语言指令 → 模型输出 action chunk”的耗时，不包含真实机器人通信、控制器下发和机械执行延迟。
- 结果文件：
  benchmark_logs/infer_n17_baseline_h8.log
  benchmark_results/infer_n17_baseline_h8_summary.txt
  benchmark_results/n17_horizon_summary.txt
  benchmark_results/n17_horizon_summary.csv

3. 稳态生成速度：Action Step/s
- 计算方式：Action Step/s = action_horizon / avg_infer_time_s
- H=1:  avg inference time 0.1750 s，Action Step/s ≈ 5.71
- H=5:  avg inference time 0.1871 s，Action Step/s ≈ 26.72
- H=8:  avg inference time 0.1856 s，Action Step/s ≈ 43.10
- H=20: avg inference time 0.1672 s，Action Step/s ≈ 119.62
- H=40: avg inference time 0.1638 s，Action Step/s ≈ 244.20
- H=50: failed，原因是超过模型 action chunk size 40
- 结果文件：
  benchmark_results/n17_task3_speed_summary.txt
  benchmark_results/n17_horizon_summary_with_action_steps.csv
  benchmark_results/n17_horizon_summary.csv
  benchmark_results/n17_horizon_summary.txt

4. 时序多帧场景：滑动窗口 4/8/16 帧速度衰减
- 使用 action_horizon=8，对 1/4/8/16 帧输入窗口进行测试。
- 1 frame:
  - avg inference time: 0.1555 s
  - Action Step/s: 51.45
  - latency slowdown vs 1 frame: 1.00×
  - speed ratio vs 1 frame: 100.0%
- 4 frames:
  - avg inference time: 0.2122 s
  - Action Step/s: 37.70
  - latency slowdown vs 1 frame: 1.36×
  - speed ratio vs 1 frame: 73.3%
- 8 frames:
  - avg inference time: 0.2828 s
  - Action Step/s: 28.29
  - latency slowdown vs 1 frame: 1.82×
  - speed ratio vs 1 frame: 55.0%
- 16 frames:
  - avg inference time: 0.4147 s
  - Action Step/s: 19.29
  - latency slowdown vs 1 frame: 2.67×
  - speed ratio vs 1 frame: 37.5%
- 结论：
  从 1 帧增加到 16 帧，平均推理时间从 0.1555 s 增加到 0.4147 s，约变慢 2.67 倍；动作生成速度从 51.45 steps/s 下降到 19.29 steps/s，约剩 37.5%。
- 结果文件：
  benchmark_results/n17_task3_speed_summary.txt
  benchmark_results/n17_frame_speed_decay_summary.csv
  benchmark_results/n17_frame_count_summary.txt
  benchmark_results/n17_frame_count_summary.csv
  benchmark_logs/infer_n17_frames1.log
  benchmark_logs/infer_n17_frames4.log
  benchmark_logs/infer_n17_frames8.log
  benchmark_logs/infer_n17_frames16.log


动作序列长度影响
- 测试 action_horizon: 1 / 5 / 8 / 20 / 40 / 50
- 额外补测 H=8 作为 baseline，H=40 作为模型最大支持动作长度。

2. 动作序列长度结果：
- H=1:
  - status: ok
  - avg inference time: 0.1750 s
  - Action Step/s: 5.71
  - Average MSE: 0.005419
  - Average MAE: 0.042662
  - max GPU memory: 6.4756 GB
- H=5:
  - status: ok
  - avg inference time: 0.1871 s
  - Action Step/s: 26.72
  - Average MSE: 0.012633
  - Average MAE: 0.063183
  - max GPU memory: 6.4756 GB
- H=8:
  - status: ok
  - avg inference time: 0.1856 s
  - Action Step/s: 43.10
  - Average MSE: 0.020060
  - Average MAE: 0.077082
  - max GPU memory: 6.4756 GB
- H=20:
  - status: ok
  - avg inference time: 0.1672 s
  - Action Step/s: 119.62
  - Average MSE: 0.057632
  - Average MAE: 0.130732
  - max GPU memory: 6.4756 GB
- H=40:
  - status: ok
  - avg inference time: 0.1638 s
  - Action Step/s: 244.20
  - Average MSE: 0.126285
  - Average MAE: 0.198804
  - max GPU memory: 6.4756 GB
- H=50:
  - status: failed_or_incomplete
  - 原因：超过模型 action chunk size 40
  - 报错边界：index 40 is out of bounds for axis 0 with size 40

3. 显存增长情况：
- H=1/5/8/20/40 的峰值 GPU 显存基本都约为 6.4756 GB。
- 说明在当前 standalone inference 脚本中，action_horizon 主要影响“每次 inference 后使用多少步动作 / 推理调用次数”，并没有明显增加单次模型 forward 的峰值显存。
- H=50 尝试失败，但失败前 GPU 采样仍记录到了约 6.4756 GB 峰值。

4. 时延变化情况：
- 单次 inference latency 在 H=1/5/8/20/40 下基本保持在 0.16-0.19 s 区间。
- H 增大后，总 inference calls 减少，因此完整 200-step 轨迹评估的总 inference 次数下降：
  - H=1: 398 total inference steps
  - H=5: 78 total inference steps
  - H=8: 48 total inference steps
  - H=20: 18 total inference steps
  - H=40: 8 total inference steps
- 因此 H 越大，Action Step/s 越高，但动作误差 MSE/MAE 也明显上升。

5. 精度变化情况：
- H=1:  MSE 0.005419, MAE 0.042662
- H=5:  MSE 0.012633, MAE 0.063183
- H=8:  MSE 0.020060, MAE 0.077082
- H=20: MSE 0.057632, MAE 0.130732
- H=40: MSE 0.126285, MAE 0.198804
- 结论：
  action_horizon 越大，一次输出的动作序列越长，Action Step/s 越高，但长期动作误差也越大。

6. 结果文件：
- 汇总结果：
  benchmark_results/n17_task4_action_horizon_final.txt
  benchmark_results/n17_task4_action_horizon_final.csv
  benchmark_results/n17_horizon_summary.txt
  benchmark_results/n17_horizon_summary.csv
  benchmark_results/n17_horizon_summary_with_action_steps.csv
- 原始 inference 日志：
  benchmark_logs/infer_n17_h1.log
  benchmark_logs/infer_n17_h5.log
  benchmark_logs/infer_n17_h8.log
  benchmark_logs/infer_n17_h20.log
  benchmark_logs/infer_n17_h40.log
  benchmark_logs/infer_n17_h50.log
- 原始 GPU 显存日志：
  benchmark_logs/gpu_n17_h1.csv
  benchmark_logs/gpu_n17_h5.csv
  benchmark_logs/gpu_n17_h8.csv
  benchmark_logs/gpu_n17_h20.csv
  benchmark_logs/gpu_n17_h40.csv
  benchmark_logs/gpu_n17_h50.csv
  
%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%

## 3. 微调 / 训练性能指标
1. 显存与batch的关系

   * 全参数微调最大 batch size（FP16 / 混合精度 AMP）
   * QLoRA INT4 量化微调最大 batch 
   * 冻结 ViT、冻结 LLM、仅训 Action 头三种方案显存对比

2. 训练吞吐效率

   * Tokens/s、Action Steps/s 训练速度
   * 单 epoch 完整机器人数据集训练耗时，例如包含500条数据的数据集
   * 梯度检查点开启后显存下降比例、速度损失比例
   
3. 精度损耗验证

   * QLoRA 量化微调 vs 全量微调：图像识别准确率、动作轨迹误差、语言描述一致性
   * FP8 训练精度漂移程度，是否需要动态 loss 缩放

4. LoRA 专项参数测试

   * 不同 LoRA rank（8/16/32/64）、alpha 值下显存占用、收敛速度、拟合效果
   
   
- 训练入口：examples/finetune.sh
- 训练底层入口：gr00t/experiment/launch_finetune.py
- Trainer：gr00t/experiment/trainer.py，基于 HuggingFace Trainer
当前默认 fine-tune 策略：
- tune_llm = False
- tune_visual = False
- tune_projector = True
- tune_diffusion_model = True

- 冻结 LLM / Qwen3-VL backbone
- 冻结 ViT / Vision Encoder
- 训练 projector + Action Head / diffusion action modules

默认训练参数量：
- total_parameters = 3,144,016,000
- trainable_parameters = 1,620,515,968
- trainable_percent = 51.54%

============================================================
3.1 显存与 batch 的关系
============================================================

------------------------------------------------------------
3.1.1 默认 Action Head fine-tune / 仅训动作相关模块
------------------------------------------------------------
训练策略：
- 冻结 ViT
- 冻结 LLM
- 训练 projector + Action Head / diffusion action modules

参数量：
- total_parameters = 3,144,016,000
- trainable_parameters = 1,620,515,968
- trainable_percent = 51.54%

batch sweep 结果：

batch=1:
- status = success
- max_memory_GB = 36.6162
- samples/s = 0.038
- steps/s = 0.038
- train_loss = 0.2339

batch=2:
- status = success
- max_memory_GB = 36.7334
- samples/s = 0.064
- steps/s = 0.032
- train_loss = 0.7406

batch=4:
- status = success
- max_memory_GB = 36.7979
- samples/s = 0.124
- steps/s = 0.031
- train_loss = 0.4880

batch=8:
- status = success
- max_memory_GB = 36.5928
- samples/s = 0.263
- steps/s = 0.033
- train_loss = 0.4211

batch=16:
- status = success
- max_memory_GB = 36.6377
- samples/s = 0.479
- steps/s = 0.030
- train_loss = 0.3964

batch=32:
- status = success
- max_memory_GB = 36.7354
- samples/s = 0.991
- steps/s = 0.031
- train_loss = 0.3992

batch=64:
- status = success
- max_memory_GB = 36.8193
- samples/s = 1.875
- steps/s = 0.029
- train_loss = 0.3959

batch=128:
- status = CUDA OOM
- max_memory_GB = 47.3936

结论：
- 单张 RTX A6000 48GB 上，默认 Action Head fine-tune 最大已验证 batch size = 64
- batch=128 OOM
- batch 从 1 到 64 时，峰值显存基本保持在 36.6GB~36.8GB 附近
- 说明该训练策略下显存主要由模型参数、optimizer states、固定缓存和 Action Head 结构主导，而不是 batch 线性增长主导

------------------------------------------------------------
3.1.2 全参数微调最大 batch size
------------------------------------------------------------
训练策略：
- tune_llm = True
- tune_visual = True
- tune_projector = True
- tune_diffusion_model = True
- 即训练 ViT + LLM + projector + Action Head / diffusion

参数量：
- total_parameters = 3,144,016,000
- trainable_parameters = 3,144,016,000
- trainable_percent = 100.00%

测试结果：
batch=1:
- status = CUDA OOM
- max_memory_GB = 47.3975
- OOM 发生在 optimizer.step / Adam optimizer state 初始化附近

结论：
- 当前单张 RTX A6000 48GB、当前训练代码和 Adam optimizer 设置下，全参数微调 batch=1 即 OOM
- 说明当前硬件上无法直接做 full fine-tune
- 主要瓶颈不是 batch size，而是可训练参数太多导致 gradient + optimizer states 占用过大
- 若要全参数微调，需要多卡、FSDP、DeepSpeed ZeRO、optimizer offload、8-bit optimizer 或更大显存 GPU

------------------------------------------------------------
3.1.3 冻结 ViT，训练 LLM + Action Head
------------------------------------------------------------

训练策略：
- tune_llm = True
- tune_visual = False
- 即冻结 ViT，训练 LLM + projector + Action Head / diffusion

参数量：
- total_parameters = 3,144,016,000
- trainable_parameters = 2,737,058,944
- trainable_percent = 87.06%

测试结果：
batch=1:
- status = CUDA OOM
- max_memory_GB = 47.3857
- OOM 发生在 optimizer step / Adam state update 附近

结论：
- 单张 A6000 48GB 上，冻结 ViT 后训练 LLM + Action Head 仍然 batch=1 OOM
- 说明训练 LLM backbone 的 optimizer states 仍然过大
- 当前单卡不推荐训练 LLM

------------------------------------------------------------
3.1.4 冻结 LLM，训练 ViT + Action Head
------------------------------------------------------------
训练策略：
- tune_llm = False
- tune_visual = True
- 即冻结 LLM，训练 ViT + projector + Action Head / diffusion

参数量：
- total_parameters = 3,144,016,000
- trainable_parameters = 2,027,473,024
- trainable_percent = 64.49%

batch=1:
- status = success
- max_memory_GB = 42.5205
- samples/s = 0.029
- steps/s = 0.029
- train_loss = 0.2339

batch=2:
- status = success
- max_memory_GB = 42.6240
- samples/s = 0.069
- steps/s = 0.034
- train_loss = 0.7406

batch=4:
- status = success
- max_memory_GB = 42.7119
- samples/s = 0.120
- steps/s = 0.030
- train_loss = 0.4880

batch=8:
- status = success
- max_memory_GB = 42.6729
- samples/s = 0.257
- steps/s = 0.032
- train_loss = 0.4211

batch=16:
- status = success
- max_memory_GB = 43.5791
- samples/s = 0.548
- steps/s = 0.034
- train_loss = 0.3964

batch=32:
- status = CUDA OOM
- max_memory_GB = 47.3213

结论：
- 单张 A6000 48GB 上，冻结 LLM、训练 ViT + Action Head 最大已验证 batch size = 16
- batch=32 OOM

------------------------------------------------------------
3.1.5 三种冻结策略对比
------------------------------------------------------------

策略 1：仅训 Action Head / 默认 fine-tune
- trainable_parameters = 1,620,515,968
- trainable_percent = 51.54%
- batch=64 success
- batch=128 OOM
- 最大已验证 batch size = 64
- batch=1 max_memory ≈ 36.62GB
- batch=64 max_memory ≈ 36.82GB

策略 2：冻结 LLM，训练 ViT + Action Head
- trainable_parameters = 2,027,473,024
- trainable_percent = 64.49%
- batch=16 success
- batch=32 OOM
- 最大已验证 batch size = 16
- batch=1 max_memory ≈ 42.52GB
- batch=16 max_memory ≈ 43.58GB

策略 3：冻结 ViT，训练 LLM + Action Head
- trainable_parameters = 2,737,058,944
- trainable_percent = 87.06%
- batch=1 OOM
- max_memory ≈ 47.39GB
- 当前单卡不可行

策略 4：全参数微调
- trainable_parameters = 3,144,016,000
- trainable_percent = 100.00%
- batch=1 OOM
- max_memory ≈ 47.40GB
- 当前单卡不可行

综合结论：
- 显存压力排序：
  默认 Action Head fine-tune
  <
  冻结 LLM，训练 ViT + Action Head
  <
  冻结 ViT，训练 LLM + Action Head
  <
  全参数微调
- 当前单卡 A6000 最稳方案是默认 Action Head fine-tune
- 不建议在当前单卡上做 full fine-tune 或训练 LLM backbone

------------------------------------------------------------
3.1.6 QLoRA INT4 量化微调最大 batch
------------------------------------------------------------
- 用 INT4 / NF4 量化 base model
- 插入 LoRA adapter
- 只训练 adapter
- 降低显存并尝试获得可训练方案

当前状态：
- 当前 Isaac-GR00T repo 没有原生 QLoRA 训练入口
- 已手动 patch：
  - finetune_config.py
  - training_config.py
  - launch_finetune.py
  - setup.py
- 已验证：
  - INT4 / NF4 量化加载路径可以触发
  - LoRA adapter 可以插入
  - trainable params 可降至约 9,961,472
  - 显存可以降至约 4.8GB 级别

但训练未完成，遇到的问题，可能还需要继续做？但是老师说好像groot n1.7不一定适配qlora 他一般都用全参数微调。

============================================================
3.2 训练吞吐效率
============================================================

------------------------------------------------------------
3.2.1 500条数据规模训练耗时
------------------------------------------------------------
实验设置：
- 训练策略：默认 Action Head fine-tune
- batch size = 64
- max_steps = 8
- 总样本数约 64 × 8 = 512
- 可近似代表“500条机器人数据单 epoch 训练耗时”

不开启 gradient checkpointing：
- status = success
- train_runtime_s = 57.3587
- train_samples_per_second = 8.926
- train_steps_per_second = 0.139
- train_loss = 0.5376301407814026
- max_memory_GB = 45.1943359375
- avg_memory_GB = 30.50851653343023

开启 gradient checkpointing：
- status = success
- train_runtime_s = 60.0447
- train_samples_per_second = 8.527
- train_steps_per_second = 0.133
- train_loss = 0.5376222133636475
- max_memory_GB = 45.1943359375
- avg_memory_GB = 27.69030501994681

结论：
- 默认 Action Head fine-tune 训练约 512 条样本耗时约 57.36s
- 吞吐约 8.926 samples/s
- 每秒约 0.139 optimizer steps
- 峰值显存约 45.19GB，接近 A6000 48GB 上限

------------------------------------------------------------
3.2.2 Tokens/s、Action Steps/s
------------------------------------------------------------
Tokens/s：
- 当前 GR00T Trainer / eval 日志中没有稳定输出 tokens/s
- 日志中出现：
  Could not estimate the number of tokens of the input, floating-point operations will not be computed
- 原因：
  GR00T 是多模态 VLA 模型，输入包含 video/state/language/action，不是纯 LLM token batch
- 因此本阶段未报告 tokens/s
- 用 samples/s、steps/s、Action Steps/s 替代

samples/s：
- 每秒处理多少训练样本
- no_gc = 8.926 samples/s
- gc = 8.527 samples/s

steps/s：
- 每秒完成多少 optimizer step
- no_gc = 0.139 steps/s
- gc = 0.133 steps/s

Action Steps/s 估算：
- 训练 action chunk size 为 40 时：
  no_gc action steps/s ≈ 8.926 × 40 = 357.04
  gc action steps/s ≈ 8.527 × 40 = 341.08

- 按 inference action_horizon=8 估算：
  no_gc action steps/s ≈ 8.926 × 8 = 71.41
  gc action steps/s ≈ 8.527 × 8 = 68.22

报告建议：
- 主表写 samples/s 与 steps/s
- Action Steps/s 标注“按 action chunk size / action horizon 估算”

------------------------------------------------------------
3.2.3 Gradient Checkpointing 显存下降与速度损失
------------------------------------------------------------
作用：
- Gradient checkpointing 是用计算换显存
- forward 时少存中间 activation
- backward 时重新计算 activation
- 理论上可降低 activation memory，但通常会降低训练速度

对比结果：
no gradient checkpointing:
- runtime = 57.3587s
- samples/s = 8.926
- steps/s = 0.139
- peak memory = 45.1943GB
- average memory = 30.5085GB

with gradient checkpointing:
- runtime = 60.0447s
- samples/s = 8.527
- steps/s = 0.133
- peak memory = 45.1943GB
- average memory = 27.6903GB

计算结果：
- peak memory reduction = 0.00%
- average memory reduction = 9.24%
- runtime overhead = 4.68%
- samples/s drop = 4.47%
- steps/s drop = 4.32%

结论：
- 当前默认 Action Head fine-tune 下，gradient checkpointing 没有降低峰值显存
- 平均显存下降约 9.24%
- 训练速度下降约 4.5%
- 当前配置下 checkpointing 不是必须开启的优化项
- 峰值显存瓶颈可能主要来自模型参数、optimizer states、固定缓存或 Action Head 结构，而不是 activation memory

============================================================
3.3 精度损耗验证
============================================================
3.3.1 Open-loop Action Prediction Evaluation
- 测模型预测动作和真实机器人动作之间的误差
- 不让模型真实控制机器人
- 只使用录好的 robot trajectory 做离线评估

输入：
- 图像 observation
- 机器人 state
- language instruction

输出：
- 未来动作 action chunk

对比：
- 模型预测动作 pred_action
- 数据集真实机器人动作 ground-truth action

指标：
- MSE
- MAE

评估数据：
- demo_data/droid_sample
- traj-id 1 和 2
- 每条轨迹使用 200 steps
- action_horizon = 8
- total inference steps = 48

对比对象：
1. Base model：
   /home/siasuns2/models/GR00T-N1.7-3B

2. Short fine-tuned checkpoint：
   eval_default_b64_steps8_keep
   训练设置：
   - 默认 Action Head fine-tune
   - batch size = 64
   - max_steps = 8
   - 训练样本约 512
   - 用于验证训练/eval pipeline，不是最终收敛模型

结果：
Base model:
- Average MSE = 0.020060
- Average MAE = 0.077082
- Avg inference time per step = 0.1948s

8-step default Action Head fine-tuned model:
- Average MSE = 0.022478
- Average MAE = 0.100112
- Avg inference time per step = 0.2453s

变化：
- MSE 上升约 12.05%
- MAE 上升约 29.88%
- 平均推理 step latency 上升约 25.92%

结论：
- 8-step 短程 fine-tune 没有改善动作预测误差
- 动作误差反而变大
- 该 checkpoint 更适合作为 pipeline validation，不适合作为最终精度提升模型
- 若要提升动作预测精度，需要更长训练、更合理 learning rate、更多数据、验证集划分和超参搜索

------------------------------------------------------------
3.3.2 QLoRA 量化微调 vs 全量微调精度损耗
------------------------------------------------------------
目标：
- full fine-tune 作为高精度 baseline
- QLoRA 作为低显存方案
- 比较 QLoRA 相比 full fine-tune 的精度损耗

当前实际结果：
- Full fine-tune batch=1 OOM
- QLoRA INT4 训练未稳定跑通
- 因此无法完成严格 QLoRA vs full fine-tune 精度损耗对比

结论：
- 当前单卡 A6000 下 full fine-tune 无法直接运行
- 当前 Isaac-GR00T repo 没有原生 QLoRA 训练入口
- 手动 patch 后已验证 INT4 加载与 LoRA adapter 插入具备部分可行性，但稳定训练未完成
- 因此本阶段未完成 QLoRA vs full fine-tune 的严格精度对比
- 已完成替代验证：
  base model vs short Action Head fine-tuned checkpoint 的 open-loop action prediction error 对比

------------------------------------------------------------
3.3.3 图像识别准确率
------------------------------------------------------------
指标含义：
- 检查模型是否识别视觉场景
- 例如物体类别、目标物体、bbox、scene state 等

当前未直接评估原因：
- demo_data/droid_sample 是机器人轨迹数据集，不是图像分类数据集
- schema scan 中没有 standalone image classification label
- 没有 bbox / object category / segmentation mask / object id 等视觉监督标签
- 当前 GR00T eval 脚本输出 action MSE/MAE，不输出 image accuracy

数据集包含：
- language_instruction
- observation.state.*
- action.*
- task_category
- is_episode_successful
- camera_extrinsics.*
- frame_index / episode_index / task_index

结论：
- 当前未单独量化图像识别准确率
- 原因是当前 demo 数据和评估脚本不提供独立视觉分类标签
- 当前主要通过 action prediction error 间接反映视觉-状态-语言到动作的整体映射质量
- 若要做图像识别准确率，需要额外构造视觉 benchmark 或提供 object/category/bbox labels
可能要换一个数据集有label的来做？

------------------------------------------------------------
3.3.4 语言描述一致性
------------------------------------------------------------
指标含义：
- 检查模型是否理解语言指令
- 检查动作输出是否符合语言目标

当前数据中存在：
- language_instruction
- language_instruction_2
- language_instruction_3

当前未直接评估原因：
- 当前 eval 脚本只把 language instruction 作为输入
- 不输出 language consistency score
- 没有官方语言一致性指标
- 没有构造 contrastive language test

结论：
- 当前未单独量化语言描述一致性
- 当前评估脚本主要计算动作预测 MSE/MAE
- 后续若要评估语言一致性，需要：
  1. 构造同一视觉场景下不同语言指令的对照测试
  2. 检查模型动作是否随指令合理变化
  3. 使用仿真任务成功率
  4. 人工检查轨迹是否符合语言
  5. 使用 VLM/LLM judge 作为辅助评分
  
------------------------------------------------------------
3.3.5 FP8 训练精度漂移
------------------------------------------------------------
指标：
- FP8 训练精度漂移程度
- 是否需要 dynamic loss scaling

当前未直接评估原因：
- 当前 GPU 是 RTX A6000，属于 Ampere 架构
- FP8 训练通常更适合 Hopper GPU，例如 H100
- 通常依赖 TransformerEngine / FP8 autocast / delayed scaling
- 当前 repo scan 未发现官方 FP8 训练路径
- 因此无法严肃测试 FP8 training drift

结论：
- FP8 训练精度漂移当前未评估
- 需要 Hopper GPU + 官方 FP8 训练路径或 TransformerEngine 适配
- 当前环境下不建议强行做 FP8 训练结论

============================================================
3.4 LoRA 专项参数测试
============================================================
目标：
- 测不同 LoRA rank 8/16/32/64 下的：
  - 显存占用
  - 训练参数量
  - 收敛速度
  - 拟合效果

完成情况：
- 完成 LoRA target module inventory
- 完成 rank 8/16/32/64 的参数量与 adapter 权重显存估算
- 未完成真实 LoRA rank 训练 sweep
- 原因：当前 GR00T repo 没有稳定 LoRA-only PEFT 训练入口，QLoRA/PEFT 手动 patch 尚未稳定训练完成
- 直接读取 GR00T-N1.7-3B safetensors 权重形状
- 扫描 472 个 linear weight matrices
- 按 target group 估算 LoRA A/B 矩阵参数量

LoRA 参数估算公式：
- 对一个 Linear weight，shape = out_features × in_features
- LoRA trainable params = rank × (in_features + out_features)
- fp16 adapter weight memory = params × 2 bytes
- fp32 adapter weight memory = params × 4 bytes

------------------------------------------------------------
3.4.1 LLM-only LoRA
------------------------------------------------------------
目标模块：
- q_proj
- k_proj
- v_proj
- o_proj
- gate_proj
- up_proj
- down_proj

matched_modules = 112

rank=8:
- params = 4,980,736
- fp16_weight_MB = 9.50
- fp32_weight_MB = 19.00
- alpha_typical = 16

rank=16:
- params = 9,961,472
- fp16_weight_MB = 19.00
- fp32_weight_MB = 38.00
- alpha_typical = 32

rank=32:
- params = 19,922,944
- fp16_weight_MB = 38.00
- fp32_weight_MB = 76.00
- alpha_typical = 64

rank=64:
- params = 39,845,888
- fp16_weight_MB = 76.00
- fp32_weight_MB = 152.00
- alpha_typical = 128

解释：
- LLM-only LoRA adapter 本身显存非常小
- rank=16 只有约 9.96M trainable params，fp16 权重约 19MB
- 适合优先作为 QLoRA / LoRA 低成本训练方向

------------------------------------------------------------
3.4.2 Vision-only LoRA
------------------------------------------------------------
目标模块：
- qkv
- proj
- linear_fc1
- linear_fc2

matched_modules = 104

rank=8:
- params = 3,604,480
- fp16_weight_MB = 6.88
- fp32_weight_MB = 13.75
- alpha_typical = 16

rank=16:
- params = 7,208,960
- fp16_weight_MB = 13.75
- fp32_weight_MB = 27.50
- alpha_typical = 32

rank=32:
- params = 14,417,920
- fp16_weight_MB = 27.50
- fp32_weight_MB = 55.00
- alpha_typical = 64

rank=64:
- params = 28,835,840
- fp16_weight_MB = 55.00
- fp32_weight_MB = 110.00
- alpha_typical = 128

解释：
- Vision-only LoRA 参数量比 LLM-only 略低
- 可用于视觉适配场景
- 但当前没有单独视觉识别 label，因此无法直接评估视觉 LoRA 的 accuracy 提升

------------------------------------------------------------
3.4.3 Action-head-common LoRA
------------------------------------------------------------
目标模块：
- to_q
- to_k
- to_v
- to_out.0
- ff.net.0.proj
- ff.net.2

matched_modules = 216

rank=8:
- params = 8,388,608
- fp16_weight_MB = 16.00
- fp32_weight_MB = 32.00
- alpha_typical = 16

rank=16:
- params = 16,777,216
- fp16_weight_MB = 32.00
- fp32_weight_MB = 64.00
- alpha_typical = 32

rank=32:
- params = 33,554,432
- fp16_weight_MB = 64.00
- fp32_weight_MB = 128.00
- alpha_typical = 64

rank=64:
- params = 67,108,864
- fp16_weight_MB = 128.00
- fp32_weight_MB = 256.00
- alpha_typical = 128

解释：
- Action-head-common LoRA target 数量最多
- rank=16 时约 16.78M trainable params，fp16 adapter 权重约 32MB
- 比完整默认 Action Head fine-tune 的 1.62B trainable params 小很多
- 理论上适合作为低成本 Action Head adaptation 方向
- 但需要稳定 LoRA-only PEFT 训练入口才能做真实训练效果测试

------------------------------------------------------------
3.4.4 LoRA 专项当前结论
------------------------------------------------------------
已完成：
- LoRA target modules inventory
- rank=8/16/32/64 参数量估算
- adapter 权重显存估算
- alpha 典型值建议：alpha = 2 × rank

未完成：
- 不同 rank 的真实训练显存
- 不同 rank 的收敛速度
- 不同 rank 的拟合效果 / open-loop MSE/MAE
- 不同 alpha 的真实训练效果

原因：
- 当前 Isaac-GR00T 没有稳定 LoRA-only PEFT 训练入口
- QLoRA/PEFT 手动 patch 尚未稳定完成
- 因此不能假装完成真实 LoRA rank sweep

可写结论：
- LoRA adapter 本身参数量和权重显存很小
- 即使 action_head_common rank=64，fp16 adapter 权重也约 128MB
- 真实训练显存仍需考虑 base model、activation、gradient、optimizer states
- 下一步需要实现稳定 LoRA-only training wrapper，再进行 rank=8/16/32/64 的真实训练 sweep

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
## 4. 稳定性与长时间压测指标

1. 长时满载压测（2h/6h/12h）

   * 显存泄漏：运行中显存是否持续缓慢上涨
   * 性能衰减：TPS、动作 Steps/s 是否逐步下降
   * 崩溃风险：OOM、CUDA out of memory、kernel 异常重启次数

2. 极限压力场景

   * 最大帧堆叠 + 最大上下文 + 最大批量并发下的崩溃阈值

3. 热节流观测

   * 高温降频后推理速度下滑幅度，4090 散热约束下持续高性能窗口时长
   
   
结论：
============================================================
4.1 长时满载压测：2h / 6h / 12h
============================================================
指标：
- 显存泄漏：运行中显存是否持续缓慢上涨
- 性能衰减：TPS、动作 Steps/s 是否逐步下降
- 崩溃风险：OOM、CUDA out of memory、kernel 异常重启次数

当前完成情况：
- 未执行完整 2h / 6h / 12h 长时压测。
- 原因：前台 VS Code / SSH 长时间挂载容易导致本地电脑卡顿，不适合继续跑 2h/6h/12h，不确定A6000能不能跑
- 已完成替代性短时压测：30min inference stress smoke。
已完成的 30min smoke test：
- 测试名：stress_infer_h8_30min_smoke
- action_horizon = 8
- duration = 30min
- run_count = 57
- success_count = 57
- fail_count = 0
- nonzero_exit_runs = 0

30min smoke 显存：
- first_memory_MiB = 15
- last_memory_MiB = 6631
- max_memory_MiB = 6631
- avg_memory_MiB = 4361.94
- memory_slope_MiB_per_hour = 227.51


30min smoke 性能：
- first_avg_latency_s = 0.1985
- last_avg_latency_s = 0.1687
- avg_latency_s = 0.1874
- latency_change_percent_first_to_last = -15.01%

解释：
- latency 没有随时间升高，反而最后更低。
- 这更可能是缓存、文件读取、CUDA warmup 或短时波动造成。
- 稳妥结论：30min 内未观察到明显性能衰减。

30min smoke 动作误差：
- avg_mse = 0.020060
- avg_mae = 0.077082

30min smoke 热观测：
- max_temperature_C = 81
- avg_temperature_C = 76.47
- max_power_W = 199.77

结论：
- 30min 普通推理稳定性良好。
- 57/57 次 standalone inference 全部成功。
- 没有观察到 OOM、CUDA out of memory、kernel crash 或非零退出。
- 未观察到明显推理性能衰减。
- 显存泄漏需要更长时长或常驻进程进一步确认。
- 2h/6h/12h 本阶段暂不执行，作为后续后台长测任务保留

============================================================
4.2 极限压力场景：最大帧堆叠 + 最大上下文 + 最大并发
============================================================

指标：
- 最大帧堆叠 + 最大上下文 + 最大批量并发下的崩溃阈值

当前定义：
- 最大帧堆叠：frames16
- 最大上下文 / 最大 action horizon：action_horizon=40
- 说明：action_horizon=50 已知会失败，因为模型 action chunk size 只有 40。
- 因此 h40 是当前可用最大 action horizon。

------------------------------------------------------------
4.2.1 单进程极限压力：frames16 + action_horizon=40
------------------------------------------------------------

测试名：
- stress_extreme_frames16_h40_10min

测试配置：
- 模型：/home/siasuns2/models/GR00T-N1.7-3B_frames16
- action_horizon = 40
- duration = 10min
- 单进程 standalone inference 重复运行

结果：
- run_count = 23
- success_count = 23
- fail_count = 0
- nonzero_exit_runs = 0

显存：
- first_memory_MiB = 15
- last_memory_MiB = 8275
- max_memory_MiB = 8275
- avg_memory_MiB = 4555.75

温度与功耗：
- max_temperature_C = 82
- avg_temperature_C = 76
- min_sm_clock_MHz = 210
- avg_sm_clock_MHz = 1366.34
- max_power_W = 245.32

性能：
- first_avg_latency_s = 0.4091
- last_avg_latency_s = 0.4130
- avg_latency_s = 0.4435
- latency_change_percent_first_to_last = +0.95%

动作误差：
- avg_mse = 0.119782
- avg_mae = 0.197621

推理吞吐估算：
- TPS / inference step/s ≈ 1 / avg_latency = 1 / 0.4435 ≈ 2.25 inference steps/s
- Action Steps/s 按 horizon=40 估算：
  40 / 0.4435 ≈ 90.2 action steps/s

结论：
- 在最大帧堆叠 frames16 + 最大 action_horizon=40 的极限单进程设置下，10min 内 23/23 次运行成功。
- 没有 OOM、CUDA crash 或 kernel 异常。
- 峰值显存约 8.08GB，显存压力可控。
- 最高温度 82°C，平均温度 76°C，未观察到因温度导致的明显性能衰减。
- 首轮 latency 0.4091s，末轮 0.4130s，变化仅约 +0.95%，可认为无明显性能衰减。
- h40 的动作误差明显高于 h8 baseline，说明更长 action horizon 在稳定性上可运行，但动作预测误差增加明显。

------------------------------------------------------------
4.2.2 并发压力测试：frames16 + action_horizon=40
------------------------------------------------------------

测试目标：
- 同一张 GPU 上同时启动多个 inference 进程
- 模拟最大批量并发请求
- 找到并发崩溃阈值 / OOM 阈值

测试配置：
- 模型：GR00T-N1.7-3B_frames16
- action_horizon = 40
- 并发进程数：1 / 2 / 3 / 4 ...
- GPU：A6000 48GB

已完成并发结果：

concurrency=1:
- status = success
- peak_memory_MiB = 8275
- peak_temp_C = 70
- oom_lines = 0
- fail = 0

concurrency=2:
- status = success
- peak_memory_MiB = 16523
- peak_temp_C = 78
- oom_lines = 0
- fail = 0

concurrency=3:
- status = success
- peak_memory_MiB = 24780
- peak_temp_C = 84
- oom_lines = 0
- fail = 0

concurrency=4: 我中断了 因为几乎到达阈值
- 因此不能判断 concurrency=4 是成功还是失败
- 不能把 concurrency=4 写成 OOM 或崩溃

并发压力结论：
- 在 frames16 + action_horizon=40 的极限配置下，当前 A6000 单卡已验证至少支持 3 路并发 inference。
- concurrency=1/2/3 均成功，无 OOM、无 CUDA out of memory、无非零退出。
- concurrency=3 时峰值显存约 24.78GB，约占 A6000 48GB 的一半。
- concurrency=3 时峰值温度达到 84°C，已经接近较高温区。
  “已验证稳定到 3 并发；4 并发及以上未完成验证”

理论推测：
- 单进程峰值显存约 8.1GB。
- 如果显存近似线性增长，5~6 路并发可能接近或超过 48GB 显存上限。


============================================================
4.3 热节流观测
============================================================

指标：
- 高温降频后推理速度下滑幅度
- 4090 散热约束下持续高性能窗口时长

当前测试平台：
- NVIDIA RTX A6000，不是 RTX 4090
已完成热观测 1：普通 h8 30min smoke
- max_temperature_C = 81
- avg_temperature_C = 76.47
- max_power_W = 199.77
- first_avg_latency_s = 0.1985
- last_avg_latency_s = 0.1687
- latency_change = -15.01%

结论：
- 30min 普通推理中最高温度 81°C。
- 未观察到 latency 随时间上升。
- 未观察到明显性能衰减。
- 不能严格判断“无热节流”，因为该次 SM clock 未正确解析。
- 但从 latency 结果看，没有出现明显降速。

已完成热观测 2：极限 frames16 + h40 10min
- max_temperature_C = 82
- avg_temperature_C = 76
- max_power_W = 245.32
- min_sm_clock_MHz = 210
- avg_sm_clock_MHz = 1366.34
- first_avg_latency_s = 0.4091
- last_avg_latency_s = 0.4130
- latency_change = +0.95%

结论：
- 极限单进程场景下最高温度 82°C，平均温度 76°C。
- 首尾 latency 只变化约 +0.95%，未观察到明显速度下滑。
- A6000 在该 10min 极限推理场景下没有出现明显热导致性能衰减。

并发热观测：
- concurrency=1 peak_temp_C = 70
- concurrency=2 peak_temp_C = 78
- concurrency=3 peak_temp_C = 84
- concurrency=4 未完成

结论：
- 随并发数增加，温度明显升高。
- concurrency=3 时峰值温度达到 84°C，已经较高。
- 继续测试 concurrency=4/5/6 可能带来更高温度和更高显存压力。

%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%%
## 5. 模型参考规模（4090 单卡参考）
轻量 VLA：3B（Isaac GR00T N1.7)、7B
中体量 VLA：13B
大体量 VLA：大于13B

后面还需要跑其他的更大规模的模型么？
