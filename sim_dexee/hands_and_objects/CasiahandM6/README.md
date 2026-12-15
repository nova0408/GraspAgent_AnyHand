# CasiaHand M6 右手仿真

原始 CAD 导出文件 `M6 R-rudf.urdf`、CSV 和 12 个 STL 保持原样。
`build_m6.py` 生成使用同目录 STL 的 `m6.urdf` 和项目实际加载的 `hand.xml`。
仅后者包含驱动、耦合和 mocap 约束。保留项目中的相对目录结构。

在仓库根目录运行。已提供生成后的模型，修改参数后再执行第一条命令。

```bash
python sim_dexee/hands_and_objects/CasiahandM6/build_m6.py
python -m test_board.check_m6
python -m test_board.view_hands --hand m6
MUJOCO_GL=egl python -m training.M6_training --steps 100 --catch_exceptions false
MUJOCO_GL=egl python -m test_board.M6_test --steps 10 --catch_exceptions false
```

桌面可视化时使用默认窗口后端，去掉 EGL 环境变量并添加 `--view true`。
训练按场景迭代，最多每 10 步保存一次，自动读取已有 M6 权重。
先确认 `check_points/M6_model_generator.pth.tar` 存在再评价。
数据写入 `datasets/M6_model_synthesized_dynamic_data/`。

## 仿真假设

- 将 11 个关节的上下限按升序排列。按向掌心屈曲的方向翻转拇指 MCP 和其余四指 DIP 轴。原始 effort、velocity 均为零，无法从中推断实机性能。
- 6 个位置控制量依次对应拇指 CMC、拇指 MCP、食指、中指、无名指、小指 MCP。
  拇指 IP 跟随 MCP，比例 0.75。其余 DIP 跟随各自 MCP，比例 0.8。
  比例见 `FOLLOWERS`。执行器增益、力矩限制、阻尼和接触摩擦均为仿真初值。
- `TCP_IN_PALM` 以米为单位，初值为 (0.008, -0.070, 0.045)。TCP 的 +Z 对应掌坐标系的 -Y。
- 策略输出 14 维，前 8 维沿用项目旋转和位置偏移编码，后 6 维加 0.5 后裁剪至 [0, 1]，再映射到执行器角度范围。初始手张开，抓取时闭合至预测目标。
- 如需对齐实机，请先用实测开合关节曲线和驱动规格标定上述参数。更改控制顺序或 TCP 后应重新核验旧权重和抓取记录。

## 接触与穿透检查

M6 的位置执行器采用 75 ms 一阶滤波，减小闭合指令突变造成的冲击。
手部接触时间常数为 4 ms，`solmix=100` 使接触求解偏向手部参数。
仅拇指近节、末节与其余四指及掌心之间的自碰撞使用 0.8 mm 提前接触距离。
这些数值是仿真设定，尚未用实机标定。

`check_m6` 逐步检查慢速闭合、90% 和满量程阶跃指令，以及抓取固定球体时的最大穿透。
查看器中按 C 可显示接触点。提前接触也会显示，实际穿透以 MuJoCo 的负接触距离为准。
修改接触参数会影响旧样本的抓取结果。首批 27 个场景的
[回放对照表](../../../data_record/M6_contact_replay.csv) 使用从 0 开始的姿态索引，
成功表示在抬升后按训练判据抓住记录中的同一物体。
