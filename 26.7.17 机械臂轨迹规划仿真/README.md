# 机械臂轨迹规划交互仿真

这是一个单文件 Python 交互式 2 自由度平面机械臂轨迹规划仿真程序，使用 `matplotlib` 绘制机械臂动画、关节轨迹曲线和全部控件。

## 文件

| 文件 | 说明 |
| --- | --- |
| `interactive_2dof_arm_sim.py` | 主程序，包含 `RobotArm`、`TrajectoryPlanner`、`InteractiveSimulator` 三个核心类。 |
| `trajectory.csv` | 点击“导出CSV”后生成的轨迹数据文件。 |
| `waypoints.json` | 点击“保存JSON”后默认生成的路径点配置文件。 |
| `arm_params.json` | 可选配置文件，放在同目录时可覆盖默认 `L1`、`L2`、`T`。 |

## 环境

- Python 3.8+
- `numpy`
- `matplotlib`

安装依赖：

```powershell
pip install numpy matplotlib
```

## 运行

```powershell
cd "D:\codex-try\26.7.17 机械臂轨迹规划仿真"
python interactive_2dof_arm_sim.py
```

程序启动后会自动加载默认起点 `(0, 0)` 和终点 `(pi/2, -pi/4)`，默认使用三次多项式规划。

## 主要操作

- 时间-角度图：左键添加或拖动关节路径点，右键删除中间路径点。
- 双击路径点：会把精确编辑格式填入“双击编辑”输入框，修改后回车提交。
- 模式按钮：在关节空间和笛卡尔空间之间切换。
- 笛卡尔模式：在左侧机械臂区域左键添加末端位置点，拖动方块修改位置。
- `Shift + 左键`：在机械臂区域添加圆形障碍物，拖动圆心移动，拖动边界修改半径。
- 轨迹方法：可切换三次多项式、五次多项式、梯形速度。
- 自动平滑：三次多项式模式下控制是否用自然三次样条求解中间速度。
- 导出CSV：保存 `time, theta1, theta2, omega1, omega2, alpha1, alpha2`。
- 保存/加载JSON：保存或读取路径点、障碍物和基本参数。

如果界面中文显示异常，通常是当前 Python/matplotlib 环境没有可用中文字体。Windows 下安装或启用“微软雅黑”后即可正常显示。
