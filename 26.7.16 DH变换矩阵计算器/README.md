# DH 变换矩阵计算器

这是一个用于机器人 DH 参数表计算的 Python 小工具。它支持标准 DH 与改进 DH 两种约定，能够输出从基坐标系到末端执行器坐标系的 4x4 齐次变换矩阵，以及该矩阵的逆矩阵。

## 功能特点

- 支持标准 DH：`RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)`。
- 支持改进 DH：`RotX(alpha) * TransX(a) * RotZ(theta) * TransZ(d)`。
- 支持列表、元组、NumPy 数组、字典形式的 DH 参数表。
- 支持命令行交互式输入，运行后可选择标准 DH 或改进 DH、角度单位和具体 DH 数据。
- 严格校验 `a`、`alpha`、`d`、`theta` 四个参数，支持整数、浮点数和科学计数法。
- 核心函数明确要求角度使用弧度；交互式输入允许选择弧度或角度，选择角度时会先转换为弧度再计算。
- 禁止使用 `eval()`、`exec()`、`__import__()` 等危险函数。
- 提供安全包装函数，异常会转换为中文错误信息。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `dh_transform.py` | DH 参数解析、矩阵计算、逆矩阵计算和命令行示例。 |

## 环境要求

- Python 3.10 或更高版本
- `numpy`

安装依赖：

```powershell
pip install numpy
```

## 快速运行

在当前目录运行：

```powershell
python dh_transform.py
```

脚本会进入交互式输入流程，依次询问：

1. DH 类型：`standard` 标准 DH 或 `modified` 改进 DH。
2. 角度单位：弧度 `rad` 或角度 `deg`。
3. 输入方式：先输入关节数量，或逐行输入直到结束。
4. 每行 DH 参数：`a, alpha, d, theta`。

示例输入：

```text
请选择 DH 类型 [1=standard 标准DH, 2=modified 改进DH]：1
请选择角度单位 [1=弧度/rad, 2=角度/deg]：2
请选择输入方式 [1=先输入关节数量, 2=逐行输入直到结束]：1
请输入关节数量：2

第 1 行 DH 参数：
  a     = 0
  alpha = 90
  d     = 0.4
  theta = 0

第 2 行 DH 参数：
  a     = 0.25
  alpha = 0
  d     = 0
  theta = 45
```

输出矩阵数值会保留 6 位小数。

## 作为模块使用

```python
import math

from dh_transform import dh_to_transformation_matrix, safe_dh_to_transformation_matrix

dh_params = [
    {"a": 0.0, "alpha": math.pi / 2, "d": 0.4, "theta": 0.0},
    {"a": 0.25, "alpha": 0.0, "d": 0.0, "theta": math.pi / 4},
    {"a": 0.2, "alpha": 0.0, "d": 0.0, "theta": -math.pi / 6},
]

matrix, inverse_matrix = dh_to_transformation_matrix(dh_params, dh_type="standard")
print(matrix)
print(inverse_matrix)
```

注意：模块函数 `dh_to_transformation_matrix()` 的角度参数必须使用弧度。只有命令行交互入口会在你选择角度 `deg` 时自动转换。

如果希望函数不抛出异常，而是返回中文错误信息：

```python
result = safe_dh_to_transformation_matrix(dh_params, dh_type="modified")

if result["success"]:
    print(result["matrix"])
    print(result["inverse_matrix"])
else:
    print(result["error"])
```

## 输入格式

可以使用纯数值表：

```python
dh_params = [
    [0.0, 1.57079632679, 0.4, 0.0],
    [0.25, 0.0, 0.0, 0.78539816339],
]
```

也可以使用字典表：

```python
dh_params = [
    {"a": "0.0", "alpha": "1.57079632679", "d": "4e-1", "theta": "0.0"},
    {"a": "0.25", "alpha": "0.0", "d": "0.0", "theta": "7.8539816339e-1"},
]
```

还可以把类型写进输入容器，让 `dh_type="auto"` 自动读取：

```python
dh_params = {
    "dh_type": "standard",
    "params": [
        [0.0, 1.57079632679, 0.4, 0.0],
        [0.25, 0.0, 0.0, 0.78539816339],
    ],
}

matrix, inverse_matrix = dh_to_transformation_matrix(dh_params)
```

## 注意事项

标准 DH 和改进 DH 都常写成 `a, alpha, d, theta` 四列。只靠纯四列数值无法可靠判断采用的是哪一种约定，所以纯数值表需要显式传入 `dh_type="standard"` 或 `dh_type="modified"`。

调用模块函数时，角度参数 `alpha` 和 `theta` 必须使用弧度。直接运行 `python dh_transform.py` 进入交互模式时，可以选择弧度或角度。
