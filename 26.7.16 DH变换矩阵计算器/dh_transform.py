"""
DH 参数齐次变换矩阵计算器。

支持标准 DH 和改进 DH 两种约定，输入角度统一按弧度处理。
"""

from __future__ import annotations

import math
import re
import warnings
from dataclasses import dataclass
from typing import Any, Mapping, Sequence

import numpy as np


PARAMETER_NAMES = ("a", "alpha", "d", "theta")
ANGLE_PARAMETER_NAMES = {"alpha", "theta"}
NUMERIC_PATTERN = re.compile(
    r"^[+-]?(?:(?:\d+(?:\.\d*)?)|(?:\.\d+))(?:[eE][+-]?\d+)?$"
)
TWO_PI = 2.0 * math.pi
ANGLE_TOLERANCE = 1e-12
SINGULAR_TOLERANCE = 1e-10

STANDARD_ALIASES = {
    "standard",
    "standard_dh",
    "classic",
    "classical",
    "std",
    "sdh",
    "标准",
    "标准dh",
    "标准_dh",
}
MODIFIED_ALIASES = {
    "modified",
    "modified_dh",
    "modify",
    "mdh",
    "改进",
    "改进dh",
    "改进_dh",
}
TYPE_KEYS = ("dh_type", "type", "convention", "dh_convention")
PARAM_CONTAINER_KEYS = ("params", "dh_params", "rows", "data", "table")
RADIAN_ALIASES = {"1", "r", "rad", "radian", "radians", "弧度"}
DEGREE_ALIASES = {"2", "d", "deg", "degree", "degrees", "角度", "度"}


class DHParameterError(ValueError):
    """DH 参数输入或矩阵计算失败时抛出的中文异常。"""


@dataclass(frozen=True)
class DHRow:
    """单行 DH 参数。"""

    a: float
    alpha: float
    d: float
    theta: float


def normalize_dh_type(dh_type: Any, dh_params: Any | None = None) -> str:
    """
    归一化 DH 类型。

    纯四列数值表无法可靠自动区分标准 DH 和改进 DH；此时必须显式传入
    ``standard`` 或 ``modified``。
    """

    if dh_type is None or str(dh_type).strip().lower() in {"", "auto", "自动"}:
        detected_type = detect_dh_type(dh_params)
        if detected_type:
            return detected_type

        raise DHParameterError(
            "无法从纯数值 DH 参数表自动识别标准 DH 或改进 DH。"
            "两者都使用 a、alpha、d、theta 四列，但矩阵公式不同。"
            "请显式传入 dh_type='standard' 或 dh_type='modified'，"
            "或在输入字典中提供 dh_type/type/convention 字段。"
        )

    return normalize_dh_type_token(dh_type)


def normalize_dh_type_token(value: Any) -> str:
    """把用户输入的 DH 类型别名归一化为 standard 或 modified。"""

    token = str(value).strip().lower().replace("-", "_").replace(" ", "_")
    if token in STANDARD_ALIASES:
        return "standard"
    if token in MODIFIED_ALIASES:
        return "modified"

    raise DHParameterError(
        f"DH 类型 {value!r} 无效。请使用 'standard'（标准 DH）"
        "或 'modified'（改进 DH）。"
    )


def detect_dh_type(dh_params: Any) -> str | None:
    """从带元数据的输入中尝试识别 DH 类型。"""

    if isinstance(dh_params, Mapping):
        for key in TYPE_KEYS:
            if key in dh_params:
                return normalize_dh_type_token(dh_params[key])

        for key in PARAM_CONTAINER_KEYS:
            if key in dh_params:
                return detect_dh_type(dh_params[key])

    if isinstance(dh_params, Sequence) and not isinstance(dh_params, (str, bytes, bytearray)):
        detected_types: list[str] = []
        for row in dh_params:
            if isinstance(row, Mapping):
                for key in TYPE_KEYS:
                    if key in row:
                        detected_types.append(normalize_dh_type_token(row[key]))
            elif isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)):
                if len(row) == 5:
                    try:
                        detected_types.append(normalize_dh_type_token(row[4]))
                    except DHParameterError:
                        continue

        if detected_types:
            first_type = detected_types[0]
            if any(item != first_type for item in detected_types):
                raise DHParameterError("DH 参数表中存在不一致的 DH 类型标记。")
            return first_type

    return None


def dh_to_transformation_matrix(
    dh_params: Any,
    dh_type: Any = "auto",
    *,
    decimals: int = 6,
    return_warnings: bool = False,
) -> tuple[np.ndarray, np.ndarray] | tuple[np.ndarray, np.ndarray, list[str]]:
    """
    根据 DH 参数计算末端齐次变换矩阵及其逆矩阵。

    Args:
        dh_params: DH 参数表。支持：
            1. ``[[a, alpha, d, theta], ...]``
            2. ``[{"a": ..., "alpha": ..., "d": ..., "theta": ...}, ...]``
            3. ``{"dh_type": "standard", "params": [...]}``
        dh_type: ``standard``、``modified`` 或 ``auto``。
        decimals: 输出保留的小数位数。
        return_warnings: 为 True 时，额外返回警告列表。

    Returns:
        ``(T_0_n, T_0_n_inv)``，均为 4x4 NumPy 数组。

    Raises:
        DHParameterError: 参数缺失、类型错误、角度疑似度制、矩阵不可逆等。
    """

    try:
        if not isinstance(decimals, int) or decimals < 0:
            raise DHParameterError("decimals 必须是非负整数。")

        rows = parse_dh_params(dh_params)
        if not rows:
            raise DHParameterError("DH 参数表为空，至少需要 1 行参数。")

        convention = normalize_dh_type(dh_type, dh_params)
        final_matrix = np.eye(4, dtype=float)

        for row_index, row in enumerate(rows, start=1):
            joint_matrix = build_joint_matrix(row, convention)
            ensure_4x4_matrix(joint_matrix, f"第 {row_index} 行关节变换矩阵")
            final_matrix = final_matrix @ joint_matrix

        ensure_4x4_matrix(final_matrix, "最终齐次变换矩阵")
        inverse_matrix, warning_messages = invert_homogeneous_matrix(final_matrix)

        rounded_matrix = np.round(final_matrix, decimals)
        rounded_inverse = np.round(inverse_matrix, decimals)

        if return_warnings:
            return rounded_matrix, rounded_inverse, warning_messages

        for message in warning_messages:
            warnings.warn(message, RuntimeWarning, stacklevel=2)

        return rounded_matrix, rounded_inverse

    except DHParameterError:
        raise
    except (TypeError, ValueError, np.linalg.LinAlgError) as error:
        raise DHParameterError(f"DH 矩阵计算失败：{error}") from error
    except Exception as error:
        raise DHParameterError(f"DH 矩阵计算出现未知错误：{error}") from error


def safe_dh_to_transformation_matrix(
    dh_params: Any,
    dh_type: Any = "auto",
    *,
    decimals: int = 6,
) -> dict[str, Any]:
    """
    安全包装函数：不向外抛异常，返回包含成功状态或中文错误信息的字典。
    """

    try:
        matrix, inverse_matrix, warning_messages = dh_to_transformation_matrix(
            dh_params,
            dh_type,
            decimals=decimals,
            return_warnings=True,
        )
        return {
            "success": True,
            "matrix": matrix,
            "inverse_matrix": inverse_matrix,
            "warnings": warning_messages,
        }
    except DHParameterError as error:
        return {"success": False, "error": str(error)}
    except Exception as error:
        return {"success": False, "error": f"未知错误：{error}"}


def parse_dh_params(dh_params: Any) -> list[DHRow]:
    """解析 DH 参数表并逐项校验。"""

    raw_rows = extract_raw_rows(dh_params)
    parsed_rows: list[DHRow] = []

    for row_index, row in enumerate(raw_rows, start=1):
        values = extract_row_values(row, row_index)
        parsed_rows.append(
            DHRow(
                a=parse_numeric_value(values["a"], row_index, "a"),
                alpha=parse_numeric_value(values["alpha"], row_index, "alpha"),
                d=parse_numeric_value(values["d"], row_index, "d"),
                theta=parse_numeric_value(values["theta"], row_index, "theta"),
            )
        )

    return parsed_rows


def extract_raw_rows(dh_params: Any) -> list[Any]:
    """把不同输入容器归一化为行列表。"""

    if isinstance(dh_params, Mapping):
        if all(name in dh_params for name in PARAMETER_NAMES):
            return [dh_params]

        for key in PARAM_CONTAINER_KEYS:
            if key in dh_params:
                return extract_raw_rows(dh_params[key])

        raise DHParameterError(
            "DH 参数字典缺少 params/dh_params/rows/data/table 容器字段，"
            "或缺少 a、alpha、d、theta 四个参数。"
        )

    if isinstance(dh_params, np.ndarray):
        array = np.asarray(dh_params, dtype=object)
        if array.ndim == 1:
            if len(array) == 4:
                return [array.tolist()]
            raise DHParameterError(
                f"一维 NumPy DH 参数必须包含 4 个值，当前为 {len(array)} 个。"
            )
        if array.ndim == 2:
            if array.shape[1] != 4:
                raise DHParameterError(
                    f"二维 NumPy DH 参数每行必须包含 4 个值，当前列数为 {array.shape[1]}。"
                )
            return array.tolist()
        raise DHParameterError("NumPy DH 参数数组必须是一维或二维数组。")

    if isinstance(dh_params, Sequence) and not isinstance(dh_params, (str, bytes, bytearray)):
        rows = list(dh_params)
        if not rows:
            return []

        if is_single_sequence_row(rows):
            return [rows]

        return rows

    raise DHParameterError("DH 参数表必须是列表、元组、NumPy 数组或字典。")


def is_single_sequence_row(value: Sequence[Any]) -> bool:
    """判断一段序列是否表示单行 DH 参数。"""

    if len(value) != 4:
        return False

    return all(not isinstance(item, (Mapping, list, tuple, np.ndarray)) for item in value)


def extract_row_values(row: Any, row_index: int) -> dict[str, Any]:
    """从单行输入中提取 a、alpha、d、theta。"""

    if isinstance(row, Mapping):
        normalized = {str(key).strip().lower(): value for key, value in row.items()}
        missing = [name for name in PARAMETER_NAMES if name not in normalized]
        if missing:
            raise DHParameterError(
                f"第 {row_index} 行缺少参数：{', '.join(missing)}。"
            )
        return {name: normalized[name] for name in PARAMETER_NAMES}

    if isinstance(row, np.ndarray):
        row = row.tolist()

    if isinstance(row, Sequence) and not isinstance(row, (str, bytes, bytearray)):
        if len(row) == 5:
            normalize_dh_type_token(row[4])
            row = row[:4]
        elif len(row) != 4:
            raise DHParameterError(
                f"第 {row_index} 行参数数量错误：需要 4 个参数 "
                f"(a, alpha, d, theta)，当前为 {len(row)} 个。"
            )
        return dict(zip(PARAMETER_NAMES, row))

    raise DHParameterError(
        f"第 {row_index} 行数据格式无效，应为字典或长度为 4 的序列。"
    )


def parse_numeric_value(value: Any, row_index: int, param_name: str) -> float:
    """严格解析整数、浮点数和科学计数法字符串。"""

    if value is None:
        raise DHParameterError(f"第 {row_index} 行参数 {param_name} 缺失。")

    if isinstance(value, bool):
        raise DHParameterError(
            f"第 {row_index} 行参数 {param_name}={value!r} 无效，布尔值不是数值参数。"
        )

    if isinstance(value, (int, float, np.integer, np.floating)):
        numeric_value = float(value)
    elif isinstance(value, str):
        raw_value = value.strip()
        if not raw_value:
            raise DHParameterError(f"第 {row_index} 行参数 {param_name} 为空。")
        if param_name in ANGLE_PARAMETER_NAMES and contains_degree_unit(raw_value):
            raise DHParameterError(
                f"第 {row_index} 行角度参数 {param_name}={value!r} 疑似使用度制。"
                "本程序只接受弧度，请改为弧度值后再输入。"
            )
        if not NUMERIC_PATTERN.fullmatch(raw_value):
            raise DHParameterError(
                f"第 {row_index} 行参数 {param_name}={value!r} 不是有效数值。"
                "仅支持整数、浮点数和科学计数法，例如 0、1.57、-2.5e-3。"
            )
        numeric_value = float(raw_value)
    else:
        raise DHParameterError(
            f"第 {row_index} 行参数 {param_name}={value!r} 类型无效，"
            "仅支持整数、浮点数和科学计数法字符串。"
        )

    if not math.isfinite(numeric_value):
        raise DHParameterError(
            f"第 {row_index} 行参数 {param_name}={value!r} 不是有限数值。"
        )

    if param_name in ANGLE_PARAMETER_NAMES and abs(numeric_value) > TWO_PI + ANGLE_TOLERANCE:
        raise DHParameterError(
            f"第 {row_index} 行角度参数 {param_name}={value!r} 超出弧度合理范围 "
            "[-2π, 2π]，疑似输入了角度制。请使用弧度。"
        )

    return numeric_value


def contains_degree_unit(value: str) -> bool:
    """检测字符串中是否出现度制单位。"""

    lowered = value.lower()
    return "°" in value or "deg" in lowered or "degree" in lowered or "度" in value


def build_joint_matrix(row: DHRow, convention: str) -> np.ndarray:
    """按指定 DH 约定计算单个关节的 4x4 变换矩阵。"""

    if convention == "standard":
        return standard_dh_matrix(row.a, row.alpha, row.d, row.theta)
    if convention == "modified":
        return modified_dh_matrix(row.a, row.alpha, row.d, row.theta)

    raise DHParameterError(f"内部错误：未知 DH 类型 {convention!r}。")


def standard_dh_matrix(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """
    标准 DH 矩阵：RotZ(theta) * TransZ(d) * TransX(a) * RotX(alpha)。
    """

    ct = math.cos(theta)
    st = math.sin(theta)
    ca = math.cos(alpha)
    sa = math.sin(alpha)

    return np.array(
        [
            [ct, -st * ca, st * sa, a * ct],
            [st, ct * ca, -ct * sa, a * st],
            [0.0, sa, ca, d],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def modified_dh_matrix(a: float, alpha: float, d: float, theta: float) -> np.ndarray:
    """
    改进 DH 矩阵：RotX(alpha) * TransX(a) * RotZ(theta) * TransZ(d)。
    """

    ct = math.cos(theta)
    st = math.sin(theta)
    ca = math.cos(alpha)
    sa = math.sin(alpha)

    return np.array(
        [
            [ct, -st, 0.0, a],
            [st * ca, ct * ca, -sa, -d * sa],
            [st * sa, ct * sa, ca, d * ca],
            [0.0, 0.0, 0.0, 1.0],
        ],
        dtype=float,
    )


def ensure_4x4_matrix(matrix: np.ndarray, matrix_name: str) -> None:
    """校验矩阵维度和有限性。"""

    if not isinstance(matrix, np.ndarray):
        raise DHParameterError(f"{matrix_name} 不是 NumPy 数组。")
    if matrix.shape != (4, 4):
        raise DHParameterError(f"{matrix_name} 维度错误：需要 4x4，当前为 {matrix.shape}。")
    if not np.all(np.isfinite(matrix)):
        raise DHParameterError(f"{matrix_name} 包含 NaN 或无穷大。")


def invert_homogeneous_matrix(matrix: np.ndarray) -> tuple[np.ndarray, list[str]]:
    """计算齐次变换矩阵逆矩阵，并返回数值警告。"""

    ensure_4x4_matrix(matrix, "待求逆齐次变换矩阵")

    warning_messages: list[str] = []
    determinant = float(np.linalg.det(matrix))
    rotation = matrix[:3, :3]
    orthogonality_error = float(np.linalg.norm(rotation.T @ rotation - np.eye(3), ord=np.inf))
    rotation_determinant = float(np.linalg.det(rotation))

    if abs(determinant) < SINGULAR_TOLERANCE:
        warning_messages.append("警告：检测到矩阵接近奇异，逆矩阵可能不准确。")
        inverse_matrix = np.linalg.inv(matrix)
        return inverse_matrix, warning_messages

    if abs(rotation_determinant) < SINGULAR_TOLERANCE or orthogonality_error > 1e-8:
        warning_messages.append(
            "警告：旋转矩阵数值误差较大或接近奇异，逆矩阵可能不准确。"
        )
        inverse_matrix = np.linalg.inv(matrix)
        return inverse_matrix, warning_messages

    inverse_matrix = np.eye(4, dtype=float)
    inverse_matrix[:3, :3] = rotation.T
    inverse_matrix[:3, 3] = -rotation.T @ matrix[:3, 3]
    return inverse_matrix, warning_messages


def format_matrix(matrix: np.ndarray) -> str:
    """按 6 位小数格式化矩阵，便于命令行查看。"""

    return np.array2string(matrix, precision=6, suppress_small=False)


def parse_interactive_float(raw_value: str, field_name: str) -> float:
    """解析交互式输入中的单个数值。"""

    value = raw_value.strip()
    if not value:
        raise DHParameterError(f"{field_name} 不能为空。")
    if not NUMERIC_PATTERN.fullmatch(value):
        raise DHParameterError(
            f"{field_name}={raw_value!r} 不是有效数值。"
            "仅支持整数、浮点数和科学计数法，例如 0、1.57、-2.5e-3。"
        )

    number = float(value)
    if not math.isfinite(number):
        raise DHParameterError(f"{field_name} 必须是有限数值。")

    return number


def prompt_choice(prompt: str, valid_aliases: Mapping[str, str]) -> str:
    """循环读取交互式选项，直到用户输入有效别名。"""

    while True:
        user_input = input(prompt).strip().lower().replace("-", "_").replace(" ", "_")
        if user_input in valid_aliases:
            return valid_aliases[user_input]
        print("输入无效，请重新输入。")


def prompt_positive_int(prompt: str) -> int:
    """读取正整数。"""

    while True:
        user_input = input(prompt).strip()
        if user_input.isdigit() and int(user_input) > 0:
            return int(user_input)
        print("输入无效，请输入大于 0 的整数。")


def prompt_float(prompt: str, field_name: str) -> float:
    """读取一个浮点数。"""

    while True:
        try:
            return parse_interactive_float(input(prompt), field_name)
        except DHParameterError as error:
            print(error)


def prompt_continue() -> bool:
    """询问是否继续输入下一行。"""

    answer = input("是否继续输入下一行？[y/N]：").strip().lower()
    return answer in {"y", "yes", "是", "继续"}


def convert_angle_to_radian(value: float, unit: str) -> float:
    """按交互选择的单位把角度参数转换为弧度。"""

    if unit == "degree":
        return math.radians(value)
    return value


def collect_interactive_dh_params() -> tuple[list[list[float]], str, str]:
    """通过命令行交互收集 DH 类型、角度单位和参数表。"""

    dh_type_aliases = {alias: "standard" for alias in STANDARD_ALIASES}
    dh_type_aliases.update({alias: "modified" for alias in MODIFIED_ALIASES})
    dh_type_aliases.update({"1": "standard", "2": "modified"})

    unit_aliases = {alias: "radian" for alias in RADIAN_ALIASES}
    unit_aliases.update({alias: "degree" for alias in DEGREE_ALIASES})

    print("DH 变换矩阵计算器")
    print("每行参数顺序：a, alpha, d, theta")
    print("a 和 d 使用你的长度单位；alpha 和 theta 使用下方选择的角度单位。")
    print()

    dh_type = prompt_choice(
        "请选择 DH 类型 [1=standard 标准DH, 2=modified 改进DH]：",
        dh_type_aliases,
    )
    angle_unit = prompt_choice(
        "请选择角度单位 [1=弧度/rad, 2=角度/deg]：",
        unit_aliases,
    )

    use_fixed_count = prompt_choice(
        "请选择输入方式 [1=先输入关节数量, 2=逐行输入直到结束]：",
        {"1": "fixed", "2": "until_done"},
    )

    row_count = prompt_positive_int("请输入关节数量：") if use_fixed_count == "fixed" else None
    dh_params: list[list[float]] = []
    row_index = 1

    while row_count is None or row_index <= row_count:
        print(f"\n第 {row_index} 行 DH 参数：")
        a = prompt_float("  a     = ", f"第 {row_index} 行 a")
        alpha = prompt_float("  alpha = ", f"第 {row_index} 行 alpha")
        d = prompt_float("  d     = ", f"第 {row_index} 行 d")
        theta = prompt_float("  theta = ", f"第 {row_index} 行 theta")

        dh_params.append(
            [
                a,
                convert_angle_to_radian(alpha, angle_unit),
                d,
                convert_angle_to_radian(theta, angle_unit),
            ]
        )

        row_index += 1
        if row_count is None and not prompt_continue():
            break

    return dh_params, dh_type, angle_unit


def main() -> None:
    """命令行交互入口。"""

    try:
        dh_params, dh_type, angle_unit = collect_interactive_dh_params()
    except (EOFError, KeyboardInterrupt):
        print("\n已取消输入。")
        return

    result = safe_dh_to_transformation_matrix(dh_params, dh_type=dh_type)
    if not result["success"]:
        print(result["error"])
        return

    unit_label = "角度制，已转换为弧度" if angle_unit == "degree" else "弧度"
    print(f"\nDH 类型：{dh_type}")
    print(f"角度单位：{unit_label}")
    print("最终齐次变换矩阵 T_0_n：")
    print(format_matrix(result["matrix"]))
    print("\n逆矩阵 T_0_n_inv：")
    print(format_matrix(result["inverse_matrix"]))

    for message in result["warnings"]:
        print(message)


if __name__ == "__main__":
    main()
