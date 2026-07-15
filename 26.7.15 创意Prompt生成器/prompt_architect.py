# 运行前请先安装第三方库：
  # pip install streamlit openai

import json
import os
import re
from typing import Dict, List, Optional, Tuple

import streamlit as st
from openai import APIConnectionError, APIError, APITimeoutError, AuthenticationError, OpenAI


APP_TITLE = "智能提示词工程师"
APP_SUBTITLE = "输入粗想法，AI帮你结构化"
ANSWER_KEY_PREFIX = "answer_"
CUSTOM_PROVIDER_NAME = "自定义 OpenAI 兼容"

API_KEY_SECRET_NAMES = ("OPENAI_API_KEY", "openai_api_key", "api_key")
API_KEY_ENV_NAMES = ("OPENAI_API_KEY", "OPENAI_KEY", "CODEX_API_KEY")
API_KEY_NESTED_SECRET_NAMES = (("openai", "api_key"), ("openai", "OPENAI_API_KEY"))
BASE_URL_SECRET_NAMES = ("OPENAI_BASE_URL", "openai_base_url", "base_url")
BASE_URL_ENV_NAMES = ("OPENAI_BASE_URL", "OPENAI_API_BASE")
BASE_URL_NESTED_SECRET_NAMES = (("openai", "base_url"), ("openai", "OPENAI_BASE_URL"))

PROVIDER_CONFIGS = {
    "OpenAI": {
        "default_model": "gpt-4o-mini",
        "model_options": ("gpt-4o-mini", "gpt-4.1-mini", "gpt-4o", "gpt-4.1"),
        "default_base_url": "",
        "api_key_secret_names": API_KEY_SECRET_NAMES,
        "api_key_env_names": API_KEY_ENV_NAMES,
        "api_key_nested_secret_names": API_KEY_NESTED_SECRET_NAMES,
        "base_url_secret_names": BASE_URL_SECRET_NAMES,
        "base_url_env_names": BASE_URL_ENV_NAMES,
        "base_url_nested_secret_names": BASE_URL_NESTED_SECRET_NAMES,
    },
    "DeepSeek": {
        "default_model": "deepseek-chat",
        "model_options": ("deepseek-chat", "deepseek-reasoner"),
        "default_base_url": "https://api.deepseek.com",
        "api_key_secret_names": ("DEEPSEEK_API_KEY", "deepseek_api_key", "api_key"),
        "api_key_env_names": ("DEEPSEEK_API_KEY", "DEEPSEEK_KEY"),
        "api_key_nested_secret_names": (("deepseek", "api_key"), ("deepseek", "DEEPSEEK_API_KEY")),
        "base_url_secret_names": ("DEEPSEEK_BASE_URL", "deepseek_base_url", "base_url"),
        "base_url_env_names": ("DEEPSEEK_BASE_URL",),
        "base_url_nested_secret_names": (("deepseek", "base_url"), ("deepseek", "DEEPSEEK_BASE_URL")),
    },
    CUSTOM_PROVIDER_NAME: {
        "default_model": "",
        "model_options": (),
        "default_base_url": "",
        "api_key_secret_names": ("LLM_API_KEY", "MODEL_API_KEY", "OPENAI_API_KEY", "api_key"),
        "api_key_env_names": ("LLM_API_KEY", "MODEL_API_KEY", "OPENAI_API_KEY"),
        "api_key_nested_secret_names": (("llm", "api_key"), ("model", "api_key"), ("openai", "api_key")),
        "base_url_secret_names": ("LLM_BASE_URL", "MODEL_BASE_URL", "OPENAI_BASE_URL", "base_url"),
        "base_url_env_names": ("LLM_BASE_URL", "MODEL_BASE_URL", "OPENAI_BASE_URL", "OPENAI_API_BASE"),
        "base_url_nested_secret_names": (("llm", "base_url"), ("model", "base_url"), ("openai", "base_url")),
    },
}

QUESTION_SYSTEM_PROMPT = (
    "你是一名顶级的产品经理。根据用户提出的原始需求，生成 5 个极其关键、"
    "能大幅提升代码质量的具体问题。问题需覆盖：数据源/输入格式、性能要求、"
    "使用场景、异常处理偏好、输出格式。请以纯 JSON 数组格式返回，"
    '如 ["问题1", "问题2", ...]。'
)

FINAL_PROMPT_SYSTEM_PROMPT = """
你是一名资深 Prompt Architect，擅长把模糊需求转化为高质量、可执行、结构清晰的 AI 提示词。

请根据用户原始需求，以及用户对 5 个追问的回答，生成一段结构化的终极 Prompt。

必须严格包含以下 4 个段落，且段落标题必须保持一致：
1. **角色设定**：根据需求自动分配专家角色。
2. **任务复述与拆解**：用 3 个分步骤复述任务。
3. **输出格式与约束**：明确代码必须包含异常捕获，禁止使用危险函数。
4. **边界条件**：指出该任务最容易踩坑的地方，并提醒 AI 注意。

要求：
- 使用中文输出。
- 内容具体、可执行，避免空泛描述。
- 不要输出 JSON。
- 不要添加上述 4 个段落之外的额外标题。
""".strip()


def init_page() -> None:
    """初始化页面配置和自定义样式。"""
    st.set_page_config(
        page_title=APP_TITLE,
        page_icon="🧠",
        layout="wide",
        initial_sidebar_state="expanded",
    )

    st.markdown(
        """
        <style>
        .main .block-container {
            max-width: 1180px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }

        .app-subtitle {
            color: #5f6b7a;
            font-size: 1.08rem;
            margin-top: -0.6rem;
            margin-bottom: 1.8rem;
        }

        div.stButton > button {
            border-radius: 8px;
            border: 0;
            font-weight: 700;
            min-height: 2.75rem;
            transition: all 0.16s ease-in-out;
        }

        div.stButton > button:hover {
            transform: translateY(-1px);
            filter: brightness(0.96);
        }

        div.stButton > button[kind="primary"] {
            background: #16a34a;
            color: #ffffff;
        }

        div.stButton > button[kind="secondary"] {
            background: #2563eb;
            color: #ffffff;
        }

        textarea {
            font-size: 1rem !important;
            line-height: 1.55 !important;
        }

        .stTextInput input {
            min-height: 2.75rem;
        }
        </style>
        """,
        unsafe_allow_html=True,
    )


def init_state() -> None:
    """初始化会话状态，避免页面刷新后丢失中间结果。"""
    default_values = {
        "questions": [],
        "answers": {},
        "final_prompt": "",
        "last_error": "",
        "raw_requirement": "",
    }

    for key, value in default_values.items():
        if key not in st.session_state:
            st.session_state[key] = value


def read_streamlit_secret(name: str) -> str:
    """安全读取 Streamlit secrets，未配置时返回空字符串。"""
    try:
        value = st.secrets.get(name, "")
    except (AttributeError, FileNotFoundError, KeyError):
        return ""

    return str(value).strip() if value else ""


def read_nested_streamlit_secret(path: Tuple[str, str]) -> str:
    """读取类似 st.secrets['openai']['api_key'] 的嵌套配置。"""
    section_name, key_name = path

    try:
        section = st.secrets.get(section_name, {})
        value = section.get(key_name, "") if hasattr(section, "get") else ""
    except (AttributeError, FileNotFoundError, KeyError):
        return ""

    return str(value).strip() if value else ""


def get_first_streamlit_secret(names: Tuple[str, ...], nested_names: Tuple[Tuple[str, str], ...]) -> str:
    """按优先级读取第一个可用的 Streamlit secret。"""
    for name in names:
        value = read_streamlit_secret(name)
        if value:
            return value

    for nested_name in nested_names:
        value = read_nested_streamlit_secret(nested_name)
        if value:
            return value

    return ""


def get_first_env_value(names: Tuple[str, ...]) -> str:
    """按优先级读取第一个可用环境变量。"""
    for name in names:
        value = os.getenv(name, "").strip()
        if value:
            return value

    return ""


def resolve_api_key(manual_api_key: str, provider_config: Dict[str, object]) -> Tuple[str, str]:
    """解析 API Key 来源，侧边栏手动输入优先。"""
    if manual_api_key.strip():
        return manual_api_key.strip(), "侧边栏输入"

    secret_value = get_first_streamlit_secret(
        provider_config["api_key_secret_names"],
        provider_config["api_key_nested_secret_names"],
    )
    if secret_value:
        return secret_value, "Streamlit secrets"

    env_value = get_first_env_value(provider_config["api_key_env_names"])
    if env_value:
        return env_value, "环境变量"

    return "", "未配置"


def resolve_base_url(manual_base_url: str, provider_config: Dict[str, object]) -> Tuple[str, str]:
    """解析可选 Base URL，适配 OpenAI 兼容网关。"""
    if manual_base_url.strip():
        return manual_base_url.strip(), "侧边栏输入"

    secret_value = get_first_streamlit_secret(
        provider_config["base_url_secret_names"],
        provider_config["base_url_nested_secret_names"],
    )
    if secret_value:
        return secret_value, "Streamlit secrets"

    env_value = get_first_env_value(provider_config["base_url_env_names"])
    if env_value:
        return env_value, "环境变量"

    default_base_url = str(provider_config.get("default_base_url", "")).strip()
    if default_base_url:
        return default_base_url, "服务商默认"

    return "", "默认 OpenAI API"


def resolve_model(selected_model: str, custom_model: str, provider_config: Dict[str, object]) -> str:
    """解析最终使用的模型名称。"""
    if custom_model.strip():
        return custom_model.strip()

    if selected_model.strip():
        return selected_model.strip()

    return str(provider_config.get("default_model", "")).strip()


def mask_secret(secret: str) -> str:
    """只展示密钥首尾片段，避免泄露完整凭证。"""
    if not secret:
        return ""

    if len(secret) <= 10:
        return "*" * len(secret)

    return f"{secret[:6]}...{secret[-4:]}"


def build_client(api_key: str, base_url: str = "") -> OpenAI:
    """根据解析后的 API Key 和可选 Base URL 初始化 OpenAI 客户端。"""
    client_kwargs = {
        "api_key": api_key,
        "timeout": 30.0,
        "max_retries": 1,
    }

    if base_url.strip():
        client_kwargs["base_url"] = base_url.strip()

    return OpenAI(**client_kwargs)


def show_api_error(message: str) -> None:
    """在页面顶部展示 API 错误。"""
    st.session_state.last_error = message


def clear_api_error() -> None:
    """清除旧错误，避免误导用户。"""
    st.session_state.last_error = ""


def reset_answer_state(max_count: int = 5) -> None:
    """清空追问答案，避免新一轮问题复用旧输入。"""
    st.session_state.answers = {}

    for index in range(1, max_count + 1):
        st.session_state.pop(f"{ANSWER_KEY_PREFIX}{index}", None)


def normalize_api_error(error: Exception) -> str:
    """把不同类型的 OpenAI 异常转换为用户可读信息。"""
    if isinstance(error, AuthenticationError):
        return "API Key 无效或权限不足，请检查侧边栏输入。"

    if isinstance(error, APITimeoutError):
        return "请求超时，请稍后重试或检查网络连接。"

    if isinstance(error, APIConnectionError):
        return "网络连接失败，请检查代理、网络或 OpenAI 服务可用性。"

    if isinstance(error, APIError):
        return f"OpenAI 服务返回错误：{error}"

    return str(error)


def extract_json_array(raw_text: str) -> List[str]:
    """从模型返回内容中解析 JSON 数组，并校验问题数量。"""
    cleaned_text = raw_text.strip()

    if cleaned_text.startswith("```"):
        cleaned_text = re.sub(
            r"^```(?:json)?\s*|\s*```$",
            "",
            cleaned_text,
            flags=re.IGNORECASE,
        ).strip()

    try:
        parsed_data = json.loads(cleaned_text)
    except json.JSONDecodeError:
        matched = re.search(r"\[[\s\S]*\]", cleaned_text)
        if not matched:
            raise ValueError("模型未返回有效的 JSON 数组。")
        parsed_data = json.loads(matched.group(0))

    if isinstance(parsed_data, dict):
        for key in ("questions", "问题", "items", "data"):
            if isinstance(parsed_data.get(key), list):
                parsed_data = parsed_data[key]
                break

    if not isinstance(parsed_data, list):
        raise ValueError("模型返回内容不是 JSON 数组。")

    questions = [str(item).strip() for item in parsed_data if str(item).strip()]

    if len(questions) < 5:
        raise ValueError("模型返回的问题不足 5 个。")

    return questions[:5]


def call_openai(client: OpenAI, model_name: str, system_prompt: str, user_prompt: str) -> str:
    """统一封装 OpenAI 调用，便于集中处理异常。"""
    response = client.chat.completions.create(
        model=model_name,
        messages=[
            {"role": "system", "content": system_prompt},
            {"role": "user", "content": user_prompt},
        ],
        temperature=0.35,
    )

    content = response.choices[0].message.content

    if not content or not content.strip():
        raise ValueError("模型返回内容为空。")

    return content.strip()


def generate_questions(
    api_key: str,
    base_url: str,
    model_name: str,
    raw_requirement: str,
) -> Optional[List[str]]:
    """第一轮 AI 交互：根据原始需求生成 5 个关键追问。"""
    try:
        client = build_client(api_key, base_url)
        raw_result = call_openai(
            client=client,
            model_name=model_name,
            system_prompt=QUESTION_SYSTEM_PROMPT,
            user_prompt=f"用户原始需求：{raw_requirement}",
        )
        return extract_json_array(raw_result)
    except Exception as error:
        show_api_error(f"API 调用失败：{normalize_api_error(error)}")
        return None


def build_final_user_prompt(raw_requirement: str, questions: List[str], answers: Dict[str, str]) -> str:
    """组织第二轮模型调用所需的用户上下文。"""
    qa_lines = []

    for index, question in enumerate(questions, start=1):
        answer = answers.get(f"answer_{index}", "").strip()
        qa_lines.append(f"Q{index}. {question}\nA{index}. {answer or '用户未填写'}")

    return f"""
用户原始需求：
{raw_requirement}

用户对追问的回答：
{chr(10).join(qa_lines)}

请基于以上信息生成终极 Prompt。
""".strip()


def generate_final_prompt(
    api_key: str,
    base_url: str,
    model_name: str,
    raw_requirement: str,
    questions: List[str],
    answers: Dict[str, str],
) -> Optional[str]:
    """第三轮 AI 交互：整合原始需求和追问回答，生成结构化黄金 Prompt。"""
    try:
        client = build_client(api_key, base_url)
        user_prompt = build_final_user_prompt(raw_requirement, questions, answers)
        return call_openai(
            client=client,
            model_name=model_name,
            system_prompt=FINAL_PROMPT_SYSTEM_PROMPT,
            user_prompt=user_prompt,
        )
    except Exception as error:
        show_api_error(f"API 调用失败：{normalize_api_error(error)}")
        return None


def validate_basic_inputs(api_key: str, model_name: str, raw_requirement: str) -> Tuple[bool, str]:
    """校验 API Key、模型名和原始需求。"""
    if not api_key.strip():
        return False, "请先在侧边栏输入 API Key，或配置对应服务商的环境变量 / Streamlit secrets。"

    if not model_name.strip():
        return False, "请先在侧边栏选择或输入模型名称。"

    if not raw_requirement.strip():
        return False, "请先输入你的原始需求。"

    return True, ""


def render_sidebar() -> Tuple[str, str, str, str]:
    """渲染侧边栏配置区。"""
    with st.sidebar:
        st.header("配置")
        provider_name = st.selectbox(
            "模型服务商",
            options=list(PROVIDER_CONFIGS.keys()),
            index=0,
            help="DeepSeek 和大多数兼容服务都可以通过 openai 库的 Chat Completions 接口调用。",
        )
        provider_config = PROVIDER_CONFIGS[provider_name]
        model_options = provider_config["model_options"]

        if model_options:
            selected_model = st.selectbox(
                "模型",
                options=model_options,
                index=0,
            )
        else:
            selected_model = ""

        custom_model = st.text_input(
            "自定义模型名（可选）",
            placeholder=str(provider_config.get("default_model", "")) or "例如：qwen-plus",
            help="填写后会覆盖上方模型选择，用于接入其他兼容模型。",
        )
        manual_api_key = st.text_input(
            "API Key（可选）",
            type="password",
            placeholder="sk-... / deepseek-...",
            help="留空时会自动读取当前服务商对应的 Streamlit secrets 或环境变量。侧边栏输入优先级最高。",
        )
        manual_base_url = st.text_input(
            "Base URL（可选）",
            placeholder=str(provider_config.get("default_base_url", "")) or "https://api.openai.com/v1",
            help="如果使用 OpenAI 兼容网关，可在这里填写接口地址；留空则使用当前服务商默认值。",
        )

        api_key, api_key_source = resolve_api_key(manual_api_key, provider_config)
        base_url, base_url_source = resolve_base_url(manual_base_url, provider_config)
        model_name = resolve_model(selected_model, custom_model, provider_config)

        st.divider()
        st.caption(f"当前服务商：{provider_name}")
        st.caption(f"当前模型：{model_name or '未配置'}")
        st.caption(f"密钥来源：{api_key_source}")

        if api_key:
            st.caption(f"已加载密钥：{mask_secret(api_key)}")
        else:
            st.warning("未检测到 API Key。")

        if base_url:
            st.caption(f"Base URL：{base_url_source} / {base_url}")
        else:
            st.caption("Base URL：默认 OpenAI API")

        with st.expander("本地自动读取方式"):
            st.code(
                "PowerShell 临时设置：\n"
                "$env:OPENAI_API_KEY=\"你的 API Key\"\n\n"
                "DeepSeek 临时设置：\n"
                "$env:DEEPSEEK_API_KEY=\"你的 DeepSeek API Key\"\n\n"
                "自定义兼容服务：\n"
                "$env:LLM_API_KEY=\"你的 API Key\"\n"
                "$env:LLM_BASE_URL=\"https://example.com/v1\"\n\n"
                "启动应用：\n"
                "streamlit run prompt_architect.py\n\n"
                "Streamlit secrets 示例：\n"
                "[openai]\n"
                "api_key=\"你的 API Key\"\n"
                "base_url=\"https://api.openai.com/v1\"\n\n"
                "[deepseek]\n"
                "api_key=\"你的 DeepSeek API Key\"\n"
                "base_url=\"https://api.deepseek.com\"",
                language="powershell",
            )

    return api_key, base_url, model_name, provider_name


def render_header() -> None:
    """渲染页面标题区域。"""
    st.title(f"🧠 {APP_TITLE}")
    st.markdown(f"<div class='app-subtitle'>{APP_SUBTITLE}</div>", unsafe_allow_html=True)


def render_question_inputs(questions: List[str]) -> Dict[str, str]:
    """将 5 个问题渲染为独立文本输入框。"""
    answers = {}

    st.subheader("补充关键信息")

    for index, question in enumerate(questions, start=1):
        key = f"{ANSWER_KEY_PREFIX}{index}"

        if key not in st.session_state:
            st.session_state[key] = st.session_state.answers.get(key, "")

        answers[key] = st.text_input(
            label=f"Q{index}. {question}",
            key=key,
            placeholder="请填写你的具体偏好或限制条件",
        )

    st.session_state.answers = answers
    return answers


def render_final_prompt(final_prompt: str) -> None:
    """在屏幕底部展示最终 Prompt，并提供复制入口。"""
    st.divider()
    st.subheader("终极 Prompt")

    code_col, button_col = st.columns([0.86, 0.14], vertical_alignment="top")

    with code_col:
        st.text_area(
            label="生成结果",
            value=final_prompt,
            height=360,
            label_visibility="collapsed",
        )
        st.code(final_prompt, language="markdown")

    with button_col:
        copied = st.button("一键复制", type="secondary", use_container_width=True)

        if copied:
            st.success("请点击代码框右上角复制图标完成复制。")


def main() -> None:
    """应用入口函数。"""
    init_page()
    init_state()

    api_key, base_url, model_name, provider_name = render_sidebar()

    left_space, center_col, right_space = st.columns([0.1, 0.8, 0.1])

    with center_col:
        render_header()

        raw_requirement = st.text_area(
            label="输入你的原始需求（例如：帮我写一个爬虫）",
            height=180,
            placeholder="例如：帮我写一个爬虫，抓取网页上的招聘信息并保存成 Excel。",
            value=st.session_state.raw_requirement,
            key="raw_requirement_input",
        )
        st.session_state.raw_requirement = raw_requirement

        error_placeholder = st.empty()

        if st.session_state.last_error:
            error_placeholder.error(st.session_state.last_error)

        dig_button = st.button(
            "挖掘深层需求",
            type="secondary",
            use_container_width=True,
        )

        if dig_button:
            clear_api_error()
            error_placeholder.empty()
            is_valid, error_message = validate_basic_inputs(api_key, model_name, raw_requirement)

            if not is_valid:
                show_api_error(f"API 调用失败：{error_message}")
                error_placeholder.error(st.session_state.last_error)
                st.stop()

            with st.spinner("正在分析需求并生成关键问题..."):
                questions = generate_questions(api_key, base_url, model_name, raw_requirement)

            if questions:
                st.session_state.questions = questions
                reset_answer_state()
                st.session_state.final_prompt = ""
                clear_api_error()
                st.rerun()

            if st.session_state.last_error:
                error_placeholder.error(st.session_state.last_error)
            else:
                error_placeholder.warning("没有生成问题，请稍后重试。")
            st.stop()

        if st.session_state.questions:
            answers = render_question_inputs(st.session_state.questions)

            generate_button = st.button(
                "✨ 生成终极 Prompt",
                type="primary",
                use_container_width=True,
            )

            if generate_button:
                clear_api_error()
                error_placeholder.empty()
                is_valid, error_message = validate_basic_inputs(api_key, model_name, raw_requirement)

                if not is_valid:
                    show_api_error(f"API 调用失败：{error_message}")
                    error_placeholder.error(st.session_state.last_error)
                    st.stop()

                with st.spinner("正在生成结构化终极 Prompt..."):
                    final_prompt = generate_final_prompt(
                        api_key=api_key,
                        base_url=base_url,
                        model_name=model_name,
                        raw_requirement=raw_requirement,
                        questions=st.session_state.questions,
                        answers=answers,
                    )

                if final_prompt:
                    st.session_state.final_prompt = final_prompt
                    clear_api_error()
                    st.rerun()

                if st.session_state.last_error:
                    error_placeholder.error(st.session_state.last_error)
                else:
                    error_placeholder.warning("没有生成终极 Prompt，请稍后重试。")
                st.stop()

        if st.session_state.final_prompt:
            render_final_prompt(st.session_state.final_prompt)


if __name__ == "__main__":
    main()
