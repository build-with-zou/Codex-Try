# 创意 Prompt 生成器

这是一个用 Streamlit 做的 Prompt 生成小工具。它适合把一个粗略、好玩或者偏恶搞的想法，整理成更完整、更可执行的结构化 Prompt，也可以用于普通创意或代码需求的 Prompt 打磨。

## 工作流程

1. 输入原始想法或需求。
2. 应用调用模型生成 5 个关键追问。
3. 用户补充追问答案，明确使用场景、输入输出、限制条件和偏好。
4. 应用再次调用模型，生成最终的结构化 Prompt。

## 功能特点

- 支持 OpenAI、DeepSeek 和自定义 OpenAI 兼容服务。
- 支持在侧边栏手动输入 API Key、模型名和 Base URL。
- 支持从环境变量或 Streamlit secrets 自动读取配置。
- 最终 Prompt 会包含角色设定、任务拆解、输出格式、约束条件和边界提醒。

## 文件说明

| 文件 | 说明 |
| --- | --- |
| `prompt_architect.py` | Streamlit 应用主文件。 |
| `__pycache__/` | Python 运行缓存，可以忽略。 |

## 环境要求

- Python 3.10 或更新版本。
- `streamlit`
- `openai`

安装依赖：

```powershell
pip install streamlit openai
```

## 配置 API Key

可以在应用侧边栏手动输入 API Key，也可以使用环境变量。

OpenAI：

```powershell
$env:OPENAI_API_KEY="你的 OpenAI API Key"
```

DeepSeek：

```powershell
$env:DEEPSEEK_API_KEY="你的 DeepSeek API Key"
```

自定义 OpenAI 兼容服务：

```powershell
$env:LLM_API_KEY="你的 API Key"
$env:LLM_BASE_URL="https://example.com/v1"
```

也可以使用 Streamlit secrets，例如 `.streamlit/secrets.toml`：

```toml
[openai]
api_key="你的 OpenAI API Key"
base_url="https://api.openai.com/v1"

[deepseek]
api_key="你的 DeepSeek API Key"
base_url="https://api.deepseek.com"
```

## 启动应用

在当前目录运行：

```powershell
streamlit run prompt_architect.py
```

启动后浏览器会打开本地 Streamlit 页面。输入你的脑洞或需求，按页面流程生成最终 Prompt。
