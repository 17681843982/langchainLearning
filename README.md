# 🦜🔗 LangChain 学习教程

> 一个全面的 LangChain 学习项目，从基础入门到高级 Agent 开发，涵盖模型调用、工具集成、记忆管理、深度研究和 RAG 等核心主题。

## 📚 项目简介

本项目是一套系统化的 LangChain 学习教程，通过 8 个 Jupyter Notebook 渐进式地介绍 LangChain 框架的核心功能。教程内容涵盖：

- 🔌 多种大语言模型的接入方式
- 🛠️ Agent 与工具 (Tools) 的构建
- 💾 模型记忆管理系统
- 🔍 深度研究 (DeepResearch) 工作流
- 📄 RAG (检索增强生成) 全流程实现

## 🗂️ 目录结构

```
AIAgent/
├── 01_langchain基础.ipynb          # LangChain 基础用法
├── 02_接入 tools 搭建 Agent.ipynb   # Agent 与工具集成
├── 03_数据分析代码解释器.ipynb       # 代码解释器 Agent
├── 04_模型记忆管理系统.ipynb         # 记忆管理与中间件
├── 05_DeepResearch.ipynb           # 深度研究工作流
├── 06_离线 RAG 流程.ipynb           # RAG 离线构建
├── 07_传统在线 RAG 流程.ipynb        # 传统 RAG 在线检索
├── 08_Agentic RAG.ipynb            # Agentic RAG 高级实现
├── requirements.txt                # 项目依赖
├── telco_data.csv                  # 数据分析示例数据
└── 普通高等学校学生管理规定.txt       # RAG 知识库文档
```

## 📖 教程内容详解

### 1️⃣ LangChain 基础 (`01_langchain基础.ipynb`)

介绍 LangChain 的核心概念和基本用法：

**模型接入**
- Ollama 本地模型 (`ChatOllama`)
- DeepSeek API (`ChatDeepSeek`) 
- OpenAI API (`ChatOpenAI`)
- 阿里通义千问 (`ChatTongyi`)
- vLLM 本地部署

**调用方式**
- `invoke()` - 单次调用
- `stream()` - 流式输出
- `batch()` - 批量处理
- `batch_as_completed()` - 异步批量

**结构化输出**
- Pydantic 模型
- TypedDict
- JSON Schema

---

### 2️⃣ 接入 Tools 搭建 Agent (`02_接入 tools 搭建 Agent.ipynb`)

学习如何构建具有工具调用能力的 Agent：

**核心 API**
```python
from langchain.agents import create_agent

agent = create_agent(
    model=model,
    tools=tools,
    system_prompt=system_prompt,
    response_format=ResponseFormat
)
```

**工具集成**
- LangChain 内置工具 (TavilySearch 联网搜索)
- 自定义工具 (@tool 装饰器)
- OpenWeather API 天气查询

**工具调用模式**
- 并行调用 - 同时执行多个独立工具
- 串行调用 - 按序执行依赖工具

---

### 3️⃣ 数据分析代码解释器 (`03_数据分析代码解释器.ipynb`)

构建一个能够编写和执行 Python 代码的数据分析 Agent：

**核心组件**
- `PythonAstREPLTool` - 代码执行工具
- 嵌套 Agent 设计 - 公式生成 + 代码执行

**工作流程**
1. 用户提出数据分析需求
2. Agent 生成 Pandas 代码
3. 代码解释器执行并返回结果

---

### 4️⃣ 模型记忆管理系统 (`04_模型记忆管理系统.ipynb`)

深入学习 LangChain 的记忆管理机制：

**记忆存储**
```python
from langgraph.checkpoint.memory import InMemorySaver

agent = create_agent(
    model=model,
    checkpointer=InMemorySaver()
)
```

**高级中间件**

| 中间件 | 功能 |
|--------|------|
| `@wrap_model_call` | 动态模型路由 |
| `@before_model` | 推理前记忆修剪 |
| `@after_model` | 推理后记忆管理 |
| `SummarizationMiddleware` | 对话总结压缩 |

**应用场景**
- 根据任务复杂度动态切换模型 (deepseek-chat vs deepseek-reasoner)
- 保留关键上下文，修剪冗余历史
- 实现无限上下文对话

---

### 5️⃣ DeepResearch (`05_DeepResearch.ipynb`)

实现一个完整的深度研究工作流：

**三阶段架构**

```
┌──────────────┐    ┌──────────────┐    ┌──────────────┐
│   Planning   │ -> │   Execute    │ -> │  Synthesize  │
│    Agent     │    │    Agent     │    │    Agent     │
└──────────────┘    └──────────────┘    └──────────────┘
   生成搜索计划       执行网络搜索         生成研究报告
```

**核心功能**
- 自动生成 10 个搜索关键词
- 通义千问联网搜索 (enable_search)
- Markdown 格式报告生成
- 后续研究问题推荐

---

### 6️⃣ 离线 RAG 流程 (`06_离线 RAG 流程.ipynb`)

构建 RAG 系统的离线索引阶段：

**处理流程**
```
文档读取 -> 文本分块 -> 向量化 -> 存储
```

**技术栈**
- `TextLoader` - 文档加载
- `RecursiveCharacterTextSplitter` - 文本分块
- `HuggingFaceEmbeddings` - 向量嵌入
- `Chroma` - 向量数据库
- `BM25Okapi` - 关键词检索

---

### 7️⃣ 传统在线 RAG 流程 (`07_传统在线 RAG 流程.ipynb`)

实现传统的混合检索 RAG 系统：

**检索策略**
- BM25 关键词检索 (Top 10)
- 向量相似度检索 (Top 5)
- 结果融合去重

**问答流程**
```python
context = "\n\n".join(list(set(bm25_results + vec_results)))
query = f"参考文档：{context}\n\n用户问题：{question}"
response = rag_agent.invoke({"messages": [{"role": "user", "content": query}]})
```

---

### 8️⃣ Agentic RAG (`08_Agentic RAG.ipynb`)

构建智能化的 RAG Agent 系统：

**核心工具**

| 工具 | 功能 |
|------|------|
| `expand_and_keyword` | Query 改写与关键词提取 |
| `retrieval_augment` | 知识库检索增强 |
| `summary_related_doc` | 文档片段精读筛选 |

**智能特性**
- 自动判断是否需要 RAG 检索
- Query 理解与改写优化
- 关键词权重调整
- 多轮检索重试机制
- 工具调用次数限制

**中间件控制**
```python
from langchain.agents.middleware import ToolCallLimitMiddleware

middleware=[
    ToolCallLimitMiddleware(run_limit=10),  # 全局限制
    ToolCallLimitMiddleware(tool_name="retrieval_augment", run_limit=2),  # 工具限制
]
```

## 🚀 快速开始

### 环境要求

- Python 3.10+
- CUDA (可选，用于 GPU 加速)

### 安装依赖

```bash
# 创建虚拟环境
python -m venv .venv

# 激活虚拟环境 (Windows)
.venv\Scripts\activate

# 激活虚拟环境 (Linux/Mac)
source .venv/bin/activate

# 安装依赖
pip install -r requirements.txt
```

### 配置 API Key

在运行 Notebook 之前，请配置相应的 API Key：

```python
# DeepSeek
api_key = 'your-deepseek-api-key'

# Tavily (联网搜索)
os.environ["TAVILY_API_KEY"] = 'your-tavily-api-key'

# OpenWeather (天气查询)
os.environ["OPENWEATHER_API_KEY"] = 'your-openweather-api-key'

# 阿里通义千问
api_key = 'your-tongyi-api-key'
```

### 运行教程

```bash
jupyter notebook
```

## 📦 依赖说明

| 依赖包 | 说明 |
|--------|------|
| `langchain` | LangChain 核心库 |
| `langchain_ollama` | Ollama 本地模型支持 |
| `langchain_deepseek` | DeepSeek API 支持 |
| `langchain-openai` | OpenAI API 支持 |
| `langchain_community` | 社区集成组件 |
| `langchain-tavily` | Tavily 搜索集成 |
| `langchain_experimental` | 实验性功能 |
| `langchain_text_splitters` | 文本分块工具 |
| `langchain_chroma` | Chroma 向量数据库 |
| `langchain_huggingface` | HuggingFace 集成 |
| `notebook` | Jupyter Notebook |

## 📝 学习建议

1. **按顺序学习** - 教程按难度递进设计，建议从第 1 章开始
2. **动手实践** - 每个 Notebook 都包含可运行的代码，建议边学边练
3. **修改参数** - 尝试修改 prompt、参数配置，观察效果变化
4. **扩展应用** - 在理解基础后，尝试将所学应用到实际项目

## 🔗 参考资源

- [LangChain 官方文档](https://python.langchain.com/)
- [LangGraph 文档](https://langchain-ai.github.io/langgraph/)
- [DeepSeek API 文档](https://platform.deepseek.com/)
- [Chroma 向量数据库](https://www.trychroma.com/)

## 📄 License

本项目仅供学习交流使用。

---

> 💡 **提示**：如果在学习过程中遇到问题，请检查 API Key 配置和网络连接是否正常。
