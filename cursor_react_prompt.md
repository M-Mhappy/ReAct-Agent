# Cursor 指令：从零构建 ReAct 智能体项目
基于ReAct 范式，为我创建一个完整、可运行的 Python 项目。请严格遵循以下规范。

## 一、项目结构

创建目录 `agent-project/`，包含以下文件：

```
agent-project/
├── .env.example          # API 配置模板
├── .gitignore            # 标准 Python gitignore
├── requirements.txt      # 依赖列表
├── llm_client.py         # 通用 LLM 客户端
├── tools.py              # 工具执行器 + 搜索工具
├── agent.py              # ReActAgent 核心实现
└── main.py               # 入口与运行示例
```

## 二、环境配置

### `.env.example`
```bash
LLM_API_KEY="YOUR-API-KEY"
LLM_MODEL_ID="YOUR-MODEL-NAME"
LLM_BASE_URL="YOUR-BASE-URL"
LLM_TIMEOUT="60"
```

### `requirements.txt`
```
openai>=1.0.0
python-dotenv>=1.0.0
```

## 三、`llm_client.py` —— HelloAgentsLLM

封装一个兼容 OpenAI 接口的 LLM 客户端：
- 从 `.env` 加载 `LLM_API_KEY`、`LLM_MODEL_ID`、`LLM_BASE_URL`、`LLM_TIMEOUT`
- 构造函数参数可覆盖环境变量
- `think(messages, temperature=0)` 方法：调用 chat.completions.create，**默认开启流式输出 (stream=True)**，逐 chunk 打印并拼接返回完整字符串
- 异常处理：API 调用失败时打印错误并返回 `None`

## 四、`tools.py` —— ToolExecutor + 搜索工具

1. **ToolExecutor 类**：
   - `registerTool(name, description, func)`：注册工具，同名覆盖时警告
   - `getTool(name)`：获取工具函数
   - `getAvailableTools()`：返回格式化的工具描述字符串，每行 `- 工具名: 描述`

2. **mock_search 函数**（默认使用，无需额外 Key）：
   - 接收 `query: str`
   - 打印正在搜索的信息
   - 返回一段模拟搜索结果文本（包含 3 条模拟条目），让用户无需配置外部搜索即可验证 ReAct 循环

3. （可选注释）保留真实 SerpApi 搜索函数的接口结构，方便后续替换。

## 五、`agent.py` —— ReActAgent（核心）

### 5.1 提示词模板 `REACT_PROMPT_TEMPLATE`

使用三引号字符串定义，包含以下占位符：`{tools}`、`{question}`、`{history}`。

内容要求：
- 角色定义：你是一个有能力调用外部工具的智能助手
- 可用工具列表注入 `{tools}`
- **严格格式约束**：LLM 必须按以下格式输出：
  ```
  Thought: （思考过程）
  Action: （行动）
  ```
- Action 说明：
  - `ToolName[tool_input]` 调用工具
  - `Finish[最终答案]` 结束任务并给出答案
  - 当信息足够回答用户时，**必须使用 Finish**

### 5.2 ReActAgent 类

```python
class ReActAgent:
    def __init__(self, llm_client, tool_executor, max_steps=5)
    def run(self, question: str) -> Optional[str]
    def _parse_output(self, text: str) -> Tuple[Optional[str], Optional[str]]
    def _parse_action(self, action_text: str) -> Tuple[Optional[str], Optional[str]]
```

**`run` 方法实现细节**：
1. 重置 `self.history = []`
2. `while current_step < max_steps`：
   - 步数 +1，打印 `--- 第 N 步 ---`
   - 用 `REACT_PROMPT_TEMPLATE.format(tools=..., question=..., history="\n".join(self.history))` 组装 prompt
   - 调用 `llm_client.think(messages=[{"role": "user", "content": prompt}])` 获取响应
   - 若响应为空，报错并 break
3. 解析响应：`_parse_output` 用正则提取 `Thought`（到 `Action:` 或结尾）和 `Action`（到结尾）
4. 若 `action` 为空，警告并 break
5. 若 `action.startswith("Finish")`：用正则 `re.match(r"Finish\[(.*)\]", action, re.DOTALL)` 提取答案，打印 `🎉 最终答案`，return
6. 否则用 `_parse_action` 正则 `r"(\w+)\[(.*)\]"` 提取 tool_name 和 tool_input
   - 若解析失败，observation = 格式错误提示
   - 否则通过 `tool_executor.getTool` 获取函数并执行，得到 observation
7. 打印 `🎬 行动: {action}` 和 `👀 观察: {observation}`
8. 将 `Action: {action}` 和 `Observation: {observation}` 追加到 `self.history`
9. 循环结束仍未返回，打印 "已达到最大步数，流程终止"，return None

## 六、`main.py` —— 入口

1. 初始化 `HelloAgentsLLM()`（自动读 `.env`）
2. 初始化 `ToolExecutor()`，注册 `Search` 工具（使用 `mock_search`）
3. 初始化 `ReActAgent(llm_client, tool_executor, max_steps=5)`
4. 定义示例问题（如关于 AI 热门话题的搜索请求），打印问题并调用 `agent.run(question)`
5. 打印最终结果或失败提示

## 七、关键设计约束

- **所有 LLM 调用必须走 `llm_client.think()`**
- **正则解析必须鲁棒**：使用 `re.DOTALL`，`Finish[...]` 要能匹配多行答案
- **必须设置 max_steps 安全阀**，防止死循环
- **历史记录格式固定**：每轮追加 `Action: xxx` 和 `Observation: xxx`，确保下一轮上下文正确
- **类型注解完整**：函数参数和返回值标注类型
- **代码风格**：PEP 8，适当添加打印日志反映运行状态（🧠/✅/🤔/🎬/👀/🎉）

## 八、执行要求

1. 先创建目录和空文件
2. 逐个文件写入完整代码
3. 每个文件写完后，用一句话说明其职责
