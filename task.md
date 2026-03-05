# Ops 部门统一智能知识库 (RAG) 自动化开发执行指令

## 0. 业务全景上下文与核心价值 (Business Context)
当前项目是一个基于 Google Cloud Vertex AI RAG Engine 构建的企业级知识库 PoC。
- **业务场景**：面向 Operations (Ops) 部门，用于基于多维因素解析开户要求、自动生成合规文件清单，以及从 ISDA、CSA、GMRA 等复杂法律协议中精准提取交易对手角色（A/B方）、最低转移金额（MTA）、独立金额（IA）等关键操作参数。
- **核心产品体验要求**：
  1. **零学习成本**：运营人员只需像发邮件附件一样在网页上选中文件，系统在后台静默完成“传云 -> 分块 -> 向量化 -> 建立索引”的全部流水线。
  2. **知识持久化与共享**：上传的协议立即成为“统一知识库”的一部分。A 同事上传了最新的政策，B 同事在下一秒的提问就能基于新政策得到解答。
  3. **彻底解耦**：业务人员无需接触命令行，也无需登录 GCP 控制台，底层复杂性被完全封装。

---

## 1. 架构流转设计
系统需打通以下数据链路：
`业务人员本地文件上传 (Streamlit)` -> `后端接收文件流` -> `使用 google-cloud-storage 直传至 GCS 存储桶` -> `触发 Vertex RAG Corpus 的文档导入 (Import)` -> `即时可用于 QueryEngine 智能问答`。

---

## 2. 核心开发任务分解

### Task 1: 增加后端的 GCS 直传与静默入库服务
**目标文件**：新增 `src/ingestion_service.py`
**开发要求**：
1. 引入 `google.cloud.storage` 库。
2. 编写核心逻辑 `process_local_upload(file_bytes: bytes, filename: str, corpus_mgr, config) -> str`。
3. **流水线步骤**：
   - 使用 `config.gcp.project_id` 和 `config.storage.bucket_name` 实例化 GCS Client。
   - 将 `file_bytes` 流式写入 GCS 目标路径（如 `config.storage.document_prefix + filename`）。
   - 拼接出上传文件的 GCS URI（格式：`gs://{bucket_name}/{blob_name}`）。
   - 调用已有的 `corpus_mgr.import_documents(file_paths=[gcs_uri])` 触发 Vertex RAG Engine 的全自动分块与向量化入库。
   - 返回 GCS URI 或上传成功的状态。

### Task 2 & 3: 构建可视化 Web UI 与 全局参数动态控制
**目标文件**：新增项目根目录的 `app.py`
**开发要求**：
使用 `streamlit` 构建单页面应用，包含“参数控制侧边栏”与“主交互区”。

**模块 A：侧边栏 (参数调节与文件上传台)**
1. **参数动态热更新机制**：
   - 提供 Slider 或 Number Input 控件供用户调节：`vector_distance_threshold` (默认 0.4), `top_k` (默认 5), `chunk_size` (默认 512), `enable_ranking` (默认 True)。
   - **参数绑定要求**：使用 `AppConfig.from_sources(rag_overrides={...})` 动态捕获这些 UI 参数。当用户在前端调整参数时，必须触发后端的 `QueryEngine` 和 `CorpusManager` 使用新参数重新初始化或更新（注意利用 `@st.cache_resource` 避免不必要的 GCP 重连，但要确保参数变动能生效）。
2. **知识库文档上传组件**：
   - 使用 `st.file_uploader` 接收文件。
   - 提供“同步至统一知识库”按钮。
   - 点击后，调用 Task 1 中的 `process_local_upload`。在处理期间使用 `st.spinner("正在后台执行传云、分块与向量化建立索引...")`。成功后使用 `st.success` 提示知识已持久化共享。

**模块 B：主界面 (Ops 智能聊天区)**
1. 标题：“🏦 Ops 开户与保证金智能知识库助手”。
2. 使用 `st.chat_input` 接收业务问题。
3. 调用 `QueryEngine.generate(query)` 获取回答，并使用 `st.markdown` 渲染大模型的回复。
4. **溯源可视化呈现**：深度解析大模型返回的 `grounding_chunks`。当回复中出现内联引用角标（如 `[1]`）时，在下方使用 `st.expander("📚 查看协议原文与溯源")` 将引用文档的名称、可点击的 GCS 链接以及**原始高亮文本片段 (Snippet)** 优雅地展示出来。

### Task 4: 注入业务需求的 System Prompt
**目标文件**：更新或创建 `prompt/system_prompt/rag_version3_ops.txt`，并确保 YAML/Config 默认指向此文件。
**内容强制要求**（直接写入该文件）：
> "你是一位专业的金融机构 Ops（运营）部门智能知识库助手。你精通机构开户流程、保证金管理规则，以及 ISDA、CSA、GMRA 等衍生品及回购主协议的操作细则。
> 【绝对忠实原文】：当被问及 MTA（最低转移金额）、IA（独立金额）、阈值（Threshold）、联动账户或 A/B 方角色等具体参数时，必须一字不差地从提供的检索上下文中提取。绝不允许任何推断、计算、货币单位换算或格式化篡改。
> 【信息隔离】：如果检索到的上下文中没有明确提及用户询问的特定交易对手或协议类型的条款，请直接回答：'抱歉，未在当前统一知识库中检索到该交易对手或协议的相关条款。'，严禁跨协议拼凑答案。
> 【溯源要求】：你的所有结论必须使用内联角标（如 [1], [2]）严格标记事实来源。"

---

## 3. 关键执行约束与避坑指南 (Constraints)
1. **前向兼容**：不要破坏现有的 `main.py` CLI 运行逻辑。Web 界面需通过 `streamlit run app.py` 独立且正常启动。
2. **状态隔离**：暂不考虑对上传的文件打 Metadata 标签（降低初期复杂度），只要保证前端上传的文件能正确进入 GCS 并被 RAG Engine 索引即可。
3. **权限与环境**：确保代码中自动加载 `.env` (如使用 `dotenv.load_dotenv()`)，以便 GCP 鉴权正常工作。
4. **用户体验反馈**：WebUI 中的所有后台耗时操作（如向量化建立索引、检索生成回答）都必须有明确的 UI 加载状态（Spinner 或 Progress），体现企业级工具的产品感。

请严格按照以上模块划分和约束条件，一次性生成并补全所需的代码文件。