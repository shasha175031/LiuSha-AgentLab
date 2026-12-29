# LiuSha AgentLab

基于 [HKUDS/DeepTutor](https://github.com/HKUDS/DeepTutor) 二次开发的 LangGraph 工作流源码选段。保留项目内的导入和类型依赖，供阅读，无法独立运行。

| 模块 | 阅读入口 | 原项目中的文件 |
| --- | --- | --- |
| rag | [对话循环与工具路由](rag/langgraph_scheduler.py#L210) | `deeptutor/agents/loop/langgraph_scheduler.py` |
| rag | [检索、证据评估与补查](rag/feedback.py#L218) | `deeptutor/services/rag/agentic/feedback.py` |
| quiz | [逐题保存与断点恢复](quiz/workflow.py#L90) | `deeptutor/agents/question/workflow.py` |
| quiz | [审题与返工路由](quiz/review_graph.py#L34) | `deeptutor/agents/question/review_graph.py` |

原项目及修改版源码按 [Apache License 2.0](LICENSE) 提供。
