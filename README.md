# LiuSha AgentLab

基于 [HKUDS/DeepTutor](https://github.com/HKUDS/DeepTutor) 二次开发的 LangGraph 工作流源码选段。保留项目内的导入和类型依赖，供阅读，无法独立运行。

| 模块 | 阅读入口 | 原项目中的文件 |
| --- | --- | --- |
| rag | [对话循环与工具路由](rag/langgraph_scheduler.py#L210) | `deeptutor/agents/loop/langgraph_scheduler.py` |
| rag | [检索、证据评估与补查](rag/feedback.py#L218) | `deeptutor/services/rag/agentic/feedback.py` |
| quiz | [逐题保存与断点恢复](quiz/workflow.py#L90) | `deeptutor/agents/question/workflow.py` |
| quiz | [审题与返工路由](quiz/review_graph.py#L34) | `deeptutor/agents/question/review_graph.py` |

原项目及修改版源码按 [Apache License 2.0](LICENSE) 提供。

## 断点续跑演示

[在线播放（39 秒）](https://shasha175031.github.io/LiuSha-AgentLab/) · 固定测试题演示。第 9 秒查看第四题，第 21 秒点击 Retry，第 26 秒查看恢复后的第五题。

## 实验记录

- [知识库补查](records/rag-pruning-case.json) · 首轮候选、补查轨迹、最终页码与回答
- [批量出题对照](records/quiz-batch-ab.json) · 单次配对实验，保留题目、分阶段耗时与逐次 Token 计数，省略内部调用 ID、来源标签和部分中间字段
- [审题纠错](records/quiz-review-choice.json) · 人为标错答案后的初审、修正与复审
- [MySQL 重启续跑](records/mysql-quiz-restart-calls.jsonl) · 两个进程的逐题调用顺序
