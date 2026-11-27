# aggrotable

## 题面（可直接粘贴）

仇恨表与距离衰减。约束：仇恨增量按距离线性衰减且衰减因子与解析式 ≤1e-9；目标选择取最大仇恨，平局按加入序稳定；嘲讽强制切换且优先级最高；仇恨随时间指数衰减且半衰期精确（≤1e-9）；10 万次更新不超过 300 ms；非法距离可区分报错。 工作目录为仓库内的 aggrotable/。 验收：cd aggrotable && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd aggrotable && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
