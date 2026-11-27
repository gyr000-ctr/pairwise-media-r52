# loottable

## 题面（可直接粘贴）

分层掉落表（alias method）。约束：每层必须用 alias method 实现 O(1) 抽样，且抽样分布与累积权重对照一致（卡方检验）；alias 表的概率与别名两个数组之和为 1（≤1e-12）；层间独立不污染；保底与权重提升可联合配置且第 N 次必出；同种子可复现；10 万次抽样不超过 300 ms；空层与非法权重可区分报错。 工作目录为仓库内的 loottable/。 验收：cd loottable && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd loottable && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
