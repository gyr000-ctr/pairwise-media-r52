# abilitycost

## 题面（可直接粘贴）

技能消耗与资源约束。约束：多资源（法力/怒气/冷却）同时校验，任一不足则拒绝并给出可区分原因；扣除顺序固定（先冷却后资源）且失败时整体回滚（≤1e-12）；资源下限 0、上限可配且溢出钳制；10 万次施放不超过 300 ms；非法消耗可区分报错。 工作目录为仓库内的 abilitycost/。 验收：cd abilitycost && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd abilitycost && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
