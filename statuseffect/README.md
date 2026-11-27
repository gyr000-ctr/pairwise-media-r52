# statuseffect

## 题面（可直接粘贴）

状态效果调度与叠加。约束：多个同族效果按乘法叠加且顺序无关（可交换性 ≤1e-12）；剩余时间用整数 tick 记账（避免浮点漂移），与解析到期时刻差 ≤1 tick；抗性按 (1-resist) 乘子作用且结果钳制；必须支持 DoT/HoT 的积分伤害并与闭式积分 ≤1e-9；到期后数值精确恢复（≤1e-12）；10 万次更新不超过 300 ms；非法抗性可区分报错。 工作目录为仓库内的 statuseffect/。 验收：cd statuseffect && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd statuseffect && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
