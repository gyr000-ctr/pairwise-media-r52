# hitbox

## 题面（可直接粘贴）

攻击判定盒（OBB 与扫掠）。约束：OBB 相交判定与分离轴定理一致（≤1e-12）；高速位移必须做扫掠（连续）判定而非仅端点采样，与细步长离散采样结果一致；攻击帧窗口外的判定必须为 False；同一帧多次查询一致；10 万次判定不超过 400 ms；非法帧窗口与非法半长可区分报错。 工作目录为仓库内的 hitbox/。 验收：cd hitbox && python -m pytest tests -q。 实现只允许使用 Python 标准库。

## 运行方式

```bash
cd hitbox && python -m pytest tests -q
```

初始 15 failed（实现前）。仅使用 Python 标准库。

## 字段

- 所属领域：游戏、图形与多媒体
- 子方向：游戏开发
- 任务类型：Bugfix
- 语言/框架：Python 3, pytest
- 环境可复现等级：无外部依赖
