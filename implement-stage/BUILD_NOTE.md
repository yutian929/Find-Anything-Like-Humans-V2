# 现场微调实现记录

| 阶段 | 功能 | 验收 | 级别 | 状态 |
|---|---|---|---|---|
| F0 | CLI 生成演示工作空间 | python -m falhv2.valen_scene demo | MUST | 待测 |
| F1 | 录制和图像导入、标注、投影辅助 | python -m unittest discover -s tests -p 'test_valen_scene*.py' | MUST | 待测 |
| F2 | 按组导出、审核验证 | 同上，含导出测试 | MUST | 待测 |
| F3 | 官方训练与导出入口 | 同上，含训练接口测试 | MUST | 待测 |
| F4 | 隔离部署、回归与上手指南 | 同上，含服务接口测试 | MUST | 待测 |

## 运行记录

## 延后项

## 依赖与限制
F0 · CLI demo 成功，三个 session.json，退出码 0，第一次通过。
F1 · 3 项测试及 demo 通过，浏览器拖框、局部选择和重载持久化通过。
F2 · 5 项测试通过。演示版共 12 行，3 个集合各 4 行，媒体和跨集校验通过。
