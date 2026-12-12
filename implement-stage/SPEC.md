# RealMan Valen 现场微调

基线为 main@924e709bdff147c35f71582eefff7977d297d1f6。分支 feat/valen-scene-sft。

接收相机录制、RGB 图片或已对齐的 RGB-D NPZ。提供本机回环标注、辅助投影、按场景分组的 Valen JSONL 导出、官方 LoRA 配置和训练、模型合并及独立端口评估。生成内容默认在 outputs 下。禁止隐式覆盖现有部署、调整机器人或提交现场图像。

`python -m unittest discover -s tests -p 'test_valen_scene*.py'` 应通过。真实训练与现场精度需经复核数据、独立训练机及回归验收。
