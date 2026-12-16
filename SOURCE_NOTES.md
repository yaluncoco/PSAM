# PSAM 1.7.2 源码

本包仅包含 PSAM 源代码、测试、自制适配器、图标与文档，不含开发用虚拟环境、上游仓库、权重或用户点云。建议 Windows 11 x64 + Python 3.12，创建 `.venv`，用该环境安装 requirements.txt，再执行 app.py。打包脚本 build_exe.py 在此目录下查找 .venv。可先运行 `python -m pytest -q` 和 `python app.py --self-check`。

完整重建 TreeLearn 另需将 ecker-lab/TreeLearn 官方源码放在 `models/TreeLearn`，适配器从 `models/TreeLearn/tree_learn/model/blocks.py` 导入模块。外置 Python 环境需安装对应 Torch、spconv、laspy[lazrs]、NumPy、SciPy 和带 HDBSCAN 的 scikit-learn。权重归属和校验码见 models/weights/README.md。PointTree 与 SegmentAnyTreeV2 部署见 PSAM_RESEARCH.md。只从受信任的来源获取模型，外置扩展并非主程序的必需依赖。
