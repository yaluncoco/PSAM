"""Local algorithms and separately configured LAZ inference engines.

Guarantees:
- Every model displays category, applicable data type, accuracy metrics, GPU/VRAM notes,
  runtime status, and step-by-step installation/configuration guidance.
- Unconfigured models NEVER return fabricated predictions; they raise ModelNotConfiguredError.
- External deep-learning models run in isolated subprocess / WSL2 / Docker containers via
  the unified LAZ -> LAZ contract (`tree_id`, `semantic_id`, optional `confidence`, exact point order).
"""

from __future__ import annotations

import json
import subprocess
import tempfile
from copy import copy
from dataclasses import dataclass, field, replace
from pathlib import Path
from typing import Callable, Dict, List, Optional

import laspy
import numpy as np

from pclabeler.core.data_model import PointCloudData
from pclabeler.core.io_engine import export_laz
from pclabeler.core.exchange import satv2_labels
from pclabeler.segmentation.csf_voronoi_forest import (
    CsfVoronoiParams,
    run_csf_voronoi_forest,
)
from pclabeler.segmentation.forest_baseline import (
    ForestBaselineParams,
    SegmentationOutput,
    run_forest_baseline,
)
from pclabeler.segmentation.general_clustering import (
    GeneralClusteringParams,
    run_general_clustering,
)
from pclabeler.segmentation.voxel_graph import run_voxel_graph
from pclabeler.segmentation.watershed_chm import (
    WatershedChmParams,
    run_watershed_chm,
)

ProgressCallback = Optional[Callable[[int, str], None]]


class ModelNotConfiguredError(RuntimeError):
    """Raised when attempting to run an external or reserved model that is not configured."""

    def __init__(self, spec: "ModelSpec") -> None:
        self.spec = spec
        super().__init__(
            f"模型「{spec.name}」当前状态为「{spec.status_label}」，尚未配置运行命令。\n\n"
            f"安装与配置步骤：\n{spec.install_steps}"
        )


@dataclass
class ModelParamSpec:
    key: str
    label: str
    param_type: str  # "float" | "int" | "bool"
    default: object
    min_val: Optional[float] = None
    max_val: Optional[float] = None
    step: Optional[float] = None
    tooltip: str = ""


@dataclass
class ModelSpec:
    model_id: str
    name: str
    role: str
    category: str  # "builtin" | "forest_dl" | "general_dl"
    applicable_data: str
    metrics_summary: str
    status: str  # "ready" | "unconfigured" | "reserved"
    is_builtin: bool
    description: str
    install_steps: str
    gpu_note: str = ""
    command_template: str = ""
    working_dir: str = ""
    params: List[ModelParamSpec] = field(default_factory=list)

    @property
    def status_label(self) -> str:
        if self.status == "ready":
            return "就绪 (可直接运行)"
        if self.status == "reserved":
            return "预留接口 (待官方权重)"
        return "未配置 (需接入外部推理环境)"

    def default_param_values(self) -> Dict[str, object]:
        return {p.key: p.default for p in self.params}


def build_default_model_registry() -> Dict[str, ModelSpec]:
    """Create a registry without reading the filesystem."""
    models: List[ModelSpec] = [
        # ==================== 1. Built-in Ready-to-Run ====================
        ModelSpec(
            model_id="geometric_forest",
            name="树干检测 · NMS",
            role="内置森林兜底",
            category="builtin",
            applicable_data="手持 MLS / TLS / 通用林分点云（零外部依赖）",
            metrics_summary="根据树干位置向外分配冠层；树冠交叠或树干遮挡时请重点复核。",
            status="ready",
            is_builtin=True,
            gpu_note="纯 CPU 运行，无需外部环境。",
            description=(
                "网格最低点构建 DTM；0.4–2.5m 树干带垂直占位检测树干种子（NMS≈1.5m）；"
                "按最近树干分配树冠点且冠幅上限随树高增长；自动过滤高空离群点与矮小实例。"
            ),
            install_steps="内置算法，无需任何配置，开箱即可运行。",
            params=[
                ModelParamSpec("ground_threshold_m", "地面高度阈值 (m)", "float", 0.35, 0.1, 1.5, 0.05),
                ModelParamSpec("nms_distance_m", "树干 NMS 最小间距 (m)", "float", 1.5, 0.5, 5.0, 0.1),
                ModelParamSpec("crown_base_radius_m", "基础冠幅半径 (m)", "float", 1.6, 0.5, 6.0, 0.1),
                ModelParamSpec("crown_radius_per_height", "冠幅随树高增长系数", "float", 0.22, 0.05, 0.6, 0.02),
                ModelParamSpec("min_tree_height_m", "最小树高过滤 (m)", "float", 2.5, 0.5, 10.0, 0.2),
                ModelParamSpec("min_tree_points", "最小单木点数", "int", 25, 5, 500, 5),
                ModelParamSpec("filter_high_outliers", "过滤高空离群点", "bool", True),
            ],
        ),
        ModelSpec(
            model_id="slam_forest",
            name="SLAM 单木 · 档案法",
            role="内置树干验证分割",
            category="builtin",
            status="ready",
            is_builtin=True,
            applicable_data="有地面、树干回波的手持或地面站扫描；优先使用密集原始样地。",
            metrics_summary="布料地面 → 高度跨度、八邻域连通 → 胸径双估计验证 → 格网 Voronoi",
            description="独立移植技术档案 forest_params.py 的林业流程。默认 2 m 格网复现原分配，贴生树可改为 0.15–0.3 m 以细化边界。胸径验证通过不足 3 株时，按原算法保留候选，并提示复核。",
            install_steps="内置 CPU，直接使用。仅当地面已归零且 Z 为离地高度时勾选已归一化。",
            gpu_note="按树干筛选，不是旧版坡地单木的高度自适应冠层半径法。",
            params=[
                ModelParamSpec("normalized", "已归一化 Z", "bool", False),
                ModelParamSpec("cloth_res", "布料分辨率 (m)", "float", 0.30, 0.1, 3.0, 0.05),
                ModelParamSpec("ground_threshold", "地面阈值 (m)", "float", 0.30, 0.05, 1.0, 0.05),
                ModelParamSpec("iterations", "布料迭代", "int", 500, 20, 1000, 20),
                ModelParamSpec("stem_low", "树干带下限 (m)", "float", 0.3, 0.05, 3.0, 0.05),
                ModelParamSpec("stem_high", "树干带上限 (m)", "float", 2.3, 0.5, 8.0, 0.10),
                ModelParamSpec("stem_voxel", "树干体素 (m)", "float", 0.04, 0.01, 0.30, 0.01),
                ModelParamSpec("stem_iter", "树干检测迭代", "int", 5, 1, 10, 1),
                ModelParamSpec("verify_dbh", "胸径验证树干", "bool", True),
                ModelParamSpec("fit_accuracy", "圆拟合容差 (m)", "float", 0.05, 0.01, 0.12, 0.01),
                ModelParamSpec("min_radius", "最小半径 (m)", "float", 0.03, 0.01, 0.60, 0.01),
                ModelParamSpec("max_radius", "最大半径 (m)", "float", 0.30, 0.05, 0.60, 0.01),
                ModelParamSpec("min_inlier", "最低内点率", "float", 0.40, 0.05, 1.0, 0.05),
                ModelParamSpec(
                    "assign_cell",
                    "分配网格 (m)",
                    "float",
                    2.0,
                    0.05,
                    3.0,
                    0.05,
                    "原档案固定 2 m。相邻树冠较近可改为 0.15–0.30 m。",
                ),
                ModelParamSpec(
                    "min_points",
                    "最小实例点数",
                    "int",
                    1,
                    1,
                    2000,
                    1,
                    "默认保留源算法分配的全部实例；统计时另设质量门槛。",
                ),
                ModelParamSpec(
                    "slice_thickness",
                    "冠体积分层 (m)",
                    "float",
                    0.10,
                    0.02,
                    1.0,
                    0.01,
                    "统计时采用的冠层切片厚度，最多60层。",
                ),
            ],
        ),
        ModelSpec(
            model_id="csf_voronoi_forest",
            name="坡地单木 · CSF",
            role="内置陡坡/山地森林",
            category="builtin",
            applicable_data="手持 MLS / 背包 SLAM / 起伏山地林分点云（零外部依赖）",
            metrics_summary="布料模拟地面滤波（Zhang 2015）+ Z-跨度空心树干检测 + 格网 Voronoi 加速分割",
            status="ready",
            is_builtin=True,
            gpu_note="纯 CPU 运行，可按坡度调整地形刚度。",
            description=(
                "对齐 LidarWorks 林业管线：先通过布料模拟（CSF）精确分离山地/坡地地面并重拟合 DTM 归一化，"
                "再用 Z-跨度判据稳健检出激光空心树干种子，最后执行格网 Voronoi 高速单木分割。"
            ),
            install_steps="内置算法，无需外部依赖，开箱即可运行。",
            params=[
                ModelParamSpec("cloth_resolution_m", "布料网格分辨率 (m)", "float", 0.60, 0.25, 2.0, 0.05),
                ModelParamSpec("cloth_rigidness", "地形刚度 (1陡坡/2缓坡/3平地)", "int", 3, 1, 3, 1),
                ModelParamSpec("ground_threshold_m", "地面分类阈值 (m)", "float", 0.35, 0.10, 1.2, 0.05),
                ModelParamSpec("nms_distance_m", "树干最小间距 (m)", "float", 1.45, 0.5, 5.0, 0.1),
                ModelParamSpec("min_tree_height_m", "最小树高 (m)", "float", 2.5, 0.5, 10.0, 0.2),
                ModelParamSpec("min_tree_points", "最小单木点数", "int", 25, 5, 500, 5),
            ],
        ),
        ModelSpec(
            model_id="watershed_chm_forest",
            name="冠层分水岭 · CHM",
            role="内置冠层分割",
            category="builtin",
            applicable_data="无人机 ULS / 机载 ALS / 冠层清晰但树干遮挡的林分点云",
            metrics_summary="经典冠层高度模型（CHM）空洞填补 + 树顶局部极大值 + 标记控制分水岭",
            status="ready",
            is_builtin=True,
            gpu_note="纯 CPU 运行；与树干驱动的 MLS 算法互补，适合无树干点或俯视扫描数据",
            description=(
                "构建高分辨率冠层高度栅格（CHM），经形态学闭运算填坑与高斯平滑后检测树顶点，"
                "执行标记控制优先队列分水岭分割并反投影回三维点云。"
            ),
            install_steps="内置算法，无需外部依赖，开箱即可运行。",
            params=[
                ModelParamSpec("chm_resolution_m", "CHM 栅格分辨率 (m)", "float", 0.40, 0.15, 1.5, 0.05),
                ModelParamSpec("smooth_sigma_cells", "冠层高斯平滑系数", "float", 1.20, 0.4, 3.0, 0.1),
                ModelParamSpec("treetop_window_m", "树顶检测窗口 (m)", "float", 2.40, 1.0, 8.0, 0.2),
                ModelParamSpec("min_treetop_height_m", "最小树顶高度 (m)", "float", 3.00, 1.0, 15.0, 0.5),
                ModelParamSpec("min_tree_points", "最小单木点数", "int", 25, 5, 500, 5),
            ],
        ),
        ModelSpec(
            model_id="geometric_general",
            name="欧氏聚类",
            role="内置通用物体",
            category="builtin",
            applicable_data="通用室外/室内三维点云（车辆、杆件、建筑、灌木、工业设备、任意实体）",
            metrics_summary="免训练即时聚类，适合独立实体间距明确的任意三维点云",
            status="ready",
            is_builtin=True,
            gpu_note="纯 CPU 体素加速并查集，百万点秒级完成",
            description="基于地面 DTM 分离前景物体点，通过体素超点图欧氏连通分量聚类自动分离场景中各类独立物体。",
            install_steps="内置算法，无需外部依赖，开箱即可运行。",
            params=[
                ModelParamSpec("ground_threshold_m", "地面分离高度 (m)", "float", 0.30, 0.05, 2.0, 0.05),
                ModelParamSpec("cluster_radius_m", "连通聚类半径 (m)", "float", 0.60, 0.10, 3.0, 0.05),
                ModelParamSpec("min_height_m", "最小物体高度 (m)", "float", 0.40, 0.10, 5.0, 0.10),
                ModelParamSpec("min_points", "最小实例点数", "int", 30, 5, 1000, 10),
            ],
        ),
        ModelSpec(
            model_id="stem_paths",
            name="枝干路径 · 3D 图",
            role="单木分割",
            category="builtin",
            applicable_data="树干可见、树冠偏斜或相接的地面扫描，坐标单位为米。",
            metrics_summary="依赖树干连续性。扫描断层过大时可能漏检；置信度表示体素采样支持度。",
            status="ready",
            is_builtin=True,
            gpu_note="CPU · 稀疏图，最多 60 万个前景体素",
            description="以树干为根，在体素图上按多源最短路径追踪枝干。相比平面最近邻，更重视三维连通性。",
            install_steps="无需配置。冠层断开时可增大体素；邻树合并时可减小体素或树干间距。",
            params=[
                ModelParamSpec("voxel_size_m", "体素边长 (m)", "float", 0.32, 0.12, 0.8, 0.02),
                ModelParamSpec("nms_distance_m", "树干最小间距 (m)", "float", 1.5, 0.5, 5.0, 0.1),
                ModelParamSpec("ground_threshold_m", "地面阈值 (m)", "float", 0.35, 0.05, 1.2, 0.05),
                ModelParamSpec("min_tree_height_m", "最小树高 (m)", "float", 2.5, 0.5, 15.0, 0.25),
                ModelParamSpec("min_points", "最少点数", "int", 40, 5, 2000, 5),
            ],
        ),
        ModelSpec(
            model_id="voxel_dbscan",
            name="密度聚类 · DBSCAN",
            role="通用物体",
            category="builtin",
            applicable_data="带地面的室外点云，适合分离被零散噪点连接的物体。",
            metrics_summary="按邻域内占用体素数判断核心点，点间距需小于邻域半径。置信度表示体素采样支持度。",
            status="ready",
            is_builtin=True,
            gpu_note="CPU · 最多 60 万个前景体素",
            description="去地面后在体素中心执行 DBSCAN，仅连接高密度核心，再将边缘体素分配至最近核心。",
            install_steps="无需配置。若物体粘连可减小半径或增加核心邻域数；稀疏场景则反向调整。",
            params=[
                ModelParamSpec("radius_m", "邻域半径 (m)", "float", 0.45, 0.06, 3.0, 0.05),
                ModelParamSpec("min_neighbors", "核心邻域体素数", "int", 6, 2, 30, 1),
                ModelParamSpec("min_points", "最少点数", "int", 30, 3, 2000, 5),
                ModelParamSpec("ground_threshold_m", "地面阈值 (m)", "float", 0.30, 0.05, 2.0, 0.05),
            ],
        ),
        # ==================== 2. Forest Deep Learning & Specialized Models ====================
        ModelSpec(
            model_id="treelearn",
            name="TreeLearn · MLS",
            role="手持 MLS 首选",
            category="forest_dl",
            applicable_data="冠下手持 MLS（GoSLAM T100i / GeoSLAM ZEB），UAV/ALS 上精度下降",
            metrics_summary="本机优先使用含小树版本权重，适合移动扫描。相邻树冠仍需人工复核。",
            status="unconfigured",
            is_builtin=False,
            gpu_note="Quadro P4000 (8GB, sm_61) 可推理：推荐 WSL2/Docker + PyTorch 2.0.1+cu118 + spconv-cu118",
            description=(
                "基于 GeoSLAM 手持扫描数据训练的稀疏 3D U-Net + 偏移聚类单木分割模型（github.com/ecker-lab/TreeLearn）。"
                "通过外部进程/WSL2/Docker 隔离运行，按 LAZ→LAZ 契约回传结果。"
            ),
            install_steps=(
                "【Quadro P4000 (Pascal sm_61, 8GB) 推荐接入步骤】\n"
                "1. 在 WSL2 (Ubuntu) 或 Docker Desktop GPU 中创建独立 Python 3.10 环境：\n"
                "   pip install torch==2.0.1+cu118 --index-url https://download.pytorch.org/whl/cu118\n"
                "   pip install spconv-cu118 laspy[lazrs]\n"
                "2. 克隆官方代码并下载权重：\n"
                "   git clone https://github.com/ecker-lab/TreeLearn\n"
                "   MLS 权重：model_weights_with_small_20241213.pth；TLS 站扫请使用独立的 TLS 模型条目。\n"
                "3. 在下方配置外部推理命令模板（输入 {input_laz}，输出含 tree_id/semantic_id/confidence 的 {output_laz}）：\n"
                '   wsl -d Ubuntu -- /path/to/env/bin/python /path/to/treelearn_infer_laz.py --input "{input_laz}" --output "{output_laz}"'
            ),
            params=[
                ModelParamSpec("tile_size_m", "分块尺寸 (m)", "float", 28.0, 12.0, 60.0, 2.0),
                ModelParamSpec("voxel_size_m", "模型推理体素 (m)", "float", 0.10, 0.05, 0.25, 0.01),
                ModelParamSpec("tau_min", "最小树干聚类点数", "int", 35, 10, 200, 5),
            ],
        ),
        ModelSpec(
            model_id="selectanytree",
            name="SelectAnyTree",
            role="提示式单木分割 · 外部适配器",
            category="forest_dl",
            applicable_data="需要正负点提示的森林点云，实际支持的输入由适配器决定。",
            metrics_summary="参考：arXiv:2606.27491。未内置 SelectAnyTree 官方网络或权重。",
            status="unconfigured",
            is_builtin=False,
            gpu_note="取决于外部适配器和权重。",
            description="此处用于配置批处理扩展。左侧「点击分割」可直接使用内置候选树、三维连通修正和可选的本地 TreeLearn 特征。",
            install_steps=(
                "点击分割：切换到左侧「点击分割」，左键点选或补选，右键排除，Backspace 撤点，Enter 确认。\n\n"
                "批处理扩展：请自行提供适配脚本，负责生成提示和运行推理。命令须按下方 LAZ 契约返回逐点结果。"
                "配置此条目不会替换内置点击分割器。"
            ),
            params=[
                ModelParamSpec("voxel_size_m", "稀疏编码体素 (m)", "float", 0.10, 0.05, 0.25, 0.01),
                ModelParamSpec("chm_min_height_m", "CHM 树顶最小高度 (m)", "float", 2.2, 1.0, 8.0, 0.2),
            ],
        ),
        ModelSpec(
            model_id="forestformer3d",
            name="ForestFormer3D",
            role="ICCV 2025 交叉验证",
            category="forest_dl",
            applicable_data="MLS / TLS / ULS 多源森林点云，原生支持大样地跨块实例合并",
            metrics_summary="ICCV 2025 (arXiv:2506.16991)；FOR-instanceV2 F1 = 82.8，端到端语义+实例分割",
            status="unconfigured",
            is_builtin=False,
            gpu_note="需 CUDA GPU（8GB 显存建议 20–32m 滑窗分块推理）",
            description="端到端三维查询式 Transformer 森林语义与单木实例分割模型，代码与权重公开，支持大样地跨块合并。",
            install_steps=(
                "1. 在 WSL2 / Docker CUDA 环境中克隆 ForestFormer3D 仓库并安装 PyTorch/spconv/torch-scatter 依赖。\n"
                "2. 下载 FOR-instanceV2 预训练权重。\n"
                "3. 配置 LAZ→LAZ 推理命令模板（支持 {input_laz}、{output_laz}、{params_json}）。"
            ),
            params=[
                ModelParamSpec("tile_size_m", "滑窗块尺寸 (m)", "float", 28.0, 10.0, 80.0, 4.0),
                ModelParamSpec("overlap_m", "跨块重叠宽度 (m)", "float", 6.0, 2.0, 20.0, 1.0),
            ],
        ),
        ModelSpec(
            model_id="segmentanytree",
            name="SegmentAnyTree",
            role="传感器无关对比模型",
            category="forest_dl",
            applicable_data="多传感器森林点云（TLS / MLS / ULS / ALS 跨平台泛化）",
            metrics_summary="Remote Sensing of Environment 2024；PointGroup + 偏移聚类，官方提供 Docker 镜像",
            status="unconfigured",
            is_builtin=False,
            gpu_note="依赖 MinkowskiEngine，Windows 原生不兼容，请务必通过官方 Docker 镜像运行",
            description="跨平台森林单木分割对比模型（github.com/SmartForest-no/SegmentAnyTree），提供官方开箱 Docker 镜像。",
            install_steps=(
                "1. 启动 Docker Desktop（启用 WSL2 GPU 支持）。\n"
                "2. 拉取官方镜像：\n"
                "   docker pull maciekwielgosz/segment-any-tree\n"
                "3. 配置 Docker 封装脚本命令，将 {input_laz} 挂载入容器推理并写出含 tree_id/semantic_id 的 {output_laz}。"
            ),
            params=[
                ModelParamSpec("voxel_size_m", "体素尺寸 (m)", "float", 0.10, 0.02, 0.30, 0.02),
            ],
        ),
        ModelSpec(
            model_id="segmentanytree_v2",
            name="SegmentAnyTreeV2",
            role="多源森林实例分割",
            category="forest_dl",
            applicable_data="带地面的 ULS / ALS / TLS / MLS 森林点云，单位为米",
            metrics_summary="可直接打开官方预测 LAZ。外部推理需另行部署，本机未验证该网络精度。",
            status="unconfigured",
            is_builtin=False,
            gpu_note="官方环境：Linux x86-64、CUDA 12.1、至少 16 GB 显存。",
            description="按重叠窗口推理并融合单木实例，同时预测地面、木质部、叶片。",
            install_steps=(
                "1. 在满足显存要求的 Linux 环境中部署 github.com/SmartForest-no/SegmentAnyTreeV2 及其 Git LFS 权重。\n"
                "2. 按 PSAM_RESEARCH.md 配置随附的 tools/segmentanytree_v2.py。\n"
                "3. 接受官方 PredInstance + PredSemantic 字段，也可使用标准插件字段。无需部署即可打开已有的预测 LAZ。"
            ),
        ),
        ModelSpec(
            model_id="forainet",
            name="ForAINet",
            role="组分语义 + 实例模型",
            category="forest_dl",
            applicable_data="高密度 TLS / MLS 森林点云（输出单木 + 树干/活枝/枯枝组分）",
            metrics_summary="同时输出语义、单木实例与树干/活枝/枯枝组分分割；Zenodo 16875688 附 0.62GB 权重",
            status="unconfigured",
            is_builtin=False,
            gpu_note="建议 WSL2/Docker + 8GB+ GPU 分块推理",
            description="面向精细林木结构分析的联合语义-实例-组分分割模型，可直接区分树干、活枝、枯枝。",
            install_steps=(
                "1. 从 Zenodo 16875688 获取 ForAINet 权重 (0.62GB) 并在 WSL2/Docker 配置环境。\n"
                "2. 配置外部 LAZ→LAZ 推理命令模板（可在右侧「管理类别」中新增 Branch/DeadBranch 类别接收组分标签）。"
            ),
        ),
        ModelSpec(
            model_id="treeiso",
            name="TreeIso (图割三阶段单木分割)",
            role="高密度无监督强项",
            category="forest_dl",
            applicable_data="高密度 TLS / 手持 MLS 冠层粘连林分（无监督，无需训练权重）",
            metrics_summary="ISPRS JPRS 2022/2023 (Xi & Hopkinson)；初始过分割 + 2D/3D 局部图割合并，阔叶林粘连抑制极强",
            status="unconfigured",
            is_builtin=False,
            gpu_note="纯 CPU 运行（无需 GPU 显存），提供 Python 版与 CloudCompare 插件版",
            description="三阶段无监督图割单木隔离算法（github.com/truebelief/artemis_treeiso），专门解决相邻树冠交错与过分割难题。",
            install_steps=(
                "1. 克隆官方 Python 实现：\n"
                "   git clone https://github.com/truebelief/artemis_treeiso\n"
                "   pip install laspy[lazrs] scipy scikit-learn python-igraph\n"
                "2. 配置外部命令调用 treeiso 封装脚本，将 {input_laz} 分割后写出 tree_id 到 {output_laz}。"
            ),
            params=[
                ModelParamSpec("reg_strength1", "阶段1 正则强度", "float", 1.0, 0.2, 5.0, 0.2),
                ModelParamSpec("reg_strength2", "阶段2 图割强度", "float", 20.0, 5.0, 60.0, 5.0),
            ],
        ),
        ModelSpec(
            model_id="fsct",
            name="FSCT (森林结构复杂度工具)",
            role="冠下 MLS/TLS 语义",
            category="forest_dl",
            applicable_data="冠下 TLS / 手持 MLS（地面、低矮植被、倒木 CWD、树干精细语义）",
            metrics_summary="PointNet++ 语义分割（github.com/SKrisanski/FSCT）；Quadro P4000 8GB 原生友好",
            status="unconfigured",
            is_builtin=False,
            gpu_note="轻量 PointNet++，8GB 显存（含 Quadro P4000 sm_61）在 Windows/WSL2 均可流畅运行",
            description="经典森林冠下结构语义分割工具，精准分离地面、植被、倒木与树干并重建树干骨架测量胸径。",
            install_steps=(
                "1. 安装 FSCT 环境（Windows 或 WSL2 均可）：\n"
                "   git clone https://github.com/SKrisanski/FSCT\n"
                "   pip install torch==2.0.1+cu118 torch-geometric laspy[lazrs]\n"
                "2. 编写/绑定 LAZ→LAZ 适配命令输出 semantic_id 与 tree_id。"
            ),
        ),
        ModelSpec(
            model_id="tls2trees",
            name="TLS2trees",
            role="热带/阔叶复杂林分",
            category="forest_dl",
            applicable_data="高复杂度阔叶林 / 热带雨林 TLS & MLS 点云",
            metrics_summary="Methods in Ecology and Evolution 2023 (Wilkes et al.)；FSCT 语义 + 图最短路径单木聚类",
            status="unconfigured",
            is_builtin=False,
            gpu_note="支持 Docker 容器化部署，大幅缓解阔叶混交林的过分割与欠分割问题",
            description="面向复杂阔叶/热带林的开源实例分割流水线（github.com/philwilkes/TLS2trees），先语义分离木质部再沿枝干图拓扑聚合全树。",
            install_steps=(
                "1. 克隆 https://github.com/philwilkes/TLS2trees 或拉取官方 Docker 镜像。\n"
                "2. 配置外部命令模板（{input_laz} -> {output_laz}）即可一键调用并在本软件内人工精修。"
            ),
        ),
        ModelSpec(
            model_id="forpt",
            name="ForPT (森林基础模型)",
            role="观察对象 / 预留接口",
            category="forest_dl",
            applicable_data="多源森林三维点云（arXiv:2609.24787）",
            metrics_summary="森林领域 3D 基础大模型，实例分割微调权重尚未公开",
            status="reserved",
            is_builtin=False,
            gpu_note="预留接口，待官方释放实例分割权重后接入",
            description="森林三维点云预训练基础模型观察接口，支持后续通过 LAZ→LAZ 插件无缝接入。",
            install_steps="【观察对象 / 预留接口】待官方公开实例分割权重后，通过外部 LAZ→LAZ 命令模板接入。",
        ),
        # ==================== 3. Universal 3D Foundation & General Models ====================
        ModelSpec(
            model_id="point_sam",
            name="Point-SAM / SAM3D (通用万物 3D 分割)",
            role="通用 3D 提示大模型",
            category="general_dl",
            applicable_data="任意室外/室内三维点云（建筑、车辆、家具、树木、工业零件、城市街景）",
            metrics_summary="ICLR 2025 Point-SAM / SAM3D；零样本三维提示分割与全景自动实例分割",
            status="unconfigured",
            is_builtin=False,
            gpu_note="支持点提示与全场景网格采样提示；8GB 显存建议按 20–50 万点分块推理",
            description="三维领域的 Segment Anything 通用大模型，突破林业局限，支持零样本分割任意类别三维物体。",
            install_steps=(
                "1. 在 WSL2 / Linux CUDA 环境克隆 Point-SAM (github.com/zyc00/Point-SAM) 或 SAM3D。\n"
                "2. 下载 HuggingFace 预训练权重。\n"
                "3. 绑定 LAZ→LAZ 推理命令模板，自动输出每个 3D 物体的 instance_id (tree_id) 与置信度。"
            ),
            params=[
                ModelParamSpec("num_prompts", "自动网格提示点数", "int", 256, 32, 2048, 32),
                ModelParamSpec("iou_threshold", "掩码 NMS 阈值", "float", 0.50, 0.2, 0.9, 0.05),
            ],
        ),
        ModelSpec(
            model_id="sonata_ptv3",
            name="Point Transformer V3 / Sonata",
            role="通用 3D 基础骨干",
            category="general_dl",
            applicable_data="通用室内/室外/城市/林业三维点云语义与实例分割（SOTA 骨干）",
            metrics_summary="CVPR 2024 PTv3 / CVPR 2025 Sonata 自监督 3D 基础模型；Pointcept 生态原生支持",
            status="unconfigured",
            is_builtin=False,
            gpu_note="需 PyTorch CUDA + spconv/FlashAttn（sm_61 P4000 关闭 FlashAttn 使用标准 Attention 模式即可运行）",
            description="Pointcept 生态主力通用三维点云基础模型，适合跨领域（城市、矿山、林业、室内）统一语义与实例标注。",
            install_steps=(
                "1. 在 WSL2 / Docker 安装 Pointcept (github.com/Pointcept/Pointcept) 与 Sonata 预训练权重。\n"
                "2. 注意：Quadro P4000 (sm_61) 请在配置中设 `enable_flash=False` 以兼容 Pascal 架构。\n"
                "3. 在此配置 LAZ→LAZ 推理脚本命令。"
            ),
        ),
        ModelSpec(
            model_id="pointnext",
            name="PointNeXt (轻量化语义分割)",
            role="8GB 显存友好通用",
            category="general_dl",
            applicable_data="通用工程/矿山/道路/靶球/工业/林业点云语义分割（与 LidarWorks 分类网络同源）",
            metrics_summary="NeurIPS 2022；高速轻量、无稀疏卷积编译门槛，Quadro P4000 推理极快",
            status="unconfigured",
            is_builtin=False,
            gpu_note="显存占用低（<4GB），Windows 原生或 WSL2 + PyTorch 2.0.1+cu118 均可稳定运行",
            description="高效局部特征聚合（LFA）点云分割网络，非常适合 8GB 显存工作站执行自定义类别语义预标注。",
            install_steps=(
                "1. 克隆 https://github.com/guochengqian/PointNeXt 并加载对应场景权重（如 S3DIS / SemanticKITTI / 自训练权重）。\n"
                "2. 绑定 LAZ→LAZ 推理脚本输出 semantic_id 与可选实例聚类 ID。"
            ),
        ),
        ModelSpec(
            model_id="custom_plugin",
            name="自定义外部模型插件 (通用契约)",
            role="任意外部模型接入",
            category="general_dl",
            applicable_data="任意自定义深度学习模型（本地 Python / Conda / WSL2 / Docker / 远程 HTTP 客户端）",
            metrics_summary="统一 LAZ 输入 → LAZ 输出契约（tree_id, semantic_id, confidence，点序严格不变）",
            status="unconfigured",
            is_builtin=False,
            gpu_note="完全隔离在独立进程中运行，与本软件 GUI 零依赖冲突",
            description="面向科研与工程团队的万能插件接口：将任意自有脚本、Docker 容器或云端推理服务一键接入软件工作流。",
            install_steps=(
                "1. 点击下方「配置外部推理命令」。\n"
                "2. 填入任意可执行命令，可使用占位符：\n"
                "   {input_laz}   - 临时输入点云 LAZ（世界坐标）\n"
                "   {output_laz}  - 约定的输出 LAZ（须含 tree_id、semantic_id，可选 confidence，点序不变）\n"
                "   {params_json} - 参数 JSON 文件路径\n"
                '示例：python D:\\models\\my_seg.py --in "{input_laz}" --out "{output_laz}"'
            ),
        ),
    ]
    registry = {m.model_id: m for m in models}
    registry["axis_forest"] = replace(
        registry["geometric_forest"],
        model_id="axis_forest",
        name="分层树轴",
        role="倾斜树干与密林",
        applicable_data="带地面的密集手持或站式扫描，树干下部至少约两米可见。",
        description="通过多高度截面一致性判断倾斜，沿稳健估计的树轴逐层分配冠层。树干证据不足时退回竖直竞争。",
        metrics_summary="适合有倾斜趋势的连续树干。林下遮挡严重时可能漏树；完整竖直林分也可用树干竞争。",
        params=[
            ModelParamSpec("axis_strength", "树轴倾斜补偿", "float", 0.8, 0.0, 1.5, 0.1),
            *registry["geometric_forest"].params,
        ],
    )
    registry["treelearn_tls"] = replace(
        registry["treelearn"],
        model_id="treelearn_tls",
        name="TreeLearn · TLS",
        role="地面激光扫描",
        applicable_data="地面站式 TLS 林分，保留地面和林下植被，坐标单位为米。",
        metrics_summary="Cherlet 等，多样地 TLS 微调权重。与 MLS 版共享网络结构，非同一组权重。",
        description="使用 TreeLearn_finetuned_weights_all.pth 对三维点云执行稀疏卷积推理和偏移聚类。",
        install_steps="在本机 TreeLearn 环境的 models/weights 下放置 TreeLearn_finetuned_weights_all.pth，重启后自动识别。\n"
        "来源：W. Cherlet 等，Benchmarking tree instance segmentation of terrestrial laser scanning point clouds. "
        "DOI: 10.1016/j.isprsjprs.2025.10.033 · Zenodo 16875688 · CC BY 4.0。",
    )
    for preset, name, scope in [
        ("mls", "TreeX · MLS", "手持激光扫描，稠密地面回波"),
        ("uls", "TreeX · ULS", "带树干回波的低空扫描，不适合仅树顶数据"),
    ]:
        mid = "treex_" + preset
        registry[mid] = ModelSpec(
            model_id=mid,
            name=name,
            role="截面拟合与三维生长",
            category="forest_dl",
            applicable_data=scope,
            metrics_summary="硬分配结果，不是标定过的概率。地面或树干回波不足时可能漏检。",
            status="unconfigured",
            is_builtin=False,
            gpu_note="隔离的 PointTree 2.1.0 · CPU",
            description="使用 PointTree 原生 TreeX 检测树干并沿三维结构生长，不使用已有的标注。MLS 为 PSAM 适配参数；ULS 基于上游稀疏预设。均关闭固定强度阈值。",
            install_steps="详见随附的 PSAM_RESEARCH.md。需要外置 .venv_pointtree、PointTree 及 tools/treex_laz.py。仅在可信环境完成安装后使用。",
        )
    return registry


def configure_external_model(spec: ModelSpec, command_template: str, working_dir: str = "") -> None:
    cmd = command_template.strip()
    spec.command_template = cmd
    spec.working_dir = working_dir.strip()
    if not spec.is_builtin:
        if cmd:
            spec.status = "ready"
        else:
            spec.status = "reserved" if spec.model_id == "forpt" else "unconfigured"


def _user_model_config_path() -> Path:
    import os

    base = os.environ.get("LOCALAPPDATA") or str(Path.home())
    cfg_dir = Path(base) / "PSAM"
    return cfg_dir / "model_configs.json"


def save_user_model_configs(models: Dict[str, ModelSpec]) -> Path:
    """Persist configured external model commands to %LOCALAPPDATA%\\PSAM\\model_configs.json."""
    path = _user_model_config_path()
    path.parent.mkdir(parents=True, exist_ok=True)
    payload = {
        mid: {"command_template": m.command_template, "working_dir": m.working_dir}
        for mid, m in models.items()
        if not m.is_builtin and m.command_template
    }
    path.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
    return path


def detect_local_treelearn_command(
    search_roots: Optional[List[Path]] = None, *, tls: bool = False
) -> Optional[tuple[str, str]]:
    """Auto-detect local TreeLearn runtime (.venv_treelearn + adapter script + .pth weights)."""
    roots: List[Path] = []
    if search_roots is not None:
        roots.extend(search_roots)
    # Check relative to source repo and common frozen exe parent layouts
    here = Path(__file__).resolve().parent.parent.parent
    if search_roots is None:
        roots.append(here)
    import sys

    if search_roots is None and getattr(sys, "frozen", False):
        exe_dir = Path(sys.executable).resolve().parent
        roots.extend([exe_dir, exe_dir.parent, exe_dir.parent.parent])

    weight_names = (
        ("TreeLearn_finetuned_weights_all.pth",)
        if tls
        else (
            "model_weights_with_small_20241213.pth",
            "model_weights_20241213.pth",
            "model_weights_diverse_training_data.pth",
        )
    )
    for root in roots:
        py = root / ".venv_treelearn" / "Scripts" / "python.exe"
        script = root / "models" / "treelearn_infer_laz.py"
        if not (py.exists() and script.exists()):
            continue
        for wname in weight_names:
            wpath = root / "models" / "weights" / wname
            if wpath.is_file() and wpath.stat().st_size > 1_000_000:
                cmd = (
                    f'"{py}" "{script}" '
                    f'--input "{{input_laz}}" --output "{{output_laz}}" '
                    f'--weights "{wpath}" --params "{{params_json}}"'
                )
                return cmd, str(root)
    return None


def detect_local_treex_command(preset, search_roots=None):
    import sys

    if preset not in ("mls", "uls"):
        raise ValueError("Invalid TreeX preset")
    roots = [Path(__file__).resolve().parents[2]] if search_roots is None else list(search_roots)
    if search_roots is None and getattr(sys, "frozen", False):
        roots.extend(list(Path(sys.executable).resolve().parents)[:3])
    for root in roots:
        env = root / ".venv_pointtree"
        exe = env / "Scripts/python.exe"
        adapter = root / "tools/treex_laz.py"
        if exe.is_file() and adapter.is_file() and (env / "psam-ready").is_file():
            return f'"{exe}" "{adapter}" --preset {preset} "{{input_laz}}" "{{output_laz}}"', str(root)
    return None


def load_user_and_detected_model_configs(models: Dict[str, ModelSpec]) -> List[str]:
    """Load persisted model configs and auto-detect locally installed TreeLearn runtime."""
    activated: List[str] = []
    cfg_path = _user_model_config_path()
    if not cfg_path.exists():
        cfg_path = cfg_path.parent.parent / "CloudLabel3D" / cfg_path.name  # Read-only migration.
    if cfg_path.exists():
        try:
            saved = json.loads(cfg_path.read_text(encoding="utf-8"))
            for mid, cfg in saved.items():
                if mid in models and not models[mid].is_builtin:
                    cmd = str(cfg.get("command_template", "")).strip()
                    cwd = str(cfg.get("working_dir", "")).strip()
                    if cmd:
                        configure_external_model(models[mid], cmd, cwd)
                        activated.append(mid)
        except Exception:
            pass

    for mid in ("treelearn", "treelearn_tls", "treex_mls", "treex_uls"):
        if mid not in models or models[mid].status == "ready":
            continue
        detected = (
            detect_local_treex_command(mid[6:])
            if mid.startswith("treex_")
            else detect_local_treelearn_command(tls=mid == "treelearn_tls")
        )
        if detected is not None:
            cmd, cwd = detected
            configure_external_model(models[mid], cmd, cwd)
            activated.append(mid)
    return activated


def run_model_inference(
    spec: ModelSpec,
    cloud: PointCloudData,
    param_values: Optional[Dict[str, object]] = None,
    protected_mask: Optional[np.ndarray] = None,
    progress_cb: ProgressCallback = None,
) -> SegmentationOutput:
    """Execute a registered model (built-in or isolated external LAZ->LAZ subprocess)."""
    vals = spec.default_param_values()
    if param_values:
        vals.update(param_values)

    if protected_mask is not None:
        protected_mask = np.asarray(protected_mask, dtype=bool)
        if protected_mask.shape != (cloud.num_points,):
            raise ValueError("保护范围与工作点数不一致。")
        if not protected_mask.any():
            protected_mask = None

    # Share sensor data, not the editable labels. A new run must see the same
    # input as a first run, even if a LAZ adapter reads or echoes input fields.
    cloud = copy(cloud)
    for attr, fill in (("instance_id", 0), ("semantic_id", 0), ("confidence", 1)):
        original = getattr(cloud, attr)
        labels = np.full_like(original, fill)
        if protected_mask is not None:
            np.copyto(labels, original, where=protected_mask)
        setattr(cloud, attr, labels)
    if spec.is_builtin:
        start_id = cloud.next_instance_id() if protected_mask is not None else 1
        if spec.model_id in ("stem_paths", "voxel_dbscan"):
            return run_voxel_graph(cloud, vals, protected_mask, progress_cb, forest=spec.model_id == "stem_paths")
        if spec.model_id in ("geometric_forest", "axis_forest"):
            return run_forest_baseline(
                cloud,
                params=ForestBaselineParams.from_dict(vals),
                axis_strength=float(vals["axis_strength"]) if spec.model_id == "axis_forest" else None,
                protected_mask=protected_mask,
                start_instance_id=start_id,
                progress_cb=progress_cb,
            )
        if spec.model_id == "slam_forest":
            from .slam_forest import run_slam_forest

            return run_slam_forest(cloud, vals, protected_mask, progress_cb)
        if spec.model_id == "csf_voronoi_forest":
            return run_csf_voronoi_forest(
                cloud,
                params=CsfVoronoiParams.from_dict(vals),
                protected_mask=protected_mask,
                start_instance_id=start_id,
                progress_cb=progress_cb,
            )
        if spec.model_id == "watershed_chm_forest":
            return run_watershed_chm(
                cloud,
                params=WatershedChmParams.from_dict(vals),
                protected_mask=protected_mask,
                start_instance_id=start_id,
                progress_cb=progress_cb,
            )
        if spec.model_id == "geometric_general":
            return run_general_clustering(
                cloud,
                params=GeneralClusteringParams.from_dict(vals),
                protected_mask=protected_mask,
                start_instance_id=start_id,
                progress_cb=progress_cb,
            )
        raise ValueError(f"未知内置模型：{spec.model_id}")

    if spec.status != "ready" or not spec.command_template.strip():
        raise ModelNotConfiguredError(spec)

    return _run_external_laz_plugin(spec, cloud, vals, protected_mask=protected_mask, progress_cb=progress_cb)


def _run_external_laz_plugin(
    spec: ModelSpec,
    cloud: PointCloudData,
    param_values: Dict[str, object],
    protected_mask: Optional[np.ndarray],
    progress_cb: ProgressCallback,
) -> SegmentationOutput:
    if progress_cb:
        progress_cb(5, f"准备调用外部模型「{spec.name}」：导出临时输入 LAZ...")

    with tempfile.TemporaryDirectory(prefix="pcl_plugin_") as tmpdir:
        tmp = Path(tmpdir)
        in_laz = tmp / "input.laz"
        out_laz = tmp / "output.laz"
        params_json = tmp / "params.json"
        params_json.write_text(json.dumps(param_values, ensure_ascii=False, indent=2), encoding="utf-8")

        export_laz(cloud, in_laz, plugin_rows=True)

        cmd_str = spec.command_template.format(
            input_laz=str(in_laz),
            output_laz=str(out_laz),
            params_json=str(params_json),
        )
        if progress_cb:
            progress_cb(20, f"外部进程推理中：{spec.name}...")

        cwd = spec.working_dir if spec.working_dir and Path(spec.working_dir).exists() else None
        proc = subprocess.run(
            cmd_str,
            shell=True,
            creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            cwd=cwd,
            capture_output=True,
            text=True,
            encoding="utf-8",
            errors="replace",
        )
        if proc.returncode != 0:
            err_tail = (proc.stderr or proc.stdout or "").strip()[-1500:]
            raise RuntimeError(
                f"外部模型「{spec.name}」执行失败 (退出码 {proc.returncode})。\n"
                f"命令：{cmd_str}\n\n输出日志：\n{err_tail}"
            )

        if not out_laz.exists():
            raise RuntimeError(
                f"外部模型「{spec.name}」未生成约定的输出文件：{out_laz}\n"
                f"请检查插件脚本是否按契约写入 {{output_laz}}。"
            )

        if progress_cb:
            progress_cb(85, "读取外部模型预测结果并验证契约...")

        las = laspy.read(str(out_laz))
        if len(las.points) != cloud.num_points:
            raise RuntimeError(
                f"外部模型输出点数不匹配：输入 {cloud.num_points:,} 点，输出 {len(las.points):,} 点。"
                f"插件契约要求保持点序与点数完全一致。"
            )

        # A matching count alone does not guarantee labels align after an external sort.
        for axis, coord in enumerate((las.x, las.y, las.z)):
            if not np.allclose(np.asarray(coord) - cloud.origin[axis], cloud.xyz[:, axis], rtol=0, atol=0.00051):
                raise RuntimeError("输出点坐标或点序变化，已停止回填。请保留输入 LAZ 的毫米精度与点序。")
        dims = set(las.point_format.dimension_names)
        if "psam_row" in dims and not np.array_equal(
            np.asarray(las["psam_row"]), np.arange(cloud.num_points, dtype=np.uint32)
        ):
            raise RuntimeError("外部模型重排了原始行号，已停止回填。")
        if spec.model_id == "segmentanytree_v2" and {"PredInstance", "PredSemantic"} <= dims:
            # Upstream keeps all original attributes, including the input's
            # old annotations. Only the new prediction columns are outputs.
            pred, classes = satv2_labels(las)
            if not pred.any():
                raise RuntimeError("未检出有效单木，原标注未修改。")
            for key, array in [
                ("tree_id", pred),
                ("semantic_id", classes),
                ("confidence", np.ones(len(pred), np.float32)),
            ]:
                if key not in dims:
                    las.add_extra_dim(laspy.ExtraBytesParams(name=key, type=array.dtype))
                las[key] = array
            dims = set(las.point_format.dimension_names)
        tree_dim = next((k for k in ("tree_id", "instance_id", "treeID", "TreeID") if k in dims), None)
        if tree_dim is None or "semantic_id" not in dims:
            raise RuntimeError(
                f"外部模型输出 LAZ 缺少必要字段（需要 tree_id 和 semantic_id，实际字段：{sorted(dims)}）。"
            )

        for key in (tree_dim, "semantic_id"):
            raw = np.asarray(las[key])
            if raw.size and (
                raw.min() < 0 or raw.max() > np.iinfo(np.int32).max or not np.all(raw == raw.astype(np.int32))
            ):
                raise RuntimeError(f"外部模型输出的 {key} 不是有效的非负实例或类别编号。")
        pred_inst = np.asarray(las[tree_dim], dtype=np.int32)
        if spec.model_id.startswith("treex_") and not np.any(pred_inst):
            raise RuntimeError(
                "TreeX 未检出有效树干，未修改任何标注。请检查密度、地面与树干是否完整，或换用树干竞争。"
            )
        pred_sem = np.asarray(las["semantic_id"], dtype=np.int32)
        pred_conf = (
            np.asarray(las["confidence"], dtype=np.float32)
            if "confidence" in dims
            else np.ones(cloud.num_points, dtype=np.float32)
        )

        if not np.isfinite(pred_conf).all():
            raise ValueError("外部模型返回了无效置信度，未写入。")
        if protected_mask is not None and np.any(protected_mask):
            out_inst = cloud.instance_id.copy()
            out_sem = cloud.semantic_id.copy()
            out_conf = cloud.confidence.copy()
            free = ~protected_mask
            offset = cloud.next_instance_id() - 1
            if int(pred_inst.max(initial=0)) + offset > np.iinfo(np.int32).max:
                raise ValueError("新实例编号超出范围，未写入。")
            shifted_inst = np.where(pred_inst > 0, pred_inst + offset, 0)
            out_inst[free] = shifted_inst[free]
            out_sem[free] = pred_sem[free]
            out_conf[free] = pred_conf[free]
        else:
            out_inst, out_sem, out_conf = pred_inst, pred_sem, pred_conf

        n_inst = int(len(np.unique(out_inst[out_inst > 0])))
        msg = f"外部模型「{spec.name}」推理完成：检出 {n_inst} 个实例"
        if progress_cb:
            progress_cb(100, msg)
        return SegmentationOutput(out_inst, out_sem, out_conf, n_inst, msg)
