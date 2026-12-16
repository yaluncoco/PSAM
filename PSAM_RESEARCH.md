# PSAM 1.5.0｜点云交互、算法对照与标注交换

> 这是 1.5.0 的模型与实测记录。1.7.0 已增加 SLAM 单木档案法、分割后自动测量及专题着色，字段与统计以 [训练与林分指南](TRAINING_AND_STAND.md) 为准。

2026-12-13 · Windows x64 · NVIDIA Quadro P4000 8 GB · OpenGL 4.6，驱动 556.39

## 先看结论

- **点不跟屏幕走，跟实测回波走。** 旋转相机，二维标记理应移动。旧版真正的问题是负点可能优先选中遮挡后的橙色点，标记也可能盖在前景物体上。新版共用深度与点号，遮挡时不显示标记。看左侧行号判断是否还是原点，`G` 返回最近一次有效点选的视角。
- **默认仍是树干竞争。** 在本地三块手持样地上，它比本轮加入的其他方法更接近已有预标注，且准备快。但这不是经过盲审的精度排名。另一个公开人工标注林分 L1W 的结果相反：TreeLearn 的优势明显。没有单一方法能代替复核。
- **先选点，再比较，不重瞄。** 新实例第一次点选后，预览卡提供「同点对比」。可比较树干竞争和分层树轴，或在同一套 TreeLearn 特征上比较中心投票和深度特征。可以原样换回，确认前不写标签。已经补点或排除后不再切初始候选，避免覆盖修正历史。
- **输出选择取决于用途。** 继续编辑存工程；交付测绘点云选保留原始记录；只需人工实际操作过的采样集合，选保留工作点的原始记录。训练包使用工作点顺序和局部米坐标，另带行号、类别和原点。不要把回填出的新点当作又做了一次逐点人工标注。

快速操作见 [使用说明](README.md) 与 [点击指南](PROMPT_GUIDE.md)。以下记录实现依据、结果和不能由结果推断的内容。

## 1. 视图和拾取改了什么

本地参考是技术档案中的《01_软件全景与架构》：将实测点回波、深度增强、环境遮蔽与连续表面渲染分开。没有加载旧软件的私有 DLL，也没有把高斯面片当作实际点。应用外壳使用参考图提供的浅灰分区、低对比边框、深色主按钮和暖色图层标识。第二张参考图的三圆标识按几何重绘，透明底，Windows 图标内含 16–256 px 共十档，小尺寸略加粗。首次启动只给出打开文件和演示入口；有数据再展示模型与实例。

| 观察或参考 | 本版选择 | 直接影响 |
| --- | --- | --- |
| [Potree 拾取实现](https://github.com/potree/potree/blob/develop/src/PointCloudOctree.js) 在光标附近读取离屏点号 | 工作点在同一次绘制中输出颜色与 24 位绘制序号，共用深度检测；序号再查回工作行，不把显示子集的顺序当作源行。 | 正负点遵守同一前景规则；5 个逻辑像素内就近吸附，空白不造点。按实际设备像素换算。 |
| 旧版标记独立绘制，无法知道是否被挡 | 使用刚完成帧的视图与投影矩阵。标记附近 3×3 物理像素须出现同一个点号，不能拿旁边的点代替。CPU 兼容路径按像素、深度、绘制顺序选择。 | 旋转、平移、缩放和正交/透视切换只重投影，不重新分割。遮挡、视野外或被图层过滤时隐藏符号，提示本身仍有效。 |
| [CloudCompare](https://github.com/CloudCompare/CloudCompare) 的深度增强思路；原图和标注需要对照 | 默认黑底正交、单像素、最近回波。1/2/5 像素三尺度深度差叠加方向明暗和远近衰减。橙色保留回波明暗，不插值填洞。 | 图层中可关 EDL。放大后的空隙是真实采样空隙；亮度增强不修改坐标、强度和标签。 |
| [point_labeler](https://github.com/jbehley/point_labeler) 的图层筛选、分块上下文与 [SUSTechPOINTS](https://github.com/naurril/SUSTechPOINTS) 的聚焦检查 | 分离浏览层、工作点、候选和已确认标签。`F` 聚焦，`G` 复位到提示，`V` 只读对照，`I` 隔离实例。 | 大文件浏览可保留原始扫描；在原色/标量视图按 `V` 可同视角回看全部回波，期间不拾取。没有拿 3D 框代替逐点实例。 |

**实机检查。** 样地 0051：在 125% 缩放下用真实 Qt 鼠标事件选中 #197 的原始行 `149580`（零起算），局部 XYZ 为 `(17.713, 6.372, 1.157)` m，原实例 99,641 点。连续四次改变角度、平移和缩放，并切换投影，断言首点行号、三维坐标及整张选区逐位不变；`G` 回到相同拾取结果。另在共用一个屏幕像素的前后两点上，验证后景橙色点不会截获右键。计算测试覆盖 1 / 1.25 / 1.5 / 2 倍缩放，另用 Qt 缩放因子重跑显卡拾取测试。窗口检查覆盖 1410×850 和 1040×665 逻辑像素。

**大场景检查。** 25,183,760 个原始回波，工作点 2,654,647，体素 0.257 m。真实渲染中，点击模式工作行 `2496683` 对应原始行 `24590593`。`F` 聚焦后 `V` 恢复全量扫描，右键没有加入提示，`G` 回到同一原始行，取消后没有新增标签。3200 万点是保留额外原始显示层的上限，不是能处理的最大文件点数。显存不足、重开工程、无原始缓存时，用工作点对照。

## 2. 为什么接入这些模型

| 一手资料 | 可借鉴之处 | 判断和实际交付 |
| --- | --- | --- |
| [PointTree](https://github.com/ai4trees/pointtree) · [TreeX 实现](https://github.com/ai4trees/pointtree/blob/main/src/pointtree/instance_segmentation/_tree_x_algorithm.py) · [论文](https://arxiv.org/abs/2509.03633) | 无监督树干截面与三维结构生长，不需要为每种设备重新训练 | 已实际安装 2.1.0 并接入自动与首点流程。MLS 为本机调参，ULS 基于上游预设；是一个算法两种配置，并非两个网络。点稀、无树干时不要硬套。 |
| [TreeLearn](https://github.com/ecker-lab/TreeLearn) · [训练输入](https://github.com/ecker-lab/TreeLearn/blob/main/tree_learn/util/data_preparation.py) · [TLS 检查点](https://zenodo.org/records/16875688) | 树木概率、局部特征、偏移和垂直度可复用于多轮提示 | 已有 MLS 和 TLS 是同一网络的两组权重。本版增加投票与混合解码，保留旧特征法。点选精度在本地运行 PSAM 的解码器测量，不等于作者整林分割结果。 |
| [SelectAnyTree](https://github.com/thanhhff/SelectAnyTree) · [论文](https://arxiv.org/abs/2606.27491) · [AGILE3D](https://github.com/ywyue/AGILE3D) | 点击极性、三维上下文、掩码反馈；AGILE3D 还研究并行修正多个对象 | 核对的 SelectAnyTree 仓库快照仍未提供可运行的官方网络与检查点。PSAM 用自己的候选和局部图修正，一次编辑一个实例；没有移植其官方网络，也不借用论文分数。 |
| [Point-SAM](https://github.com/zyc00/Point-SAM) · [预训练模型](https://huggingface.co/yuchen0187/Point-SAM/tree/main) | 通用三维提示模型，值得用于局部目标 | 上游 ViT-L、PyTorch ≥2.1、自定义 CUDA 算子与本机 TreeLearn 的 Torch 2.0.1 运行栈不同。未混装，也未把通用集结果当成本林场精度。后续优先对单木局部块验证，不直接吞整片 2500 万点扫描。 |
| [SegmentAnyTree 原版](https://github.com/SmartForest-no/SegmentAnyTree) · [V2 仓库](https://github.com/SmartForest-no/SegmentAnyTreeV2) · [预测入口](https://github.com/SmartForest-no/SegmentAnyTreeV2/blob/main/segmentanytreev2/predict.py) | 从重叠窗口融合实例，再按逆体素索引恢复点序。区分推理语义码和训练语义码。 | 已纠正旧面板“无权重”的说法。支持原生预测 LAZ 导入、训练格式、Linux/WSL 外置 CLI 适配。本机 8 GB 低于上游 16 GB 要求，未运行其网络。接口用替身程序校验文件契约，不计入 11 个本机可运行项。 |
| [Treeiso](https://github.com/truebelief/artemis_treeiso) · [TLS2trees 维护仓库](https://github.com/tls-tools-ucl/TLS2trees) | 图分割可以跨层恢复树形；木质部先验能改善树干归属 | 先解决可见回波、候选归属和保留点序。当前内置枝干路径不是 Treeiso 的 Cut Pursuit；没有可靠木质部标签时不把粗分类当作 TLS 组分真值。 |
| [SAMPart3D](https://github.com/Pointcept/SAMPart3D) · [Pointcept](https://github.com/Pointcept/Pointcept) | 物体部件和稀疏三维骨干是不同问题 | 网格多视角部件分割需要额外数据；骨干本身没有可直接使用的森林实例头。暂不把两者做成可运行的单木模型。 |

### 模型设置与交互架构

1. **几何方案。** 旧树干竞争的种子仍是保守起点。新增分层树轴：在 0.50–4.55 m 范围取 9 个 0.45 m 截面，裁去离群半径后迭代拟合圆，用成对斜率中位数过滤坏层。只有支持度达 4.2、跨层高度至少 2.6 m 且倾斜量至少 0.095 m/m 才补偿；冠层分配按半米层计算，总水平位移不超过 2 m。拟合失败保留竖直种子。第一版直接丢弃坏种子，0051 首点重合度仅 0.4522 / 0.5043；保留种子再设证据门槛后为 0.7148 / 0.7639。这里是开发过程，不是独立验证。
2. **深度特征。** TreeLearn 每个场景保留最近一套权重的编码。偏移后的高垂直度候选在 15 cm 平面网格投票，约 19 cm 平滑后寻找局部峰，3 m 外不强行认领。超大网格、证据不足或候选过小时，退回特征。混合模式仅在首点离地 0.35–4.0 m 时优先走投票；高位默认走特征。若两者都产生候选，可用「同点对比」手动看另一种结果，不需要再次运行 GPU。
3. **交互和保护。** `PromptSession` 明确区分首点、后续正负点、候选和已确认数据。同点对比换回的是原始会话，不是再次随机取样。已有实例即使选择了尚未预热的神经网络也会直接载入原掩码。预览不进入工程，确认时生成一次可撤销差量。正负点、历史游标和点选相机同步，撤点后重新分支不保留废弃的视角。
4. **缓存与进程。** 几何候选按当前场景、方法和参数复用，调参后旧结果失效。修改某个外部命令时清除相应候选。GPU 和 PointTree 各用独立进程，避免不同 Torch / NumPy 栈冲突。临时插件输入加 `psam_row`；返回时核对点数、毫米坐标、标签范围及保留的行号，可捕捉相同坐标的两次回波交换。第三方若丢弃 `psam_row`，只能检验坐标顺序，无法辨认完全重合的换行。只配置可信脚本，不从工程执行命令。

## 3. 验证结果：不要混用三种证据

**计分方式。** 对每个参考实例先确定同一组点选行，然后清空模型可见的实例、语义和置信度信息；模型只看点云及允许的传感信息。每棵分别独立点两次：离地 0.9–1.7 m 的回波按行序取中间点；高度 85–96 百分位带内取最接近该带 XY 中位位置的回波。每次只算一次首点，无人为补选。IoU = 预测与参考的交集点数 / 并集点数；按树等权。下表均是**树干 / 树冠**，不是检测 F1，也不测用户点得准不准。候选失败后的回退也计入。

### A. 人工标注的公开林分 L1W

来自 [TreeLearn 数据集](https://doi.org/10.25625/VPMPID) 和 [作者下载清单](https://github.com/ecker-lab/TreeLearn/blob/main/tree_learn/util/download.py)。输入是 20,434,648 点的评测版 L1W，使用作者的 156 个完整树号清单，不是把整片林中所有树都当成已标注。文件标识：[GOKV7W](https://doi.org/10.25625/VPMPID/GOKV7W)、[WTIB7F](https://doi.org/10.25625/VPMPID/WTIB7F)。

切成 9 个互不重叠的 30 m 方窗，X 起点 −45 / −15 / 15 m，Y 起点 −15 为开发组，15 和 −45 两行只在方案确定后评测。保留邻近点，要求作者清单内、两类点击均可采样、树干点离窗边至少 2 m。用实际点击行和树号逐条校验，开发组 38 个树号，留出组 72 个树号，合计 110 个不重复的参考 ID。未入选的 46 棵不计分。

| 首点方法 | 开发 3 窗 · 38 | 留出 6 窗 · 72 | 留出 IoU ≥ 0.80 的树数 |
| --- | ---: | ---: | ---: |
| 树干竞争 | 0.4131 / 0.4012 | 0.4326 / 0.4373 | 1 / 1 |
| 分层树轴 | 0.4138 / 0.4043 | 0.4399 / 0.4480 | 0 / 0 |
| TreeLearn MLS 特征 | 0.7526 / 0.6905 | 0.7656 / 0.6889 | 40 / 39 |
| MLS 全高度投票（实验对照） | 0.7646 / 0.6849 | 0.7742 / 0.7207 | 44 / 43 |
| **MLS 混合** | **0.7646 / 0.6905** | **0.7742 / 0.6889** | **44 / 39** |

**怎样解释 0.0086 的均值提升？** 相比原特征法，留出组树干点 29 棵提高、3 棵持平、40 棵降低；6 个窗口中 3 个提高、3 个降低。固定随机种子 310，按树成对重采样一万次，平均差的 2.5%–97.5% 分位为 −0.0141 到 +0.0354，跨过 0。这个区间仅描述同林分树号的波动，未消除空间相关性。中位 IoU 从 0.8272 到 0.8585，但不能据此承诺新方法每棵都好。全高度投票的树冠在开发组略降、留出组反而更好，因此保留可逆的手动对比，没有见到留出分数后再改门槛。

窗口截断树冠、样本筛选和同一林分的空间相关性都会影响结果。这里“留出”仅针对本次解码调参，不证明某个上游检查点从未接触该林分。结果不是作者的全场基准，也不能推断所有树种或所有仪器的水平。

### B. 三个本地样地：只有预标注，不是真值

| 方法 | 0051 · 21 个 ID | 0068 · 26 个 ID | 0040 · 25 个 ID | 三块按样本数加权 |
| --- | ---: | ---: | ---: | ---: |
| 树干竞争 | .7434 / .7638 | .8243 / .8565 | .8386 / .9023 | **.8057 / .8454** |
| 分层树轴 | .7148 / .7639 | .7489 / .7345 | .8339 / .8965 | .7685 / .7993 |
| TreeX · MLS | .6047 / .5894 | .5963 / .4708 | .7261 / .7283 | .6438 / .5948 |
| TreeX · ULS | .6433 / .6278 | .6070 / .4625 | .7204 / .7451 | .6570 / .6088 |

三块点数依次为 1,776,570 / 1,767,864 / 1,510,096。模型专属准备时间约为树干竞争 0.19–0.25 s、分层树轴 0.55–0.67 s、TreeX MLS 24–31 s、ULS 30–38 s。缓存后单次候选计算的中位数约 4–9 ms，不包括导入、地形预处理、屏幕拾取与重绘。上游 TLS/ULS 预设直接运行曾出现零候选。固定强度阈值 6000 与这批手持设备的量纲不匹配；移除该过滤并为 MLS 调节树干密度和层厚后，0051 两配置分别得到 24 / 28 个候选，不能据此说 28 优于 24。

0051 另测 GPU：MLS 特征 .3468 / .3386，混合 .3192 / .3386；TLS 特征 .3695 / .3574，混合 .3572 / .3574。每套权重编码约 16.8 s，混合复用编码。**这里测的是与既有边界的一致性。** 预标注若来自类似的几何处理，会偏向同类方法。要判断实际精度，应从误并、漏选、林缘、斜干和树冠重叠几类各抽样，盲法复核后再比较。

### C. 可控合成压力测试

普通 12 棵直立演示林：树干竞争与分层树轴均为 .9973 / .9973。再用 42、57、85、117、294 五个种子，压缩水平间距并随高度施加不同方向的倾斜，共 60 个有真值的合成实例。树干竞争为 .8888 / .8640，分层树轴为 .9399 / .9399。这证明算法在所构造的倾斜机制上有效，不代表真实林分也会获得同样增幅。真实数据应同时核对地形、遮挡和林缘。

<a id="exchange"></a>
## 4. 输出契约与对齐

**精度优先级：原记录行号 > 工作行号 > 有界几何传播。** 导入时保存工作点到原始文件的零基行号，二次体素抽稀同步筛选行号。对解压后的逐点记录、字段类型、尺度、偏移与投影记录计算 BLAKE2b 摘要。另存时逐块核对点数、代表点坐标和摘要，先写同目录临时文件，校验通过才替换目标，不得覆盖源文件。体素索引越界拒绝而非夹紧合并。参考 [laspy 的 Extra Bytes 与 VLR 文档](https://github.com/laspy/laspy/blob/master/docs/lessbasic.rst)。

| 输出或输入约定 | 行序与字段 | 注意事项 |
| --- | --- | --- |
| LAS / LAZ 保留原始记录 | 复制原有整数 XYZ、scale / offset、投影、时间、强度、RGB、回波及其他采集字段，写 `tree_id`、`semantic_id`、`confidence`，有既有 ID 别名时同步写入。`PSAM` VLR 记录类别表。 | 不把普通 LAS `classification` 猜成森林类别，不会强行改写采集分类。保留记录不等于文件字节完全相同。COPC 或波形文件不直接重建索引，使用精简输出。 |
| 抽稀后全量 | 代表点逐行精确；其余同体素，找不到则在 1.733 个体素边长内查近邻。已有标注的混合体素保留未修改的源标签与其他原实例。 | 不在可用范围内的未标注点仍未标；冠层交界是近似传播。可选仅输出工作点对应的原始记录。旧抽稀工程没有行号时不可伪造回填。 |
| `forest-patches-1` | 根据父级 `patch_project.json` 和字段共同判定。外部 0 未知、1 地、2 树；内部森林模板 0 未标、1 树、2 地。写回 `instance_id`、`semantic_id`、`train_mask` 并保留 `source_index`、`review_status`。 | 训练掩码只收紧，不把排除点重新启用。细分类保存在 `psam_class/psam_instance`，重开优先读取它们。外部编辑器若修改交付副本，应同步这两列或移除二者并按分块契约重新导入。 |
| [TreeLearn 训练数据](https://github.com/ecker-lab/TreeLearn/blob/main/docs/training.md) | `forests/plot.npy`，float32 `[x,y,z,label]`。未知、无 ID 的树、噪点、禁训点 −1；明确的非树 0；有效单木连续正 ID。 | 原 ID 映射存清单。没有可靠树干/枝叶类别时，不编造 [FOR-instance](https://zenodo.org/records/8287792) 的细粒度 `classification`。训练仍需自行划分样地并生成裁块。 |
| SegmentAnyTreeV2 | 独立预测 LAZ 没有既有主标注时，读 `PredInstance` 与 `PredSemantic`（0 地、1 木、2 叶）；工作类别把木和叶合为树，正实例优先。原始预测字段保留，最终修正写标准列。外部插件运行时优先解码新 `Pred*` 而非带回的旧标签。 | 训练是另一套码：`data/PSAM/train/plot/coord.npy` 为 N×3 float32，`segment.npy` 与 `instance.npy` 为 int32。0 无标签、1 地、2 显式树干/木质部、3 叶或整树植被代理；有效树 ID 连续正数。粗分类代理不是木叶真值，清单显式标明。 |
| [SemanticKITTI API](https://github.com/PRBonn/semantic-kitti-api/blob/master/auxiliary/laserscan.py) | `sequences/00/velodyne/000000.bin` 为小端 float32 XYZI，强度保留原单位、缺失为 0。`labels/000000.label` 小端 uint32，低 16 位语义、高 16 位实例。 | 超出 0–65535 直接拒绝。不更换工程类表，不伪造传感器位姿、标定和序列信息。它是单帧布局，不等于官方道路数据集。禁训点另见掩码。 |

三种压缩包附 `manifest.json`，含局部原点、类别、行数及源摘要。若有真实对应值，还写 `source_rows.npy`（当前源文件行）、`source_index.npy`（父扫描索引）、`train_mask.npy`。局部 XYZ 加 `world_origin` 才是世界坐标；坐标单位须为米。工作点不等于原始全量。上游训练前先核对是否需要独立验证集、强度归一化和设备坐标变换。

**实际回读。** 大扫描使用临时内存编号作为哨兵，另存到临时目录，比较全部 25,183,760 行非标注字段、每个工作点对应的 2,654,647 个源行及标注；不涉及真实标注精度。0051 另存 1,776,570 行后逐行检查父索引、复核状态、采集字段和语义映射，再读回三个训练压缩包。原有 `train_mask` 作用后 1,634,376 个树点有效，142,194 个点在 TreeLearn 中忽略，21 个有效树号；该块没有可用的地面训练样本，不能单凭它训练完整语义头。原点云大小、修改时间保持不变。另有重复 XYZ、重排、文件损坏、越界编号、原子写失败和项目重开回归测试。

<a id="runtime"></a>
## 5. 运行环境与复现

便携包只有 7 个原生 CPU 方法。当前开发机共有 11 个可直接运行的批处理配置（加 TreeX 两预设、TreeLearn 两权重），不是 11 个不同神经网络。外部适配脚本不内嵌上游模型源码、数据集或权重。使用或分发前请分别核对软件、数据与检查点授权。

**PointTree 2.1.0。** 使用独立 Windows x64 Python 3.12 环境 `.venv_pointtree`。本机 Torch 2.8.0 CPU、torch-scatter 2.1.2+pt28cpu、torch-cluster 1.6.3+pt28cpu、pointtorch 2.1.0、circle_detection 1.0.0、cloth_simulation_filter 1.1.7、laspy 2.7.0、lazrs 0.9.0。参考 [官方版本](https://pypi.org/project/pointtree/2.1.0/) 及 [PyG 对应 CPU 轮子](https://data.pyg.org/whl/torch-2.8.0+cpu.html)。不要在主环境升级 NumPy 或 Torch。

```powershell
# 仅在新机器的可信项目目录执行。本机已完成，不需要重复安装。
py -3.12 -m venv .venv_pointtree
$pt = '.\.venv_pointtree\Scripts\python.exe'
& $pt -m pip install torch==2.8.0 --index-url https://download.pytorch.org/whl/cpu
& $pt -m pip install --only-binary=:all: torch-scatter==2.1.2+pt28cpu torch-cluster==1.6.3+pt28cpu -f https://data.pyg.org/whl/torch-2.8.0+cpu.html
& $pt -m pip install pointtree==2.1.0 pointtorch==2.1.0 laspy[lazrs]==2.7.0
& $pt tools\treex_laz.py --preset mls .\sample.laz .\sample-mls.laz
& $pt tools\treex_laz.py --preset uls .\sample.laz .\sample-uls.laz
# 仅在确认两次输出与行数正确后建立就绪标记，再启动应用：
New-Item -ItemType File -Path .venv_pointtree\psam-ready
```

本机 `circle_detection` 需要 LLVM OpenMP。优先使用受信任的匹配运行时；本机使用 [conda-forge 的 llvm-openmp](https://anaconda.org/conda-forge/llvm-openmp) 的 `win-64/llvm-openmp-22.1.8-h4fa8253_3.conda`，已按发布元数据核验 SHA-256 `36951e53e6e6f75d390d04bdd460ecd055ef7c4e2167bfdc12e310efe936378a`。包内 `Library/bin/libomp.dll` 仅在外置环境 `llvm/libomp140.x86_64.dll` 下加载，保留了许可证，不改系统目录。

**TreeLearn。** 本机独立 Python 3.10、Torch 2.0.1+cu118、spconv-cu118 2.3.6，使用现有 Windows 适配器。外置部署结构和 TLS 权重归属见 [使用说明](README.md)。MLS、TLS 各自的特征和投票模式共享该权重一次编码；切换不同权重会替换深度缓存。

**SegmentAnyTreeV2。** 先在满足上游要求的独立 Linux 环境，按官方说明获取代码及 Git LFS 权重并单独跑通预测。在 Windows「全部模型 → SegmentAnyTreeV2 → 说明与配置」填写命令。下例是路径模板，按实际 WSL 发行版、项目和环境修改。适配器将 Windows 输入输出路径经 `wslpath` 转换，调用官方 CLI 后提取 `_segmented.laz`。本机只验证了输入输出契约，未验证真实 WSL/CUDA 推理。

```text
wsl.exe -d Ubuntu -- /home/user/sat/bin/python /mnt/d/Claude/PointCloudLabeler/tools/segmentanytree_v2.py --repo /home/user/SegmentAnyTreeV2 "{input_laz}" "{output_laz}"
```

**开发复现。** 先将公开数据放在本地 `build/sources`，以下命令从源码根目录运行。训练权重按授权自行准备；不要用本地预标注代替人工真值。仅跑 CPU 时给 `benchmark_l1w` 加 `--cpu`，移除其他命令中的 `--gpu` 与 `--treex`。

```powershell
$env:PYTHONUTF8=1
$py = '.\.venv\Scripts\python.exe'
& $py -m pytest -q
& $py -m tools.benchmark_tree_prompts --compact
foreach ($seed in 42,57,85,117,294) { & $py -m tools.benchmark_tree_prompts --lean --seed $seed --compact }
& $py -m tools.benchmark_tree_prompts --compact --gpu --treex "带预标注的样地.laz"
foreach ($y in -15,15,-45) {
    & $py -m tools.l1w_windows build/sources/L1W_voxelized01_for_eval.laz "build/w$y" $y
    & $py -m tools.benchmark_l1w "build/w$y" build/sources/evaluated_trees.txt --json "build/w$y.json"
}
& $py -m tools.paired_summary build/w15.json build/w-45.json
```

输入核验：L1W LAZ SHA-256 `528d92ca438488ff0a69245e5097dbb8e48f35c3707f9335196d0722f4025cf3`；评测树号清单 `32b80e7d1955a2d7d4cd092c4d355c86ab3ec8134f69bdd16d824821c692b475`。所有成对记录均含方法、树号、窗口、首点行号和两项 IoU，可在不传输原始点云的情况下重新汇总。
