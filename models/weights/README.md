# TreeLearn 本机权重

- `model_weights_with_small_20241213.pth`：已有的移动扫描（MLS）检查点。SHA-256 `513c98d44b5252bb215599b52cdc7a521ac376621738529ac79d0936b24ce1c6`。
- `TreeLearn_finetuned_weights_all.pth`：地面站扫（TLS）微调检查点。来自 [Zenodo, record 16875688](https://zenodo.org/records/16875688)，许可 [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/)，文件未经修改。大小 361,611,057 字节；已核对发布者提供的 MD5 `577847cafec23e3a5886a680687f5afd`。SHA-256 `eb01b97061047783989ea0c311f1ef6eaa2f8423b422ce0620b69e136c5cebf9`。

TLS 论文：Wout Cherlet et al. *Benchmarking tree instance segmentation of terrestrial laser scanning point clouds*. ISPRS Journal of Photogrammetry and Remote Sensing, 231 (2026), 230–247. [DOI 10.1016/j.isprsjprs.2025.10.033](https://doi.org/10.1016/j.isprsjprs.2025.10.033).

两种配置共用 TreeLearn 网络，而不是两个网络架构。便携压缩包不含此目录或 GPU 运行环境。
