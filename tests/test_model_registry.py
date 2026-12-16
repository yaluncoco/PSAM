"""Tests for Model Library metadata, unconfigured model refusal, and LAZ->LAZ subprocess contract."""

from __future__ import annotations

import sys
from pathlib import Path

import numpy as np
import pytest

from pclabeler.core.data_model import PointCloudData
from pclabeler.segmentation.model_registry import (
    ModelNotConfiguredError,
    build_default_model_registry,
    configure_external_model,
    run_model_inference,
)


def test_model_registry_completeness_and_no_fake_results() -> None:
    reg = build_default_model_registry()
    required = {
        "geometric_forest",
        "csf_voronoi_forest",
        "slam_forest",
        "watershed_chm_forest",
        "geometric_general",
        "treelearn",
        "forestformer3d",
        "segmentanytree",
        "segmentanytree_v2",
        "forainet",
        "treeiso",
        "fsct",
        "tls2trees",
        "forpt",
        "point_sam",
        "sonata_ptv3",
        "pointnext",
        "custom_plugin",
    }
    assert len(reg) >= 17
    assert required.issubset(reg.keys())

    cloud = PointCloudData(xyz=np.zeros((50, 3), dtype=np.float32), origin=np.zeros(3))
    for mid, spec in reg.items():
        assert spec.applicable_data and spec.metrics_summary and spec.install_steps
        if not spec.is_builtin:
            with pytest.raises(ModelNotConfiguredError):
                run_model_inference(spec, cloud)


def test_external_laz_to_laz_plugin_contract(tmp_path: Path) -> None:
    # Write a tiny compliant external plugin script following §4 LAZ->LAZ contract
    plugin_py = tmp_path / "dummy_plugin.py"
    plugin_py.write_text(
        """
import sys, laspy, numpy as np
in_path, out_path = sys.argv[1], sys.argv[2]
las = laspy.read(in_path)
n = len(las.points)
las["tree_id"] = np.where(np.arange(n) < n // 2, 10, 20).astype(np.int32)
las["semantic_id"] = np.ones(n, dtype=np.int32)
las["confidence"] = np.full(n, 0.92, dtype=np.float32)
las.write(out_path)
""".strip(),
        encoding="utf-8",
    )

    reg = build_default_model_registry()
    spec = reg["custom_plugin"]
    configure_external_model(spec, f'"{sys.executable}" "{plugin_py}" "{{input_laz}}" "{{output_laz}}"')
    assert spec.status == "ready"

    xyz = np.random.default_rng(3).uniform(0, 10, (120, 3)).astype(np.float32)
    cloud = PointCloudData(xyz=xyz, origin=np.array([500000.0, 4000000.0, 10.0]))
    out = run_model_inference(spec, cloud)
    assert out.num_instances == 2
    assert int(out.instance_id[0]) == 10
    assert int(out.instance_id[-1]) == 20
    assert np.allclose(out.confidence, 0.92, atol=1e-4)


def test_detect_local_treelearn_auto_discovery(tmp_path: Path) -> None:
    from pclabeler.segmentation.model_registry import detect_local_treelearn_command

    py = tmp_path / ".venv_treelearn" / "Scripts" / "python.exe"
    script = tmp_path / "models" / "treelearn_infer_laz.py"
    wt = tmp_path / "models" / "weights" / "model_weights_with_small_20241213.pth"
    py.parent.mkdir(parents=True)
    script.parent.mkdir(parents=True)
    wt.parent.mkdir(parents=True)
    py.write_bytes(b"py")
    script.write_text("# ok", encoding="utf-8")
    wt.write_bytes(b"0" * 2_000_000)

    found = detect_local_treelearn_command([tmp_path])
    assert found is not None
    cmd, cwd = found
    assert "{input_laz}" in cmd and "{output_laz}" in cmd
    assert str(wt) in cmd
    assert cwd == str(tmp_path)


def test_satv2_cli_contract_and_duplicate_row_rejection(tmp_path):
    # Stub just the upstream CLI, not an accuracy or GPU test. Keep the input
    # labels in the output so a wrong precedence rule is immediately visible.
    repo = tmp_path / "model repo"
    pkg = repo / "segmentanytreev2"
    pkg.mkdir(parents=True)
    (pkg / "__init__.py").write_text("")
    (pkg / "predict.py").write_text(
        """
import sys,laspy,numpy as np
from pathlib import Path
p=Path(sys.argv[1]);out=Path(sys.argv[sys.argv.index('--out')+1]);a=laspy.read(p)
for key,kind in [('PredInstance','i4'),('PredSemantic','u1')]:a.add_extra_dim(laspy.ExtraBytesParams(name=key,type=kind))
a.PredInstance=np.arange(len(a.points))%3;a.PredSemantic=np.arange(len(a.points))%3
if '--tta' in sys.argv:a.points.array[[0,1]]=a.points.array[[1,0]]
a.write(out/(p.stem+'_segmented.laz'))
""",
        encoding="utf8",
    )
    c = PointCloudData(np.zeros((150, 3), np.float32), np.zeros(3))
    c.instance_id[:] = 82
    c.semantic_id[:] = 1
    spec = build_default_model_registry()["segmentanytree_v2"]
    tool = Path(__file__).resolve().parents[1] / "tools/segmentanytree_v2.py"
    cmd = f'"{sys.executable}" "{tool}" --repo "{repo}" "{{input_laz}}" "{{output_laz}}"'
    configure_external_model(spec, cmd)
    result = run_model_inference(spec, c)
    assert result.instance_id[:3].tolist() == [0, 1, 2] and result.semantic_id[:3].tolist() == [2, 1, 1]
    configure_external_model(spec, cmd + " --tta")
    with pytest.raises(RuntimeError, match="行号"):
        run_model_inference(spec, c)
    assert (c.instance_id == 82).all()


def test_external_model_receives_unlabelled_rows_on_rerun(tmp_path):
    plugin = tmp_path / "check_input.py"
    plugin.write_text(
        """
import sys, laspy, numpy as np
las = laspy.read(sys.argv[1])
assert not las.tree_id.any() and not las.semantic_id.any()
assert np.all(las.confidence == 1) and np.array_equal(las.psam_row,np.arange(len(las.points)))
las.tree_id[:] = 1
las.semantic_id[:] = 2
las.write(sys.argv[2])
""",
        encoding="utf8",
    )
    spec = build_default_model_registry()["custom_plugin"]
    configure_external_model(spec, f'"{sys.executable}" "{plugin}" "{{input_laz}}" "{{output_laz}}"')
    c = PointCloudData(np.arange(300, dtype=np.float32).reshape(-1, 3), np.zeros(3))
    c.instance_id[:], c.semantic_id[:], c.confidence[:] = 82, 4, 0.2
    result = run_model_inference(spec, c, protected_mask=np.zeros(c.num_points, bool))
    assert np.all(result.instance_id == 1) and np.all(result.semantic_id == 2)
    assert (c.instance_id == 82).all() and (c.semantic_id == 4).all() and (c.confidence == np.float32(0.2)).all()
    with pytest.raises(ValueError, match="保护范围"):
        run_model_inference(spec, c, protected_mask=np.zeros(2, bool))
