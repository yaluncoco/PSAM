"""OpenGL viewport: native screen samples, three-scale depth shading and Qt vector overlays."""

from __future__ import annotations

import math
from ctypes import c_void_p
from typing import Dict, List, Optional, Sequence, Set, Tuple

import numpy as np
from OpenGL import GL
from OpenGL.error import GLError
from OpenGL.GL import shaders
from PyQt6.QtCore import QPoint, QPointF, QRectF, Qt, pyqtSignal
from PyQt6.QtGui import QColor, QFont, QFontMetrics, QLinearGradient, QMouseEvent, QPainter, QPen, QWheelEvent
from PyQt6.QtOpenGLWidgets import QOpenGLWidget
from PyQt6.QtWidgets import QLabel, QWidget


from pclabeler.ui.picking import RenderFrame, unpack_ids


class _CanvasOverlay(QWidget):
    """Transparent HiDPI 2D overlay widget for 3D floating labels, colorbar legend, and scale bar."""

    def __init__(self, canvas: "PointCloudCanvas") -> None:
        super().__init__(canvas)
        self._canvas = canvas
        self.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents, True)
        self.setAttribute(Qt.WidgetAttribute.WA_NoSystemBackground, True)
        self.setAttribute(Qt.WidgetAttribute.WA_TranslucentBackground, True)

    def paintEvent(self, event) -> None:
        self._canvas._paint_2d_overlays_on(self)


from pclabeler.core.data_model import CategoryDef, InstanceRecord, PointCloudData, instance_palette_color


# ---- Scientific Colormaps (256 x 3 uint8) ----


def _make_lut(stops: Sequence[Tuple[float, int, int, int]]) -> np.ndarray:
    arr = np.asarray(stops, dtype=np.float32)
    t = np.linspace(0.0, 1.0, 256, dtype=np.float32)
    lut = np.zeros((256, 3), dtype=np.uint8)
    for c in range(3):
        lut[:, c] = np.clip(np.interp(t, arr[:, 0], arr[:, c + 1]), 0, 255).astype(np.uint8)
    return lut


# True RGB is never remapped. Scalar fields use a conventional B-C-G-Y-R ramp;
# return intensity has a separate achromatic transfer function and legend.
TREE_MAPS = {
    "height_m": ("单木树高", "树高 m", "m", 2),
    "crown_diameter_m": ("单木冠幅", "冠幅 m", "m", 2),
    "dbh_cm": ("严检胸径", "胸径 cm", "cm", 1),
    "stem_volume_m3": ("干材积估计", "材积 m³", "m³", 3),
    "biomass_kg": ("地上生物量", "生物量 kg", "kg", 1),
}
COLORMAPS = {
    "forestry": _make_lut(
        [
            (0, 82, 87, 159),
            (0.23, 57, 134, 189),
            (0.47, 46, 188, 168),
            (0.7, 144, 216, 119),
            (0.90, 246, 214, 100),
            (1, 252, 142, 66),
        ]
    ),
    "cloudcompare": _make_lut(
        [(0, 0, 0, 255), (0.25, 0, 255, 255), (0.5, 0, 255, 0), (0.75, 255, 255, 0), (1, 255, 0, 0)]
    ),
    "gray": np.repeat(np.rint(40 + 215 * np.sqrt(np.linspace(0.0, 1.0, 256)))[:, None], 3, axis=1).astype(np.uint8),
}

BACKDROP_THEMES: Dict[
    str, Tuple[Tuple[float, float, float], Tuple[float, float, float], Tuple[float, float, float]]
] = {
    # name: (top_rgb, bottom_rgb, grid_rgb)
    "studio_dark": ((0.055, 0.092, 0.161), (0.26, 0.33, 0.42), (0.21, 0.31, 0.38)),
    "pure_black": ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (0.18, 0.21, 0.26)),
    "light_paper": ((0.880, 0.905, 0.940), (0.965, 0.972, 0.985), (0.76, 0.80, 0.86)),
}


# ---- GLSL Shaders (OpenGL 3.3 Compatibility / 1.30+ compatible) ----

_POINT_VERT_SRC = """
#version 130
in vec3 aPos;
in vec3 aColor;
in vec2 aMeasurements;
uniform mat4 uView;
uniform mat4 uProj;
uniform int uSource;
uniform vec2 uRange;
uniform float uCutoff;
uniform float uDiameter;
out vec3 vColor;
flat out int vSlot;
void main() {
    gl_Position = uProj * (uView * vec4(aPos,1.));
    gl_PointSize = uDiameter;
    vSlot = gl_VertexID + 1;
    vColor = aColor;
    if (uSource != 0) {
        if (aMeasurements.y > uCutoff) gl_Position = vec4(2.,2.,2.,1.);
        if (uSource >= 2) {
            float value = uSource == 2 ? aPos.z : (uSource == 3 ? aMeasurements.y : aMeasurements.x);
            float f = clamp((value - uRange.x) / max(.0001,uRange.y-uRange.x),0.,1.);
            if (uSource == 4) vColor = vec3((40. + 215.*sqrt(f)) / 255.);
            else vColor = clamp(vec3(4.*f-2., 2.-abs(4.*f-2.), 2.-4.*f),0.,1.);
        }
    }
}
"""

_POINT_FRAG_SRC = """
#version 130
in vec3 vColor;
flat in int vSlot;
uniform float uDiameter;
void main() {
    float light = 1.;
    if (uDiameter > 1.) {
        vec2 radius = gl_PointCoord * 2. - 1.;
        float d2 = dot(radius, radius);
        if (d2 > 1.) discard;
        light = 1.025 - .31 * smoothstep(.20, 1., d2);
    }
    gl_FragData[0] = vec4(vColor * light,1.);
    gl_FragData[1] = vec4(float(vSlot & 255),float((vSlot >> 8) & 255),float((vSlot >> 16) & 255),255.) / 255.;
}
"""

_EDL_VERT_SRC = """
#version 130
in vec2 aQuad;
out vec2 vUv;
void main() {
    vUv = aQuad * 0.5 + 0.5;
    gl_Position = vec4(aQuad, 0.0, 1.0);
}
"""

_EDL_FRAG_SRC = """
#version 130
in vec2 vUv;
uniform sampler2D uColorTex;
uniform sampler2D uDepthTex;
uniform vec2 uTexelSize;
uniform float uNear;
uniform float uFar;
uniform float uOrtho;
uniform float uEdlEnabled;
uniform float uPixelWorld;
uniform vec2 uDepthCue;
uniform vec3 uBgTop;
uniform vec3 uBgBottom;
out vec4 fragColor;

float eyeDepth(float d) {
    if (uOrtho > .5) return mix(uNear,uFar,d);
    return uNear*uFar / max(.000001, uFar - d*(uFar-uNear));
}

// Compare the local depth horizon at three screen scales. A missing sample
// contributes no shadow. Only luminance changes; never blend labels or fill gaps.
vec2 horizon(float center, vec2 delta, float scale) {
    float sampleDepth = texture2D(uDepthTex, vUv + delta).r;
    if (sampleDepth >= 1.) return vec2(0.);
    float slope=(center-eyeDepth(sampleDepth))/scale;
    float edge=max(0.,slope-.35);
    // Suppress gradients across depth jumps: a distant crown is not a
    // neighbouring surface. Never interpolate source colors or point IDs.
    return vec2(edge/(edge+3.5),slope/(1.+slope*slope*.5));
}
void main() {
    float d = texture2D(uDepthTex,vUv).r;
    gl_FragDepth = d;
    if (d >= 1.) { fragColor = vec4(mix(uBgBottom,uBgTop,vUv.y),1.); return; }
    vec3 color = texture2D(uColorTex,vUv).rgb;
    if (uEdlEnabled > .5) {
        float center = eyeDepth(d);
        float stepM = max(.000001, uOrtho > .5 ? uPixelWorld : center * .82842712 * uTexelSize.y);
        vec3 shadow = vec3(0.);
        float relief = 0.;
        for (int i=0; i<8; ++i) {
            float angle = .78539816*float(i);
            vec2 dir = vec2(cos(angle),sin(angle));
            vec2 a = horizon(center,round(dir)*uTexelSize,stepM);
            vec2 b = horizon(center,round(dir*2.)*uTexelSize,stepM*2.);
            vec2 c = horizon(center,round(dir*5.)*uTexelSize,stepM*5.);
            shadow += vec3(a.x,b.x,c.x);
            relief += dot(dir,vec2(.55,-.83))*dot(vec3(a.y,b.y,c.y),vec3(.25,.45,.30));
        }
        float shade = dot(exp(-.16*shadow),vec3(.38,.36,.26));
        float light = clamp(1. + .085*relief, .84, 1.14);
        float farSide = smoothstep(uDepthCue.x-uDepthCue.y, uDepthCue.x+uDepthCue.y, center);
        color *= (.21 + .79*shade)*light*(1.045-.28*farSide);
    }
    fragColor=vec4(color,1.);
}
"""


# ---- Matrix Helpers ----


def _perspective_matrix(fovy_deg: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    f = 1.0 / math.tan(math.radians(fovy_deg) * 0.5)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = f / max(aspect, 1e-4)
    m[1, 1] = f
    m[2, 2] = (zfar + znear) / (znear - zfar)
    m[2, 3] = (2.0 * zfar * znear) / (znear - zfar)
    m[3, 2] = -1.0
    return m


def _ortho_matrix(half_h: float, aspect: float, znear: float, zfar: float) -> np.ndarray:
    half_w = half_h * max(aspect, 1e-4)
    m = np.zeros((4, 4), dtype=np.float32)
    m[0, 0] = 1.0 / max(half_w, 1e-4)
    m[1, 1] = 1.0 / max(half_h, 1e-4)
    m[2, 2] = -2.0 / max(zfar - znear, 1e-4)
    m[2, 3] = -(zfar + znear) / max(zfar - znear, 1e-4)
    m[3, 3] = 1.0
    return m


def _look_at_matrix(eye: np.ndarray, target: np.ndarray, up: np.ndarray) -> np.ndarray:
    f = target - eye
    f_norm = np.linalg.norm(f)
    f = np.array([0.0, 1.0, 0.0], dtype=np.float32) if f_norm < 1e-8 else (f / f_norm)
    s = np.cross(f, up)
    s_norm = np.linalg.norm(s)
    s = np.array([1.0, 0.0, 0.0], dtype=np.float32) if s_norm < 1e-8 else (s / s_norm)
    u = np.cross(s, f)

    m = np.eye(4, dtype=np.float32)
    m[0, :3] = s
    m[1, :3] = u
    m[2, :3] = -f
    m[0, 3] = -float(np.dot(s, eye))
    m[1, 3] = -float(np.dot(u, eye))
    m[2, 3] = float(np.dot(f, eye))
    return m


def _nice_scale_meters(raw_meters: float) -> float:
    if raw_meters <= 0:
        return 1.0
    exp = math.floor(math.log10(raw_meters))
    base = 10.0**exp
    frac = raw_meters / base
    if frac < 1.5:
        return 1.0 * base
    if frac < 3.5:
        return 2.0 * base
    if frac < 7.5:
        return 5.0 * base
    return 10.0 * base


class PointCloudCanvas(QOpenGLWidget):
    """High-quality 3D OpenGL point cloud viewport with native point sampling and eye-dome lighting."""

    point_picked = pyqtSignal(int, str)
    gl_info_ready = pyqtSignal(str)
    empty_clicked = pyqtSignal()
    marker_visibility = pyqtSignal(int, int)
    pick_missed = pyqtSignal()
    scan_layer_changed = pyqtSignal(bool)

    def __init__(self, parent=None) -> None:
        super().__init__(parent)
        self.setMinimumSize(310, 260)
        self.setFocusPolicy(Qt.FocusPolicy.StrongFocus)
        self.setMouseTracking(True)

        self._cloud: Optional[PointCloudData] = None
        self._categories: Dict[int, CategoryDef] = {}
        self._instance_records: List[InstanceRecord] = []
        self._tree_values = {}
        self._instance_bboxes: Dict[int, Tuple[np.ndarray, np.ndarray]] = {}

        # Rendering options
        self._color_mode: str = "rgb"  # "rgb" | "elevation" | "agl" | "intensity" | "instance" | "semantic"
        self._colormap_name = "cloudcompare"
        self._backdrop_theme = "pure_black"
        self._isolated = False
        self._saved_camera = None
        self._hide_outliers = True
        self._fit_active = True
        self._fit_points = np.empty((0, 3), np.float32)
        self._fit_distance = 50.0
        self._edl_enabled = True
        self._round_points = False
        self._ortho_mode = True
        self._show_grid: bool = False
        self._show_bboxes: bool = True
        self._show_all_bboxes: bool = False
        self._show_3d_labels: bool = False
        self._click_mode: bool = False
        self._negative_tool = False
        self.preview_hidden = False

        # Scalar legend range cache
        self._scalar_range: Tuple[float, float, str] = (0.0, 1.0, "")

        # Selection & preview highlight state
        self._selected_instances: Set[int] = set()
        self._preview_indices: np.ndarray = np.zeros(0, dtype=np.int32)
        self._pos_prompt_xyz: List[np.ndarray] = []
        self._neg_prompt_xyz: List[np.ndarray] = []
        self._paired_chm_peak_xyz: Optional[np.ndarray] = None
        self._all_chm_peaks_xyz: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._show_chm_peaks: bool = False
        self._preview_extra_hud: str = ""

        # Display cache for the editable working cloud
        self._display_idx: np.ndarray = np.zeros(0, dtype=np.int32)
        self._display_xyz: np.ndarray = np.zeros((0, 3), dtype=np.float32)
        self._display_rgb: np.ndarray = np.zeros((0, 3), dtype=np.uint8)
        self._vbo_pos: Optional[int] = None
        self._vbo_col: Optional[int] = None
        self._vbo_quad: Optional[int] = None
        self._vbo_scan = None
        self._scan_dirty = False
        self._scan_ready = False
        self._scan_mvp = None
        self.showing_scan = False
        self._vbo_dirty_pos: bool = False
        self._vbo_dirty_col: bool = False
        self._gl_ready: bool = False

        # GLSL shader & FBO resources for EDL
        self._prog_points = None
        self._prog_edl = None
        self._use_edl_pipeline: bool = False
        self._fbo: Optional[int] = None
        self._fbo_color_tex: Optional[int] = None
        self._id_tex = None
        self._frame = None
        self._id_ready = False
        self._prompt_ids = []
        self._markers = []
        self._last_visibility = None
        self._fbo_depth_tex: Optional[int] = None
        self._fbo_w: int = 0
        self._fbo_h: int = 0

        # Camera orbit state (Z-up)
        self._target = np.array([0.0, 0.0, 0.0], dtype=np.float32)
        self._distance: float = 60.0
        self._azimuth: float = -45.0
        self._elevation: float = 32.0
        self._scene_radius: float = 30.0
        self._z_floor: float = 0.0

        # Mouse interaction
        self._press_pos: Optional[QPoint] = None
        self._last_pos: Optional[QPoint] = None
        self._dragging: bool = False
        self._drag_button: Optional[Qt.MouseButton] = None

        # Transparent 2D overlay for 3D labels, colorbar legend, and metric scale bar
        self._overlay = _CanvasOverlay(self)

        # Floating HUD overlay banner (on top of 2D overlay)
        self._hud_label = QLabel(self)
        self._hud_label.setObjectName("hudBanner")
        self._hud_label.setVisible(False)
        self._hud_label.setAttribute(Qt.WidgetAttribute.WA_TransparentForMouseEvents)

    # ---- Public API ----

    def set_cloud(
        self, cloud: Optional[PointCloudData], categories: Dict[int, CategoryDef], reset_camera: bool = True
    ) -> None:
        self._cloud = cloud
        self._scan_dirty = True
        self._scan_ready = False
        self._scan_mvp = None
        self.showing_scan = False
        self._isolated = False
        self._saved_camera = None
        self._categories = dict(categories)
        self._instance_records = []
        self._tree_values = {}
        self._instance_bboxes.clear()
        self._selected_instances.clear()
        self._preview_indices = np.zeros(0, dtype=np.int32)
        self._prompt_ids.clear()
        self._markers.clear()
        self._pos_prompt_xyz.clear()
        self._neg_prompt_xyz.clear()
        self._rebuild_display_subset()
        self._rebuild_colors()
        if reset_camera:
            self.reset_view()
        self.update()

    def set_instance_records(self, records: List[InstanceRecord]) -> None:
        self._instance_records = list(records)
        self._rebuild_instance_bboxes()
        if self._isolated:
            self._refresh_hud()
        self.update()

    def set_categories(self, categories: Dict[int, CategoryDef]) -> None:
        self._categories = dict(categories)
        if self._color_mode == "semantic":
            self._rebuild_colors()
            self.update()

    def set_color_mode(self, mode: str) -> None:
        if mode in TREE_MAPS or mode in ("rgb", "elevation", "agl", "intensity", "instance", "semantic"):
            self._color_mode = mode
            if self._isolated:
                self._refresh_hud()
            self._rebuild_colors()
            self.update()

    def set_tree_values(self, records):
        self._tree_values = records
        if self._color_mode in TREE_MAPS:
            self._rebuild_colors()
        if self._isolated:
            self._refresh_hud()
        self.update()

    def _tree_text(self, rec):
        key = self._color_mode if self._color_mode in TREE_MAPS else "height_m"
        row = self._tree_values.get(rec.instance_id)
        value = row[key] if row else rec.height_m if key == "height_m" else None
        _, _, unit, decimals = TREE_MAPS[key]
        return f"{value:.{decimals}f} {unit}" if value is not None else "—"

    def _tree_colors(self, ids, mode):
        # Scale by tree, not by number of returns. Sparse IDs must not allocate max(id) entries.
        colors = np.full((len(ids), 3), [68, 79, 90], np.uint8)
        pairs = sorted((uid, t[mode]) for uid, t in self._tree_values.items() if t[mode] is not None)
        if not pairs:
            return colors
        keys, values = map(np.asarray, zip(*pairs))
        lo = float(values.min())
        hi = float(values.max())
        if hi == lo:
            lo = 0.0
            hi = max(0.001, hi)
        self._scalar_range = lo, hi, TREE_MAPS[mode][1]
        self._colormap_name = "forestry"
        palette = COLORMAPS["forestry"][np.rint(255 * (values - lo) / (hi - lo)).astype("u1")]
        index = np.searchsorted(keys, ids).clip(max=len(keys) - 1)
        known = keys[index] == ids
        colors[known] = palette[index[known]]
        return colors

    def set_backdrop_theme(self, theme_name: str) -> None:
        if theme_name in BACKDROP_THEMES:
            self._backdrop_theme = theme_name
            self.update()

    def set_round_points(self, enabled: bool) -> None:
        self._round_points = bool(enabled)
        self.update()

    def set_edl_enabled(self, enabled: bool) -> None:
        self._edl_enabled = bool(enabled)
        self.update()

    def camera_snapshot(self):
        return self._target.copy(), self._distance, self._azimuth, self._elevation, self._ortho_mode

    def restore_camera(self, state):
        target, self._distance, self._azimuth, self._elevation, self._ortho_mode = state
        self._target = target.copy()
        self._fit_active = False
        self.update()

    def set_ortho_mode(self, enabled: bool) -> None:
        self._ortho_mode = bool(enabled)
        if self._fit_active:
            self._fit_camera()
        self.update()

    def set_hide_outliers(self, hide: bool) -> None:
        self._hide_outliers = hide
        self._rebuild_display_subset()
        self._rebuild_colors()
        if self._fit_active:
            self._fit_camera()
        self.update()

    def set_show_all_bboxes(self, enabled: bool) -> None:
        self._show_all_bboxes = bool(enabled)
        self.update()

    def set_show_3d_labels(self, enabled: bool) -> None:
        self._show_3d_labels = bool(enabled)
        self.update()

    def set_show_grid(self, visible: bool) -> None:
        self._show_grid = bool(visible)
        self.update()

    def set_click_mode(self, enabled: bool) -> None:
        self._click_mode = bool(enabled)
        if self._cloud is not None:
            self._apply_highlights()
        self.setCursor(Qt.CursorShape.CrossCursor if enabled else Qt.CursorShape.ArrowCursor)
        self._refresh_hud()
        self.update()

    def set_negative_tool(self, active):
        self._negative_tool = bool(active)
        self._refresh_hud()

    def show_preview_overlay(self, visible):
        self.preview_hidden = not visible
        self._apply_highlights()
        self._refresh_hud()
        self.update()

    def focus_preview(self):
        if self._cloud is not None and self._preview_indices.size:
            pts = self._preview_indices[~self._cloud.outlier_mask[self._preview_indices]]
            self._fit_camera(self._cloud.xyz[pts])
            self._distance *= 1.12
            self.update()
            self.setFocus()

    def set_selected_instances(self, instance_ids: Sequence[int]) -> None:
        selected = {int(i) for i in instance_ids if int(i) > 0}
        if selected == self._selected_instances:
            return
        self._selected_instances = selected
        if self._isolated:
            self.set_isolated(bool(selected))
            return
        self._apply_highlights()
        self.update()

    def set_isolated(self, on: bool) -> None:
        # Isolation is a render-only filter. Keep the complete dataset for export/undo.
        if on and not self._selected_instances:
            return
        if not on and not self._isolated:
            return
        if on and not self._isolated:
            self._saved_camera = (
                self._target.copy(),
                self._distance,
                self._azimuth,
                self._elevation,
                self._scene_radius,
                self._z_floor,
                self._fit_distance,
                self._fit_active,
            )
        self._isolated = on
        self._rebuild_display_subset()
        self._rebuild_colors()
        if on:
            self._fit_camera()
        elif self._saved_camera is not None:
            (
                self._target,
                self._distance,
                self._azimuth,
                self._elevation,
                self._scene_radius,
                self._z_floor,
                self._fit_distance,
                self._fit_active,
            ) = self._saved_camera
            self._saved_camera = None
            if self._fit_active:
                self._fit_camera()
        self._refresh_hud()
        self.update()

    def set_chm_peaks(self, peaks_xyz: np.ndarray, show: Optional[bool] = None) -> None:
        self._all_chm_peaks_xyz = (
            np.asarray(peaks_xyz, dtype=np.float32).reshape(-1, 3)
            if peaks_xyz is not None and len(peaks_xyz) > 0
            else np.zeros((0, 3), dtype=np.float32)
        )
        if show is not None:
            self._show_chm_peaks = bool(show)
        self._overlay.update()
        self.update()

    def set_show_chm_peaks(self, show: bool) -> None:
        self._show_chm_peaks = bool(show)
        self._overlay.update()
        self.update()

    def set_preview(
        self,
        indices: np.ndarray,
        pos_prompts: Sequence[int] = (),
        neg_prompts: Sequence[int] = (),
        paired_chm_peak_xyz: Optional[np.ndarray] = None,
        extra_hud_text: str = "",
    ) -> None:
        self.preview_hidden = False
        self._preview_indices = np.asarray(indices, dtype=np.int32).ravel()
        self._pos_prompt_xyz = []
        self._neg_prompt_xyz = []
        self._prompt_ids.clear()
        self._markers.clear()
        self._paired_chm_peak_xyz = (
            np.asarray(paired_chm_peak_xyz, dtype=np.float32).copy() if paired_chm_peak_xyz is not None else None
        )
        self._preview_extra_hud = str(extra_hud_text or "")
        if self._cloud is not None and self._cloud.num_points > 0:
            n = self._cloud.num_points
            for i in pos_prompts:
                if 0 <= int(i) < n:
                    self._pos_prompt_xyz.append(self._cloud.xyz[int(i)].copy())
                    self._prompt_ids.append((int(i), True))
            for i in neg_prompts:
                if 0 <= int(i) < n:
                    self._neg_prompt_xyz.append(self._cloud.xyz[int(i)].copy())
                    self._prompt_ids.append((int(i), False))
        self._apply_highlights()
        self._refresh_hud()
        self.update()

    def refresh_labels(self) -> None:
        self._rebuild_colors()
        self.update()

    def _fit_camera(self, points=None) -> None:
        """Fit projected bounds, including perspective foreshortening and narrow viewports."""
        self._fit_active = points is None
        pts = self._fit_points if points is None else points
        if not len(pts):
            return
        lo, hi = pts.min(axis=0), pts.max(axis=0)
        self._target = (lo + hi) * 0.5
        if self._fit_active:
            self._scene_radius = max(0.1, float(np.linalg.norm(hi - lo)) * 0.5)
            self._z_floor = float(lo[2])
        rot = self._compute_matrices()[0][:3, :3]
        local = (pts - self._target) @ rot.T
        x, y, z = local.T
        # Solve both screen-edge constraints independently. A near corner of the floor
        # can project much further down than a distant crown projects up.
        aspect = max(1, self.width()) / max(1, self.height())
        slopes = np.array([aspect, 1.0]) * math.tan(math.pi / 8) / 1.14
        depth = 0.0 if self._ortho_mode else z
        self._distance = max(0.12, float(z.max()) * 1.08)
        for axis, v in enumerate((x, y)):
            plus, minus = (depth + v / slopes[axis]).max(), (depth - v / slopes[axis]).max()
            self._distance = max(self._distance, float((plus + minus) * 0.5))
        denom = np.full_like(z, self._distance) if self._ortho_mode else self._distance - z
        for axis, v in enumerate((x, y)):
            mid = 0.0
            for _ in range(3):
                projected = (v - mid) / denom
                a, b = projected.argmin(), projected.argmax()
                mid = (v[a] * denom[b] + v[b] * denom[a]) / (denom[a] + denom[b])
            self._target += rot[axis] * mid
        if self._fit_active:
            self._fit_distance = self._distance
        self.update()

    def _view_from(self, azimuth: float, elevation: float) -> None:
        self._azimuth, self._elevation = azimuth, elevation
        self._fit_camera()

    def reset_view(self) -> None:
        # Wide survey blocks need a plan-like view; retain a lower angle for stems.
        if len(self._fit_points):
            extent = np.ptp(self._fit_points, axis=0)
            if extent[2] < 0.35 * max(extent[:2]):
                self._view_from(-80.0, 52.0)
                return
        self._view_from(-58.0, 24.0)

    def set_top_view(self) -> None:
        self._view_from(-90.0, 90.0)

    def set_front_view(self) -> None:
        self._view_from(-90.0, 0.0)

    def set_side_view(self) -> None:
        self._view_from(0.0, 0.0)

    def focus_instance(self, instance_id: int) -> None:
        if self._cloud is not None:
            idx = self._display_idx
            self._fit_camera(self._cloud.xyz[idx[self._cloud.instance_id[idx] == instance_id]])

    # ---- HUD ----

    def _refresh_hud(self) -> None:
        if self._pos_prompt_xyz:
            self._hud_label.setObjectName("hudBanner" if self.preview_hidden else "hudPreview")
            if self.preview_hidden:
                text = "只读对照   ·   按 V 返回修正"
            else:
                hint = "左键排除   Shift 补选" if self._negative_tool else "左键补选   右键排除"
                text = f"{self._preview_extra_hud}   {self._preview_indices.size:,} 点   ·   {hint}"
                if self.width() < 420:
                    text = f"{self._preview_extra_hud}  ·  {hint}"
            self._hud_label.setText(text)
            self._hud_label.setVisible(True)
        elif self._isolated:
            self._hud_label.setObjectName("hudBanner")
            if len(self._selected_instances) == 1:
                iid = next(iter(self._selected_instances))
                rec = next((r for r in self._instance_records if r.instance_id == iid), None)
                scope = f"实例 #{iid}" + (f"   {self._tree_text(rec)}" if rec else "")
            else:
                scope = f"{len(self._selected_instances)} 个实例"
            self._hud_label.setText(f"仅显示{scope}    ·    I 返回全景")
            self._hud_label.setVisible(True)
        elif self._click_mode:
            self._hud_label.setObjectName("hudBanner")
            self._hud_label.setText("左键点选目标   ·   已标注的实例可直接修正")
            self._hud_label.setVisible(True)
        else:
            self._hud_label.setVisible(False)
        self._hud_label.style().unpolish(self._hud_label)
        self._hud_label.style().polish(self._hud_label)
        self._hud_label.adjustSize()
        self._position_hud()

    def _position_hud(self) -> None:
        if self._hud_label.isVisible():
            w = self._hud_label.width()
            x = max(12, (self.width() - w) // 2)
            self._hud_label.move(x, 12)

    def resizeEvent(self, event) -> None:
        super().resizeEvent(event)
        if self._fit_active:
            self._fit_camera()
        self._overlay.setGeometry(0, 0, self.width(), self.height())
        self._refresh_hud()
        self._hud_label.raise_()

    # ---- BBox & Display Cache ----

    def _rebuild_instance_bboxes(self) -> None:
        self._instance_bboxes.clear()
        if self._cloud is None or self._cloud.num_points == 0:
            return
        inst = self._cloud.instance_id
        pos = np.flatnonzero(inst > 0)
        if pos.size == 0:
            return
        ids = inst[pos]
        order = np.argsort(ids, kind="mergesort")
        s_ids = ids[order]
        s_idx = pos[order]
        uniq, starts, counts = np.unique(s_ids, return_index=True, return_counts=True)
        xyz = self._cloud.xyz
        outlier = self._cloud.outlier_mask
        for uid, st, cnt in zip(uniq, starts, counts):
            idx = s_idx[st : st + cnt]
            pts = xyz[idx]
            if outlier is not None:
                clean = pts[~outlier[idx]]
                if len(clean) >= 3:
                    pts = clean
            self._instance_bboxes[int(uid)] = (
                pts.min(axis=0).astype(np.float32),
                pts.max(axis=0).astype(np.float32),
            )

    def _rebuild_display_subset(self) -> None:
        self._id_ready = False
        self._frame = None
        self._markers.clear()
        self._fit_points = np.empty((0, 3), np.float32)
        if self._cloud is None or self._cloud.num_points == 0:
            self._display_idx = np.zeros(0, dtype=np.int32)
            self._display_xyz = np.zeros((0, 3), dtype=np.float32)
            self._vbo_dirty_pos = True
            return

        valid = np.isfinite(self._cloud.xyz).all(axis=1)
        if self._hide_outliers and self._cloud.outlier_mask is not None:
            valid &= ~self._cloud.outlier_mask
        if self._isolated:
            valid &= np.isin(self._cloud.instance_id, list(self._selected_instances))
        idx = np.flatnonzero(valid).astype(np.int32)
        # All valid working samples remain available, including during camera motion.
        self._display_idx = idx
        if len(idx):
            step = max(1, len(idx) // 60_000)
            # Strided samples alone can miss the edge of a scan line or a small outlying tree.
            sampled = idx[::step]
            if step > 1:
                extent_idx = np.concatenate((self._cloud.xyz.argmin(axis=0), self._cloud.xyz.argmax(axis=0)))
                sampled = np.concatenate([sampled, extent_idx[valid[extent_idx]]])
            self._fit_points = self._cloud.xyz[sampled]
        self._display_xyz = np.ascontiguousarray(self._cloud.xyz[self._display_idx], dtype=np.float32)
        self._vbo_dirty_pos = True

    def _map_scalar_to_colors(self, values: np.ndarray, unit: str) -> np.ndarray:
        self._colormap_name = "gray" if self._color_mode == "intensity" else "cloudcompare"
        lut = COLORMAPS[self._colormap_name]
        if len(values) > 100:
            lo = float(np.percentile(values, 1.0))
            hi = float(np.percentile(values, 99.0))
        else:
            lo = float(values.min())
            hi = float(values.max())
        span = max(hi - lo, 1e-3)
        self._scalar_range = (lo, hi, unit)
        norm = np.clip(((values - lo) / span) * 255.0, 0, 255).astype(np.uint8)
        return lut[norm].copy()

    def _rebuild_colors(self) -> None:
        m = len(self._display_idx)
        if self._cloud is None or m == 0:
            self._scalar_range = (0.0, 0.0, "")
            self._display_rgb = np.zeros((0, 3), dtype=np.uint8)
            self._base_rgb = self._display_rgb
            self._vbo_dirty_col = True
            return

        idx = self._display_idx
        mode = self._color_mode
        self._scalar_range = (0.0, 0.0, "")

        if mode == "rgb" and self._cloud.rgb is not None and len(self._cloud.rgb) == self._cloud.num_points:
            colors = self._cloud.rgb[idx].copy()
        elif mode in TREE_MAPS:
            colors = self._tree_colors(self._cloud.instance_id[idx], mode)
        elif mode == "instance":
            inst = self._cloud.instance_id[idx]
            colors = np.empty((m, 3), dtype=np.uint8)
            colors[:] = (123, 146, 163)
            pos = inst > 0
            if np.any(pos):
                uniq_ids, inv = np.unique(inst[pos], return_inverse=True)
                pal = np.array([instance_palette_color(int(u)) for u in uniq_ids], dtype=np.uint8)
                colors[pos] = pal[inv]
            if self._cloud.semantic_id is not None:
                sem = self._cloud.semantic_id[idx]
                ground_id = next((sid for sid, c in self._categories.items() if c.name == "Ground"), 2)
                gmask = (~pos) & (sem == ground_id)
                colors[gmask] = np.array([125, 134, 131], dtype=np.uint8)
        elif mode == "semantic":
            sem = self._cloud.semantic_id[idx]
            max_s = max([0] + list(self._categories.keys()))
            lut = np.full((max_s + 1, 3), 140, dtype=np.uint8)
            for sid, cat in self._categories.items():
                if 0 <= sid <= max_s:
                    lut[sid] = np.array(cat.color, dtype=np.uint8)
            colors = lut[np.where((sem >= 0) & (sem <= max_s), sem, 0)]
        elif (
            mode == "agl"
            and self._cloud.ground_z is not None
            and len(self._cloud.ground_z) == self._cloud.num_points
        ):
            agl = self._display_xyz[:, 2] - self._cloud.ground_z[idx]
            colors = self._map_scalar_to_colors(agl, "m (AGL)")
        elif (
            mode == "intensity"
            and self._cloud.intensity is not None
            and len(self._cloud.intensity) == self._cloud.num_points
        ):
            colors = self._map_scalar_to_colors(self._cloud.intensity[idx], "强度")
        else:
            z_world = self._display_xyz[:, 2].astype(np.float64) + float(self._cloud.origin[2])
            colors = self._map_scalar_to_colors(z_world.astype(np.float32), "m (Z)")

        self._base_rgb = np.ascontiguousarray(colors, dtype=np.uint8)
        self._apply_highlights()

    def _apply_highlights(self) -> None:
        # Reusing scalar normalization and palettes keeps iterative click previews responsive.
        idx = self._display_idx
        if self._cloud is None or not len(idx):
            return
        colors = self._base_rgb
        if self._pos_prompt_xyz:
            if not self.preview_hidden:
                # Dimming preserves scene context without changing coordinates,
                # point sizes or the underlying color layer. EDL retains relief.
                colors = np.right_shift(self._base_rgb, 1)
                full_preview = np.zeros(self._cloud.num_points, dtype=bool)
                full_preview[self._preview_indices] = True
                selected = full_preview[idx]
                # Preserve the actual return's luminance on the orange mask.
                luminance = self._base_rgb[selected].mean(axis=1).astype(np.uint8)
                colors[selected] = np.column_stack(
                    (218 + luminance // 7, 119 + luminance // 3, 28 + luminance // 7)
                )
        elif (
            self._selected_instances
            and not self._isolated
            and (self._click_mode or self._color_mode in ("instance", "semantic"))
        ):
            colors = self._base_rgb.copy()
            sel_mask = np.isin(self._cloud.instance_id[idx], list(self._selected_instances))
            colors[sel_mask] = (56, 238, 255)

        self._display_rgb = np.ascontiguousarray(colors, dtype=np.uint8)
        self._vbo_dirty_col = True

    # ---- Camera Matrices ----

    def _eye_position(self) -> np.ndarray:
        az = math.radians(self._azimuth)
        el = math.radians(self._elevation)
        cx = self._distance * math.cos(el) * math.cos(az)
        cy = self._distance * math.cos(el) * math.sin(az)
        cz = self._distance * math.sin(el)
        return self._target + np.array([cx, cy, cz], dtype=np.float32)

    def _compute_matrices(self) -> Tuple[np.ndarray, np.ndarray, float, float]:
        w = max(1, self.width())
        h = max(1, self.height())
        aspect = w / float(h)
        znear = max(0.001, self._distance * 0.005)
        zfar = max(400.0, self._distance * 10.0 + self._scene_radius * 8.0)
        if self._ortho_mode:
            # Zoom changes the scale, not the clipping plane: keep crowns in front
            # of the orbit center visible even when zoomed far into an orthographic scene.
            znear = self._distance - 3.0 * self._scene_radius
            zfar = self._distance + 3.0 * self._scene_radius
            half_h = self._distance * math.tan(math.radians(22.5))
            proj = _ortho_matrix(half_h, aspect, znear, zfar)
        else:
            proj = _perspective_matrix(45.0, aspect, znear, zfar)
        eye = self._eye_position()
        up = np.array([0.0, 0.0, 1.0], dtype=np.float32)
        view = _look_at_matrix(eye, self._target, up)
        return view, proj, znear, zfar

    # ---- OpenGL & EDL FBO Lifecycle ----

    def initializeGL(self) -> None:
        GL.glEnable(GL.GL_DEPTH_TEST)
        GL.glDepthFunc(GL.GL_LESS)
        GL.glEnable(GL.GL_PROGRAM_POINT_SIZE)
        try:
            GL.glEnable(GL.GL_LINE_SMOOTH)
            GL.glEnable(GL.GL_POINT_SPRITE)
            GL.glHint(GL.GL_LINE_SMOOTH_HINT, GL.GL_NICEST)
        except Exception:
            pass

        try:
            vendor = (GL.glGetString(GL.GL_VENDOR) or b"?").decode(errors="ignore")
            renderer = (GL.glGetString(GL.GL_RENDERER) or b"?").decode(errors="ignore")
            version = (GL.glGetString(GL.GL_VERSION) or b"?").decode(errors="ignore")
            info = f"OpenGL: {vendor} | {renderer} | {version}"
        except Exception:
            info = "OpenGL: unknown"

        # A QOpenGLWidget can acquire a fresh context after a screen/parent change.
        self._fbo = self._fbo_color_tex = self._fbo_depth_tex = self._id_tex = None
        self._id_ready = False
        self._vbo_pos = int(GL.glGenBuffers(1))
        self._vbo_col = int(GL.glGenBuffers(1))
        self._vbo_scan = int(GL.glGenBuffers(1))
        self._scan_dirty = True
        self._scan_ready = False

        # Full-screen quad VBO for EDL pass
        quad = np.array([-1.0, -1.0, 1.0, -1.0, -1.0, 1.0, 1.0, 1.0], dtype=np.float32)
        self._vbo_quad = int(GL.glGenBuffers(1))
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_quad)
        GL.glBufferData(GL.GL_ARRAY_BUFFER, quad.nbytes, quad, GL.GL_STATIC_DRAW)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

        # Compile GLSL shaders for native point samples + Eye-Dome Lighting
        try:
            vs_p = shaders.compileShader(_POINT_VERT_SRC, GL.GL_VERTEX_SHADER)
            fs_p = shaders.compileShader(_POINT_FRAG_SRC, GL.GL_FRAGMENT_SHADER)
            self._prog_points = shaders.compileProgram(vs_p, fs_p)

            vs_e = shaders.compileShader(_EDL_VERT_SRC, GL.GL_VERTEX_SHADER)
            fs_e = shaders.compileShader(_EDL_FRAG_SRC, GL.GL_FRAGMENT_SHADER)
            self._prog_edl = shaders.compileProgram(vs_e, fs_e)

            self._use_edl_pipeline = True
            info += " | GLSL EDL: ON"
        except Exception as exc:
            self._use_edl_pipeline = False
            self._prog_points = None
            self._prog_edl = None
            info += f" | GLSL EDL fallback ({exc})"

        self.gl_info_ready.emit(info)
        self._gl_ready = True
        self._vbo_dirty_pos = True
        self._vbo_dirty_col = True

    def _ensure_fbo(self, w: int, h: int) -> bool:
        if not self._use_edl_pipeline:
            return False
        w, h = max(1, int(w)), max(1, int(h))
        if self._fbo is not None and self._fbo_w == w and self._fbo_h == h:
            return True

        # Clean up previous FBO textures if resizing
        if self._fbo_color_tex is not None:
            GL.glDeleteTextures([self._fbo_color_tex, self._fbo_depth_tex, self._id_tex])
        if self._fbo is not None:
            GL.glDeleteFramebuffers(1, [self._fbo])

        self._fbo = int(GL.glGenFramebuffers(1))
        self._fbo_color_tex = int(GL.glGenTextures(1))
        self._fbo_depth_tex = int(GL.glGenTextures(1))

        self._id_tex = int(GL.glGenTextures(1))
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._id_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_color_tex)
        GL.glTexImage2D(GL.GL_TEXTURE_2D, 0, GL.GL_RGBA8, w, h, 0, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, None)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)

        GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_depth_tex)
        GL.glTexImage2D(
            GL.GL_TEXTURE_2D, 0, GL.GL_DEPTH_COMPONENT24, w, h, 0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, None
        )
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MIN_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_MAG_FILTER, GL.GL_NEAREST)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_S, GL.GL_CLAMP_TO_EDGE)
        GL.glTexParameteri(GL.GL_TEXTURE_2D, GL.GL_TEXTURE_WRAP_T, GL.GL_CLAMP_TO_EDGE)
        GL.glBindTexture(GL.GL_TEXTURE_2D, 0)

        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT0, GL.GL_TEXTURE_2D, self._fbo_color_tex, 0
        )
        GL.glFramebufferTexture2D(
            GL.GL_FRAMEBUFFER, GL.GL_DEPTH_ATTACHMENT, GL.GL_TEXTURE_2D, self._fbo_depth_tex, 0
        )

        GL.glFramebufferTexture2D(GL.GL_FRAMEBUFFER, GL.GL_COLOR_ATTACHMENT1, GL.GL_TEXTURE_2D, self._id_tex, 0)
        status = GL.glCheckFramebufferStatus(GL.GL_FRAMEBUFFER)
        GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
        if status != GL.GL_FRAMEBUFFER_COMPLETE:
            self._use_edl_pipeline = False
            return False

        self._fbo_w, self._fbo_h = w, h
        return True

    def resizeGL(self, w: int, h: int) -> None:
        dpr = self.devicePixelRatioF()
        GL.glViewport(0, 0, max(1, int(w * dpr)), max(1, int(h * dpr)))

    def _upload_vbos_if_needed(self) -> None:
        if not self._gl_ready or self._vbo_pos is None or self._vbo_col is None:
            return
        if self._scan_dirty:
            self._scan_dirty = False
            source = self._cloud.scan_vertices if self._cloud is not None else None
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_scan)
            try:
                # Release the previous scan before allocating another large buffer.
                GL.glBufferData(GL.GL_ARRAY_BUFFER, 0, None, GL.GL_STATIC_DRAW)
                if source is not None and self._use_edl_pipeline:
                    GL.glBufferData(GL.GL_ARRAY_BUFFER, source.nbytes, source.view(np.uint8), GL.GL_STATIC_DRAW)
                    self._scan_ready = True
            except (GLError, MemoryError):
                self._scan_ready = False
                self.gl_info_ready.emit("OpenGL: insufficient scan buffer, using working cloud")
            finally:
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
        if self._vbo_dirty_pos:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
            if len(self._display_xyz) > 0:
                GL.glBufferData(GL.GL_ARRAY_BUFFER, self._display_xyz.nbytes, self._display_xyz, GL.GL_STATIC_DRAW)
            else:
                GL.glBufferData(GL.GL_ARRAY_BUFFER, 0, None, GL.GL_STATIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._vbo_dirty_pos = False

        if self._vbo_dirty_col:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_col)
            if len(self._display_rgb) > 0:
                GL.glBufferData(GL.GL_ARRAY_BUFFER, self._display_rgb.nbytes, self._display_rgb, GL.GL_DYNAMIC_DRAW)
            else:
                GL.glBufferData(GL.GL_ARRAY_BUFFER, 0, None, GL.GL_DYNAMIC_DRAW)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            self._vbo_dirty_col = False

    def _draw_samples(self, scan_mode: int):
        program = self._prog_points
        a_pos = GL.glGetAttribLocation(program, "aPos")
        a_col = GL.glGetAttribLocation(program, "aColor")
        GL.glEnableVertexAttribArray(a_pos)
        GL.glEnableVertexAttribArray(a_col)
        GL.glUniform1i(GL.glGetUniformLocation(program, "uSource"), scan_mode)
        # Round glyphs are for working-cloud review only. Keep dense scan and precise click views at 1 px.
        diameter = 3.0 if self._round_points and not (scan_mode or self._click_mode) else 1.0
        GL.glUniform1f(GL.glGetUniformLocation(program, "uDiameter"), diameter)
        if scan_mode:
            source = self._cloud.scan_vertices
            lo, hi, _ = self._scalar_range
            if scan_mode == 2:
                lo -= self._cloud.origin[2]
                hi -= self._cloud.origin[2]
            cutoff = self._cloud.scan_cutoff if self._hide_outliers else float("inf")
            GL.glUniform2f(GL.glGetUniformLocation(program, "uRange"), lo, hi)
            GL.glUniform1f(GL.glGetUniformLocation(program, "uCutoff"), min(cutoff, 1.0e25))
            a_measure = GL.glGetAttribLocation(program, "aMeasurements")
            step = max(1, math.ceil(len(source) / 6_000_000)) if self._dragging else 1
            stride = source.dtype.itemsize * step
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_scan)
            GL.glVertexAttribPointer(a_pos, 3, GL.GL_FLOAT, GL.GL_FALSE, stride, None)
            GL.glVertexAttribPointer(
                a_col, 3, GL.GL_UNSIGNED_BYTE, GL.GL_TRUE, stride, c_void_p(source.dtype.fields["rgb"][1])
            )
            GL.glEnableVertexAttribArray(a_measure)
            GL.glVertexAttribPointer(
                a_measure, 2, GL.GL_FLOAT, GL.GL_FALSE, stride, c_void_p(source.dtype.fields["intensity"][1])
            )
            GL.glDrawArrays(GL.GL_POINTS, 0, (len(source) + step - 1) // step)
            GL.glDisableVertexAttribArray(a_measure)
        else:
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
            GL.glVertexAttribPointer(a_pos, 3, GL.GL_FLOAT, GL.GL_FALSE, 12, None)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_col)
            GL.glVertexAttribPointer(a_col, 3, GL.GL_UNSIGNED_BYTE, GL.GL_TRUE, 3, None)
            GL.glDrawArrays(GL.GL_POINTS, 0, len(self._display_xyz))
        GL.glDisableVertexAttribArray(a_pos)
        GL.glDisableVertexAttribArray(a_col)
        GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)

    def paintGL(self) -> None:
        dpr = float(self.devicePixelRatioF())
        vp_w = max(1, int(self.width() * dpr + 0.5))
        vp_h = max(1, int(self.height() * dpr + 0.5))
        bg_top, bg_bot, grid_col = BACKDROP_THEMES.get(self._backdrop_theme, BACKDROP_THEMES["studio_dark"])

        view, proj, znear, zfar = self._compute_matrices()
        self._frame = RenderFrame(view, proj, vp_w, vp_h, dpr)
        self._id_ready = False
        self._markers.clear()
        self._upload_vbos_if_needed()

        n_disp = len(self._display_xyz)
        default_fbo = self.defaultFramebufferObject()
        rw, rh = vp_w, vp_h
        use_fbo = self._use_edl_pipeline and self._ensure_fbo(rw, rh)
        scan_mode = 0
        # V is an inspection-only view: restore every original sample at the
        # exact same camera pose without letting a scan slot become a prompt.
        if use_fbo and self._scan_ready and not self._isolated and (not self._click_mode or self.preview_hidden):
            scan_mode = {"rgb": 1, "elevation": 2, "agl": 3, "intensity": 4}.get(self._color_mode, 0)
        self._scan_mvp = proj.astype(np.float64) @ view if scan_mode else None
        if self.showing_scan != bool(scan_mode):
            self.showing_scan = bool(scan_mode)
            self.scan_layer_changed.emit(self.showing_scan)

        if use_fbo and self._prog_points is not None and self._prog_edl is not None:
            # ---- Pass 1: Render points into offscreen FBO (color + depth) ----
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glViewport(0, 0, rw, rh)
            # Both outputs share the *same* fragments and depth test. Raw-scan slots
            # are not working indices, so leave that attachment disabled in scan mode.
            self._id_ready = not scan_mode and n_disp < (1 << 24)
            targets = [GL.GL_COLOR_ATTACHMENT0]
            if self._id_ready:
                targets.append(GL.GL_COLOR_ATTACHMENT1)
            GL.glDrawBuffers(len(targets), targets)
            GL.glDisable(GL.GL_DITHER)
            GL.glDisable(GL.GL_BLEND)
            GL.glClearColor(0.0, 0.0, 0.0, 0.0)
            GL.glClearDepth(1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glEnable(GL.GL_DEPTH_TEST)

            if n_disp > 0 and self._vbo_pos is not None and self._vbo_col is not None:
                GL.glUseProgram(self._prog_points)
                loc_view = GL.glGetUniformLocation(self._prog_points, "uView")
                loc_proj = GL.glGetUniformLocation(self._prog_points, "uProj")
                GL.glUniformMatrix4fv(loc_view, 1, GL.GL_TRUE, view)
                GL.glUniformMatrix4fv(loc_proj, 1, GL.GL_TRUE, proj)
                self._draw_samples(scan_mode)
                GL.glUseProgram(0)

            if self._id_ready and self._prompt_ids and not self.preview_hidden:
                GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
                try:
                    self._locate_markers(True)
                finally:
                    GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
            # ---- Pass 2: Full-screen EDL post-processing into default FBO ----
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, default_fbo)
            GL.glViewport(0, 0, vp_w, vp_h)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glDepthFunc(GL.GL_ALWAYS)
            GL.glUseProgram(self._prog_edl)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_color_tex)
            GL.glUniform1i(GL.glGetUniformLocation(self._prog_edl, "uColorTex"), 0)

            GL.glActiveTexture(GL.GL_TEXTURE1)
            GL.glBindTexture(GL.GL_TEXTURE_2D, self._fbo_depth_tex)
            GL.glUniform1i(GL.glGetUniformLocation(self._prog_edl, "uDepthTex"), 1)

            GL.glUniform2f(GL.glGetUniformLocation(self._prog_edl, "uTexelSize"), 1.0 / rw, 1.0 / rh)
            GL.glUniform1f(GL.glGetUniformLocation(self._prog_edl, "uNear"), znear)
            GL.glUniform1f(GL.glGetUniformLocation(self._prog_edl, "uFar"), zfar)
            GL.glUniform1f(GL.glGetUniformLocation(self._prog_edl, "uOrtho"), 1.0 if self._ortho_mode else 0.0)
            GL.glUniform1f(
                GL.glGetUniformLocation(self._prog_edl, "uEdlEnabled"), 1.0 if self._edl_enabled else 0.0
            )
            GL.glUniform1f(
                GL.glGetUniformLocation(self._prog_edl, "uPixelWorld"),
                2.0 * self._distance * math.tan(math.pi / 8) / vp_h,
            )
            # A continuous camera-relative depth cue separates front and rear
            # crowns without changing the range used by the scalar legend.
            GL.glUniform2f(
                GL.glGetUniformLocation(self._prog_edl, "uDepthCue"),
                self._distance,
                max(0.25, min(self._scene_radius * 0.8, self._distance * 0.42)),
            )
            GL.glUniform3f(GL.glGetUniformLocation(self._prog_edl, "uBgTop"), *bg_top)
            GL.glUniform3f(GL.glGetUniformLocation(self._prog_edl, "uBgBottom"), *bg_bot)

            a_quad = GL.glGetAttribLocation(self._prog_edl, "aQuad")
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_quad)
            GL.glEnableVertexAttribArray(a_quad)
            GL.glVertexAttribPointer(a_quad, 2, GL.GL_FLOAT, GL.GL_FALSE, 0, None)
            GL.glDrawArrays(GL.GL_TRIANGLE_STRIP, 0, 4)
            GL.glDisableVertexAttribArray(a_quad)
            GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
            GL.glUseProgram(0)

            GL.glDepthFunc(GL.GL_LESS)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
            GL.glActiveTexture(GL.GL_TEXTURE0)
            GL.glBindTexture(GL.GL_TEXTURE_2D, 0)
        else:
            # Safe fallback fixed-function rendering
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, default_fbo)
            GL.glViewport(0, 0, vp_w, vp_h)
            GL.glClearColor(bg_bot[0], bg_bot[1], bg_bot[2], 1.0)
            GL.glClear(GL.GL_COLOR_BUFFER_BIT | GL.GL_DEPTH_BUFFER_BIT)
            GL.glEnable(GL.GL_DEPTH_TEST)
            GL.glMatrixMode(GL.GL_PROJECTION)
            GL.glLoadMatrixf(proj.T)
            GL.glMatrixMode(GL.GL_MODELVIEW)
            GL.glLoadMatrixf(view.T)
            if n_disp > 0 and self._vbo_pos is not None and self._vbo_col is not None:
                GL.glPointSize(1.0)
                GL.glEnableClientState(GL.GL_VERTEX_ARRAY)
                GL.glEnableClientState(GL.GL_COLOR_ARRAY)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_pos)
                GL.glVertexPointer(3, GL.GL_FLOAT, 12, None)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, self._vbo_col)
                GL.glColorPointer(3, GL.GL_UNSIGNED_BYTE, 3, None)
                GL.glDrawArrays(GL.GL_POINTS, 0, n_disp)
                GL.glBindBuffer(GL.GL_ARRAY_BUFFER, 0)
                GL.glDisableClientState(GL.GL_COLOR_ARRAY)
                GL.glDisableClientState(GL.GL_VERTEX_ARRAY)

        if not self._id_ready and not scan_mode and self._prompt_ids and not self.preview_hidden:
            self._locate_markers(False)
        # ---- 3D Vector Overlays (Grid, Bounding Boxes, Prompt Markers, Axis Triad) ----
        GL.glMatrixMode(GL.GL_PROJECTION)
        GL.glLoadMatrixf(proj.T)
        GL.glMatrixMode(GL.GL_MODELVIEW)
        GL.glLoadMatrixf(view.T)

        if self._show_grid:
            self._draw_ground_grid(grid_col)

        if self._show_bboxes and not self._isolated:
            self._draw_bounding_boxes()

        vis = (len(self._markers), len(self._prompt_ids)) if not self.preview_hidden else (0, 0)
        if vis != self._last_visibility:
            self._last_visibility = vis
            self.marker_visibility.emit(*vis)
        # Trigger crisp 2D Qt overlay repaint (floating 3D labels, colorbar legend, scale bar)
        self._overlay.update()

    def _draw_ground_grid(self, grid_col: Tuple[float, float, float]) -> None:
        step = max(2.0, round(self._scene_radius / 6.0))
        half = step * 8.0
        cx, cy = float(self._target[0]), float(self._target[1])
        z0 = float(self._z_floor) - 0.05
        gx0 = math.floor(cx / step) * step
        gy0 = math.floor(cy / step) * step

        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        GL.glLineWidth(1.0)
        GL.glColor4f(grid_col[0], grid_col[1], grid_col[2], 0.45)
        GL.glBegin(GL.GL_LINES)
        for i in range(-8, 9):
            off = i * step
            GL.glVertex3f(gx0 - half, gy0 + off, z0)
            GL.glVertex3f(gx0 + half, gy0 + off, z0)
            GL.glVertex3f(gx0 + off, gy0 - half, z0)
            GL.glVertex3f(gx0 + off, gy0 + half, z0)
        GL.glEnd()
        GL.glDisable(GL.GL_BLEND)

    def _draw_wire_box(
        self, lo: np.ndarray, hi: np.ndarray, rgba: Tuple[float, float, float, float], width: float
    ) -> None:
        x0, y0, z0 = float(lo[0]), float(lo[1]), float(lo[2])
        x1, y1, z1 = float(hi[0]), float(hi[1]), float(hi[2])
        GL.glLineWidth(width)
        GL.glColor4f(*rgba)
        GL.glBegin(GL.GL_LINES)
        # Bottom rectangle
        for a, b in [
            ((x0, y0, z0), (x1, y0, z0)),
            ((x1, y0, z0), (x1, y1, z0)),
            ((x1, y1, z0), (x0, y1, z0)),
            ((x0, y1, z0), (x0, y0, z0)),
            # Top rectangle
            ((x0, y0, z1), (x1, y0, z1)),
            ((x1, y0, z1), (x1, y1, z1)),
            ((x1, y1, z1), (x0, y1, z1)),
            ((x0, y1, z1), (x0, y0, z1)),
            # Verticals
            ((x0, y0, z0), (x0, y0, z1)),
            ((x1, y0, z0), (x1, y0, z1)),
            ((x1, y1, z0), (x1, y1, z1)),
            ((x0, y1, z0), (x0, y1, z1)),
        ]:
            GL.glVertex3f(*a)
            GL.glVertex3f(*b)
        GL.glEnd()

    def _draw_bounding_boxes(self) -> None:
        if self._pos_prompt_xyz:
            return
        GL.glEnable(GL.GL_BLEND)
        GL.glBlendFunc(GL.GL_SRC_ALPHA, GL.GL_ONE_MINUS_SRC_ALPHA)
        if self._show_all_bboxes:
            for uid, (lo, hi) in self._instance_bboxes.items():
                if uid in self._selected_instances:
                    continue
                r, g, b = instance_palette_color(uid)
                self._draw_wire_box(lo, hi, (r / 255.0, g / 255.0, b / 255.0, 0.45), 1.1)

        for uid in self._selected_instances:
            box = self._instance_bboxes.get(uid)
            if box is not None:
                self._draw_wire_box(box[0], box[1], (0.22, 0.94, 1.0, 0.95), 2.0)

        GL.glDisable(GL.GL_BLEND)

    def _paint_2d_overlays_on(self, target_widget: QWidget) -> None:
        """Render crisp anti-aliased 2D overlays (3D floating labels, colorbar legend, scale bar)."""
        if self._frame is None:
            return
        view, proj = self._frame.view, self._frame.projection
        painter = QPainter(target_widget)
        painter.setRenderHint(QPainter.RenderHint.Antialiasing, True)
        painter.setRenderHint(QPainter.RenderHint.TextAntialiasing, True)

        w, h = self.width(), self.height()
        is_light = self._backdrop_theme == "light_paper"
        mvp = (proj @ view).astype(np.float32)

        if self._cloud is None:
            painter.end()
            return
        # Small, labeled, resolution-independent orientation tripod.
        center = QPointF(46, h - 47)
        painter.setFont(QFont("Segoe UI", 8, QFont.Weight.DemiBold))
        for axis in np.argsort(view[2, :3]):
            point = center + QPointF(float(view[0, axis]) * 29, -float(view[1, axis]) * 29)
            color = QColor(("#f68479", "#66dcb0", "#7cb8ff")[axis])
            painter.setPen(QPen(color, 1.6))
            painter.drawLine(center, point)
            painter.setBrush(color)
            painter.drawEllipse(point, 2.1, 2.1)
            delta = point - center
            point += delta * (10.0 / max(1.0, math.hypot(delta.x(), delta.y())))
            painter.drawText(
                QRectF(point.x() - 7, point.y() - 7, 14, 14), Qt.AlignmentFlag.AlignCenter, "XYZ"[axis]
            )
        # 1. Floating 3D Instance Labels (#ID · 16.4m)
        single_isolated = self._isolated and len(self._selected_instances) == 1
        if (
            not self._pos_prompt_xyz
            and not single_isolated
            and (self._show_3d_labels or self._selected_instances)
            and self._instance_records
        ):
            font = QFont("Microsoft YaHei UI", 9)
            font.setBold(True)
            painter.setFont(font)
            fm = QFontMetrics(font)

            # Show selected first, then up to 45 visible labels without overlapping
            ordered = sorted(
                (
                    r
                    for r in self._instance_records
                    if (self._show_3d_labels and not self._isolated) or r.instance_id in self._selected_instances
                ),
                key=lambda r: (0 if r.instance_id in self._selected_instances else 1, -r.height_m),
            )[:60]

            placed_rects: List[QRectF] = []
            origin = self._cloud.origin
            for rec in ordered:
                box = self._instance_bboxes.get(rec.instance_id)
                if box is not None:
                    top_pt = np.array(
                        [0.5 * (box[0][0] + box[1][0]), 0.5 * (box[0][1] + box[1][1]), box[1][2] + 0.35, 1.0],
                        dtype=np.float32,
                    )
                else:
                    top_pt = np.array(
                        [rec.x - origin[0], rec.y - origin[1], rec.z_top - origin[2] + 0.35, 1.0],
                        dtype=np.float32,
                    )
                clip = mvp @ top_pt
                if clip[3] <= 1e-4:
                    continue
                ndc = clip[:3] / clip[3]
                if not (-0.98 <= ndc[0] <= 0.98 and -0.95 <= ndc[1] <= 0.95 and -1.0 <= ndc[2] <= 1.0):
                    continue
                sx = (ndc[0] * 0.5 + 0.5) * w
                sy = (0.5 - ndc[1] * 0.5) * h

                txt = f"#{rec.instance_id} · {self._tree_text(rec)}"
                tw = fm.horizontalAdvance(txt) + 10
                th = fm.height() + 4
                rect = QRectF(sx - tw * 0.5, sy - th, tw, th)
                if rect.top() < (48 if self._click_mode else 6) or rect.left() < 4 or rect.right() > w - 6:
                    continue
                if self._hud_label.isVisible() and rect.intersects(QRectF(self._hud_label.geometry())):
                    continue
                if any(rect.intersects(pr) for pr in placed_rects):
                    continue
                placed_rects.append(rect)

                is_sel = rec.instance_id in self._selected_instances
                bg = QColor(12, 74, 96, 225) if is_sel else QColor(18, 22, 30, 185)
                border = QColor(56, 238, 255, 240) if is_sel else QColor(95, 115, 145, 175)
                painter.setPen(QPen(border, 1.2 if is_sel else 0.8))
                painter.setBrush(bg)
                painter.drawRoundedRect(rect, 4, 4)
                painter.setPen(QColor(245, 250, 255))
                painter.drawText(rect, Qt.AlignmentFlag.AlignCenter, txt)

        # 2. Colorbar Legend (right side) when coloring by scalar (Elevation / AGL / Intensity)
        lo, hi, unit = self._scalar_range
        if unit and hi > lo and not (self._pos_prompt_xyz and not self.preview_hidden):
            bar_w = 7
            bar_h = min(162, max(100, h - 180))
            bx = w - 22
            by = h - bar_h - 81
            lut = COLORMAPS[self._colormap_name]

            # Backing pill
            pill_bg = QColor(245, 247, 252, 215) if is_light else QColor(23, 23, 23, 180)
            pill_txt = QColor(28, 34, 44) if is_light else QColor(228, 228, 226)
            painter.setPen(QPen(QColor(104, 104, 104, 110), 1))
            painter.setBrush(pill_bg)
            is_tree = self._color_mode in TREE_MAPS
            left = 70 if is_tree else 54
            painter.drawRoundedRect(bx - left, by - 26, left + 14, bar_h + (61 if is_tree else 40), 10, 10)

            ramp = QLinearGradient(bx, by + bar_h, bx, by)
            for k in range(0, 256, 5):
                ramp.setColorAt(k / 255.0, QColor(*map(int, lut[k])))
            painter.fillRect(QRectF(bx, by, bar_w, bar_h), ramp)

            painter.setPen(QPen(QColor(130, 145, 170), 1))
            painter.setBrush(Qt.BrushStyle.NoBrush)
            painter.drawRect(bx, by, bar_w, bar_h)

            lf = QFont("Microsoft YaHei UI", 8)
            painter.setFont(lf)
            painter.setPen(pill_txt)
            painter.drawText(QRectF(bx - left + 2, by - 21, left + 8, 14), Qt.AlignmentFlag.AlignCenter, unit)
            for frac, val in [(0.0, hi), (0.5, 0.5 * (lo + hi)), (1.0, lo)]:
                yy = by + frac * bar_h - 7
                painter.drawText(
                    QRectF(bx - left + 2, yy, left - 6, 14),
                    Qt.AlignmentFlag.AlignRight | Qt.AlignmentFlag.AlignVCenter,
                    f"{val:.{TREE_MAPS[self._color_mode][3]}f}" if is_tree else f"{val:.1f}",
                )
            if is_tree:
                painter.fillRect(QRectF(bx - 58, by + bar_h + 14, 9, 9), QColor(68, 79, 90))
                painter.drawText(QRectF(bx - 44, by + bar_h + 11, 52, 15), Qt.AlignmentFlag.AlignCenter, "无测值")

        # 3. Dynamic Metric Scale Bar (bottom-right)
        if self._cloud is not None and self._cloud.num_points > 0:
            # Compute meters per pixel at target depth
            world_h_at_target = 2.0 * self._distance * math.tan(math.radians(22.5))
            m_per_px = world_h_at_target / max(1.0, float(h))
            bar_m = _nice_scale_meters(m_per_px * 110.0)
            bar_px = max(36.0, min(180.0, bar_m / max(1e-6, m_per_px)))
            sx1 = w - 20
            sx0 = sx1 - bar_px
            sy = h - 22

            txt_col = QColor(30, 36, 48) if is_light else QColor(224, 232, 245)
            bg_col = QColor(245, 247, 252, 210) if is_light else QColor(16, 20, 28, 180)
            painter.setPen(Qt.PenStyle.NoPen)
            painter.setBrush(bg_col)
            painter.drawRoundedRect(QRectF(sx0 - 8, sy - 18, bar_px + 16, 28), 5, 5)

            painter.setPen(QPen(txt_col, 2.0))
            painter.drawLine(int(sx0), int(sy), int(sx1), int(sy))
            painter.drawLine(int(sx0), int(sy - 5), int(sx0), int(sy + 2))
            painter.drawLine(int(sx1), int(sy - 5), int(sx1), int(sy + 2))

            sf = QFont("Microsoft YaHei UI", 9)
            painter.setFont(sf)
            label = f"{bar_m:.0f} m" if bar_m >= 1.0 else f"{bar_m * 100:.0f} cm"
            painter.drawText(QRectF(sx0 - 6, sy - 17, bar_px + 12, 15), Qt.AlignmentFlag.AlignCenter, label)

        # 4. SelectAnyTree CHM Treetop Priors & Interactive Prompt Click Badges (+, -, ★CHM)
        def _project_3d(pt3: np.ndarray) -> Optional[Tuple[float, float]]:
            v4 = np.array([float(pt3[0]), float(pt3[1]), float(pt3[2]), 1.0], dtype=np.float32)
            clip = mvp @ v4
            if clip[3] <= 1e-4:
                return None
            ndc = clip[:3] / clip[3]
            if not (-1.05 <= ndc[0] <= 1.05 and -1.05 <= ndc[1] <= 1.05 and -1.0 <= ndc[2] <= 1.0):
                return None
            return (ndc[0] * 0.5 + 0.5) * w, (0.5 - ndc[1] * 0.5) * h

        # 4a. Optional all-CHM treetop peaks across the plot
        if not self._isolated and self._show_chm_peaks and len(self._all_chm_peaks_xyz) > 0:
            painter.setPen(QPen(QColor(224, 249, 255, 220), 1.3))
            painter.setBrush(QColor(6, 182, 212, 185))
            for pk in self._all_chm_peaks_xyz:
                proj_pk = _project_3d(pk)
                if proj_pk is None:
                    continue
                px, py = proj_pk
                painter.drawEllipse(QRectF(px - 4.5, py - 4.5, 9.0, 9.0))

        # Keep the tree visible: the auto peak is a small diamond, not a
        # user prompt. Signed markers remain attached to their 3-D samples.
        if not self.preview_hidden:
            if self._paired_chm_peak_xyz is not None and self._show_chm_peaks:
                peak = _project_3d(self._paired_chm_peak_xyz)
                if peak:
                    painter.save()
                    painter.translate(float(peak[0]), float(peak[1]))
                    painter.rotate(45)
                    painter.setPen(QPen(QColor("white"), 1.4))
                    painter.setBrush(QColor("#00b6ce"))
                    painter.drawRect(QRectF(-4, -4, 8, 8))
                    painter.restore()
            for _, positive, px, py in self._markers:
                painter.setPen(QPen(QColor(0, 0, 0, 150), 3.7))
                painter.setBrush(QColor("#069b69" if positive else "#e54943"))
                dot = QRectF(px - 7, py - 7, 14, 14)
                painter.drawEllipse(dot)
                painter.setPen(QPen(QColor("white"), 1.55))
                painter.drawEllipse(dot)
                painter.drawLine(int(px - 3), int(py), int(px + 3), int(py))
                if positive:
                    painter.drawLine(int(px), int(py - 3), int(px), int(py + 3))
        painter.end()

    # ---- Accurate 3D Point Picking ----

    def _pick_scan(self, sx, sy, radius_px):
        """Unproject the actual visible return; never pick a hidden voxel behind it."""
        dpr = self.devicePixelRatioF()
        px, py = sx * dpr, self._fbo_h - sy * dpr
        radius = math.ceil(radius_px * dpr)
        x0, y0 = max(0, int(px) - radius), max(0, int(py) - radius)
        x1, y1 = min(self._fbo_w, int(px) + radius + 1), min(self._fbo_h, int(py) + radius + 1)
        if x1 <= x0 or y1 <= y0:
            return None
        depths = np.empty((y1 - y0, x1 - x0), np.float32)
        self.makeCurrent()
        try:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glReadPixels(x0, y0, x1 - x0, y1 - y0, GL.GL_DEPTH_COMPONENT, GL.GL_FLOAT, depths)
        finally:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
            self.doneCurrent()
        ys, xs = np.nonzero(depths < 1.0)
        if not len(xs):
            return None
        x, y = x0 + xs + 0.5, y0 + ys + 0.5
        distances = (x - px) ** 2 + (y - py) ** 2
        i = np.lexsort((depths[ys, xs], distances))[0]
        if distances[i] > radius**2:
            return None
        point = np.linalg.solve(
            self._scan_mvp,
            [2 * x[i] / self._fbo_w - 1, 2 * y[i] / self._fbo_h - 1, 2 * depths[ys[i], xs[i]] - 1, 1.0],
        )
        local = (point[:3] / point[3]).astype(np.float32)
        best = (float("inf"), 0)
        # Resolve to an editable sample, in bounded chunks without allocating a second global tree.
        for start in range(0, len(self._display_xyz), 250_000):
            delta = self._display_xyz[start : start + 250_000] - local
            d2 = np.einsum("ij,ij->i", delta, delta)
            j = d2.argmin()
            best = min(best, (float(d2[j]), start + j))
        return int(self._display_idx[best[1]])

    def _slots_near(self, px, py, r):
        x0, y0 = max(0, px - r), max(0, py - r)
        w, h = min(self._fbo_w, px + r + 1) - x0, min(self._fbo_h, py + r + 1) - y0
        if min(w, h) < 1:
            return np.empty((0, 0), np.int32), x0, y0
        rgba = np.empty((h, w, 4), np.uint8)
        GL.glReadPixels(x0, y0, w, h, GL.GL_RGBA, GL.GL_UNSIGNED_BYTE, rgba)
        return unpack_ids(rgba), x0, y0

    def _locate_markers(self, gpu):
        frame = self._frame
        pixels, _, visible = frame.project(self._cloud.xyz[[i for i, _ in self._prompt_ids]])
        for (idx, positive), (px, py), inside in zip(self._prompt_ids, pixels, visible):
            if not inside:
                continue
            px, py = int(px), int(py)
            if gpu:
                # +/-1 only reconciles sub-pixel rounding. Never substitute a nearby ID.
                slot = np.searchsorted(self._display_idx, idx)
                if slot >= len(self._display_idx) or self._display_idx[slot] != idx:
                    continue
                ids, x0, y0 = self._slots_near(px, py, 1)
                yy, xx = np.nonzero(ids == slot)
                if not len(xx):
                    continue
                px, py = x0 + int(xx[0]), y0 + int(yy[0])
            else:
                if (
                    frame.cpu_pick(
                        self._display_xyz,
                        self._display_idx,
                        (px + 0.5) / frame.dpr,
                        (frame.height - py - 0.5) / frame.dpr,
                        0,
                    )
                    != idx
                ):
                    continue
            self._markers.append((idx, positive, (px + 0.5) / frame.dpr, (frame.height - py - 0.5) / frame.dpr))

    def _pick_slot(self, frame, sx, sy, radius_px):
        x, y = frame.pixel(sx, sy)
        radius = radius_px * frame.dpr
        self.makeCurrent()
        try:
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self._fbo)
            GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT1)
            ids, x0, y0 = self._slots_near(x, y, math.ceil(radius))
        finally:
            GL.glReadBuffer(GL.GL_COLOR_ATTACHMENT0)
            GL.glBindFramebuffer(GL.GL_FRAMEBUFFER, self.defaultFramebufferObject())
            self.doneCurrent()
        yy, xx = np.nonzero((ids >= 0) & (ids < len(self._display_idx)))
        if not len(xx):
            return None
        dist = (xx + x0 - x) ** 2 + (yy + y0 - y) ** 2
        k = int(dist.argmin())
        if dist[k] > radius**2:
            return None
        return int(self._display_idx[ids[yy[k], xx[k]]])

    def pick_point_at(self, sx: float, sy: float, radius_px: float = 5.0) -> Optional[int]:
        if self._cloud is None or not len(self._display_xyz):
            return None
        if self._click_mode and (self.preview_hidden or self.showing_scan):
            return None
        frame = self._frame
        if frame is not None and self.isValid():
            try:
                if not self._click_mode and self.showing_scan and self._scan_mvp is not None:
                    return self._pick_scan(sx, sy, radius_px)
                if self._id_ready:
                    return self._pick_slot(frame, sx, sy, radius_px)
            except (GLError, np.linalg.LinAlgError):
                pass
        if frame is None or self.showing_scan:
            d = self.devicePixelRatioF()
            frame = RenderFrame(
                *self._compute_matrices()[:2],
                max(1, int(self.width() * d + 0.5)),
                max(1, int(self.height() * d + 0.5)),
                d,
            )
        return frame.cpu_pick(self._display_xyz, self._display_idx, sx, sy, radius_px)

    # ---- Mouse & Wheel Events ----

    def mousePressEvent(self, event: QMouseEvent) -> None:
        self._press_pos = event.position().toPoint()
        self._last_pos = self._press_pos
        self._dragging = False
        self._drag_button = event.button()
        self.setFocus()
        super().mousePressEvent(event)

    def mouseMoveEvent(self, event: QMouseEvent) -> None:
        if self._last_pos is None or self._drag_button is None:
            return
        cur = event.position().toPoint()
        if not self._dragging and self._press_pos is not None:
            if (cur - self._press_pos).manhattanLength() >= 4:
                self._dragging = True
        if not self._dragging:
            return

        dx = cur.x() - self._last_pos.x()
        dy = cur.y() - self._last_pos.y()
        self._last_pos = cur

        self._fit_active = False
        if self._drag_button == Qt.MouseButton.LeftButton:
            self._azimuth -= dx * 0.42
            self._elevation = float(np.clip(self._elevation + dy * 0.42, -89.0, 89.0))
            self.update()
        elif self._drag_button in (Qt.MouseButton.RightButton, Qt.MouseButton.MiddleButton):
            self._pan_camera(dx, dy)
            self.update()

    def mouseReleaseEvent(self, event: QMouseEvent) -> None:
        btn = event.button()
        pos = event.position()
        valid_press = self._press_pos is not None and self._drag_button == btn
        dragged = self._dragging or (valid_press and (pos.toPoint() - self._press_pos).manhattanLength() >= 4)
        self._dragging = False
        self._drag_button = None
        self._last_pos = None
        right = btn == Qt.MouseButton.RightButton
        if dragged:
            self.update()
        elif self._click_mode and (self.preview_hidden or self.showing_scan):
            # Also guard the interval between switching layers and the next
            # completed paint; the last framebuffer may still be a raw scan.
            self.update()
        elif valid_press and (
            btn == Qt.MouseButton.LeftButton or (right and self._click_mode and not self._isolated)
        ):
            mods = event.modifiers()
            if not self._click_mode:
                mode = "toggle" if mods & Qt.KeyboardModifier.ControlModifier else "primary"
            elif right or mods & Qt.KeyboardModifier.AltModifier:
                mode = "add_neg"
            elif mods & Qt.KeyboardModifier.ShiftModifier:
                mode = "add_pos"
            else:
                mode = "add_neg" if self._negative_tool else "primary"
            # A negative prompt must obey the same visibility rules as a positive one.
            picked = self.pick_point_at(pos.x(), pos.y())
            if picked is not None:
                self.point_picked.emit(picked, mode)
            elif not self._click_mode:
                self.empty_clicked.emit()
            else:
                self.pick_missed.emit()
        self._press_pos = None
        super().mouseReleaseEvent(event)

    def mouseDoubleClickEvent(self, event: QMouseEvent) -> None:
        if not self._click_mode and event.button() == Qt.MouseButton.LeftButton and self._cloud is not None:
            pos = event.position()
            picked = self.pick_point_at(pos.x(), pos.y())
            if picked is not None:
                self._fit_active = False
                self._target = self._cloud.xyz[picked].copy()
                self.update()
        super().mouseDoubleClickEvent(event)

    def wheelEvent(self, event: QWheelEvent) -> None:
        delta = event.angleDelta().y()
        if delta != 0:
            self._fit_active = False
            # Zoom about the cursor on the target plane, not about the center of the window.
            previous = self._distance
            factor = 0.86 ** float(np.clip(delta / 120.0, -6, 6))
            self._distance = float(np.clip(previous * factor, 0.08, max(800.0, self._scene_radius * 25.0)))
            view = self._compute_matrices()[0]
            scale = (previous - self._distance) * 2.0 * math.tan(math.pi / 8) / max(1, self.height())
            pos = event.position()
            self._target += scale * (
                (pos.x() - self.width() / 2.0) * view[0, :3] + (self.height() / 2.0 - pos.y()) * view[1, :3]
            )
            self.update()

    def _pan_camera(self, dx: float, dy: float) -> None:
        view, _, _, _ = self._compute_matrices()
        right = view[0, :3]
        up = view[1, :3]
        scale = self._distance * 2.0 * math.tan(math.pi / 8) / max(1, self.height())
        self._target = self._target - right * (dx * scale) + up * (dy * scale)
