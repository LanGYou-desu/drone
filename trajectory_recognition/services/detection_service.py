"""
检测服务 — Detection Service

管理双目检测会话的完整生命周期。
每个会话在后台线程中运行检测流水线。
"""

import math
import os
import threading
import time
from contextlib import closing
from dataclasses import dataclass, field
from enum import Enum
from typing import Optional
from uuid import uuid4

try:
    import cv2
except ImportError:
    cv2 = None

# 项目根目录
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


class SessionStatus(str, Enum):
    IDLE = "idle"
    RUNNING = "running"
    STOPPING = "stopping"
    PAUSED = "paused"
    COMPLETED = "completed"
    ERROR = "error"


@dataclass
class DetectionSession:
    session_id: str = field(default_factory=lambda: uuid4().hex[:8])
    status: SessionStatus = SessionStatus.IDLE
    progress: float = 0.0
    current_frame_a: int = 0
    current_frame_b: int = 0
    total_frames: int = 0
    track_count: int = 0
    points_3d: int = 0
    platform_id: str = "visible"
    source_a: str = ""
    source_b: str = ""
    started_at: Optional[float] = None
    finished_at: Optional[float] = None
    error_message: str = ""
    config_snapshot: dict = field(default_factory=dict)
    stereo_params: dict = field(default_factory=dict)
    skipped_pairs: int = 0
    router: Optional[object] = field(default=None, repr=False)
    routing_mode: str = "endpoint"
    stream_error: Optional[Exception] = None
    rejected: int = 0
    paired: int = 0
    group_id: str = ""
    skew_ms: float = 0
    primary: Optional[object] = field(default=None, repr=False)
    synced_points: int = 0
    sync_error: str = ""
    lock: object = field(default_factory=threading.RLock, repr=False)
    uploads: Optional[object] = field(default=None, repr=False)

    # 非序列化：运行时对象
    _detector: Optional[object] = field(default=None, repr=False)
    _tracker: Optional[object] = field(default=None, repr=False)
    _stereo: Optional[object] = field(default=None, repr=False)
    _thread: Optional[threading.Thread] = field(default=None, repr=False)
    _pause_event: Optional[threading.Event] = field(default=None, repr=False)
    _frame_a: Optional[bytes] = field(default=None, repr=False)  # 左目最新帧 JPEG
    _frame_b: Optional[bytes] = field(default=None, repr=False)  # 右目最新帧 JPEG
    _stop_event: Optional[threading.Event] = field(default=None, repr=False)

    @property
    def duration(self) -> float:
        if self.started_at is None:
            return 0.0
        end = self.finished_at or time.time()
        return end - self.started_at

    def to_dict(self) -> dict:
        return {
            "session_id": self.session_id,
            "status": self.status.value,
            "progress": round(self.progress, 3),
            "current_frame_a": self.current_frame_a,
            "current_frame_b": self.current_frame_b,
            "total_frames": self.total_frames,
            "track_count": self.track_count,
            "points_3d": self.points_3d,
            "platform_id": self.platform_id,
            "input_source": self.config_snapshot["detection"]["input_source"],
            "camera_mode": self.config_snapshot["detection"]["camera_mode"],
            "auto_save": self.config_snapshot["detection"].get("auto_save", True),
            "skipped_pairs": self.skipped_pairs,
            "routing_mode": self.routing_mode,
            "rejected": self.rejected,
            "paired": self.paired,
            "group_id": self.group_id,
            "skew_ms": self.skew_ms,
            "primary_id": self.primary.track_id if self.primary else None,
            "synced_points": self.synced_points,
            "sync_error": self.sync_error,
            "duration": round(self.duration, 1),
            "error": self.error_message,
        }


# ── 全局会话注册表 ──────────────────────────────────

_sessions: dict[str, DetectionSession] = {}
_active_session_id: Optional[str] = None
_sessions_lock = threading.RLock()
_groups: dict[str, dict] = {}


def _load_config():
    from trajectory_reconstruction.core.config.config_manager import ensure_config
    return ensure_config()


def _session(cfg, a, b, pid, options, uploads=None, router=None, group_id=""):
    session = DetectionSession(
        source_a=a, source_b=b, platform_id=pid, uploads=uploads,
        config_snapshot={"detection": {**cfg.get("detection", {}), **options},
                         "platforms": cfg.get("platforms", {})},
        status=SessionStatus.RUNNING, started_at=time.time(), router=router, group_id=group_id,
        routing_mode="auto" if router else "endpoint",
        _pause_event=threading.Event(), _stop_event=threading.Event(),
    )
    session._pause_event.set()
    session._thread = threading.Thread(target=_run_detection_pipeline, args=(session,), daemon=True)
    return session


def has_active_detection():
    with _sessions_lock:
        return any(s._thread.is_alive() for s in _sessions.values())


def _launch(sessions, router=None):
    global _active_session_id
    from trajectory_recognition.services.data_bridge import select_live_sessions
    if has_active_detection():
        raise RuntimeError("已有检测任务，请先停止并等待设备释放")
    if sessions[0].config_snapshot["detection"].get("auto_save", True):
        select_live_sessions(sessions)
    _groups.clear()
    _sessions.clear()
    _sessions.update({s.session_id: s for s in sessions})
    _active_session_id = sessions[0].session_id
    try:
        if router:
            router.start(sessions)
        for session in sessions:
            session._thread.start()
    except Exception:
        for session in sessions:
            session._stop_event.set()
        if router:
            router.close()
        raise


def start_detection(source_a, source_b, platform_id, options, uploads=None):
    with _sessions_lock:
        session = _session(_load_config(), source_a, source_b, platform_id, options, uploads)
        _launch([session])
        return session


def start_group(profiles, options, routing="auto"):
    from trajectory_recognition.detection.stream_router import StreamRouter
    with _sessions_lock:
        cfg = _load_config()
        router = StreamRouter(profiles, routing)
        gid = uuid4().hex[:8]
        sessions = []
        for profile in profiles:
            settings = dict(options, input_source=profile.get('input_source', 'stream'), camera_mode=profile['camera_mode'])
            if profile.get("model"):
                settings["model"] = profile["model"]
            sessions.append(_session(cfg, None, None, profile["platform_id"], settings,
                                     router=router, group_id=gid))
        _launch(sessions, router)
        group = {"group_id": gid, "routing_mode": routing,
                 "sessions": {s.session_id: s for s in sessions}}
        _groups[gid] = group
        return group_to_dict(group)


def get_group(group_id: str | None = None) -> dict | None:
    with _sessions_lock:
        if group_id:
            return _groups.get(group_id)
        return next(iter(_groups.values()), None)


def group_to_dict(group: dict) -> dict:
    sessions = list(group["sessions"].values())
    statuses = [s.status.value for s in sessions]
    status = next((key for key in ("running", "paused", "stopping", "error")
                   if key in statuses), "completed")
    return {"group_id": group["group_id"], "routing_mode": group["routing_mode"],
            "status": status, "sessions": [s.to_dict() for s in sessions]}


def control_group(group_id: str, action: str):
    group = get_group(group_id) if group_id else None
    if not group:
        raise ValueError("流组不存在或已切换")
    allowed = {"pause": ("running",), "resume": ("paused",), "stop": ("running", "paused")}
    for session in group["sessions"].values():
        with session.lock:
            if session.status.value in allowed[action]:
                control_detection(session, action)
    return group_to_dict(group)


# BBOX 颜色（按类别）
_CLASS_COLORS = [
    (0, 255, 0), (255, 0, 0), (0, 0, 255), (255, 255, 0),
    (255, 0, 255), (0, 255, 255), (128, 255, 0), (255, 128, 0),
]

def _draw_bboxes(image, detections):
    """在图像上绘制检测框和类别标签"""
    if cv2 is None:
        return
    for det in detections:
        x1, y1, x2, y2 = map(int, det.bbox)
        c = _CLASS_COLORS[det.class_id % len(_CLASS_COLORS)]
        cv2.rectangle(image, (x1, y1), (x2, y2), c, 2)
        label = f"{det.class_name} {det.confidence:.2f}"
        (tw, th), _ = cv2.getTextSize(label, cv2.FONT_HERSHEY_SIMPLEX, 0.5, 1)
        cv2.rectangle(image, (x1, y1 - th - 4), (x1 + tw + 4, y1), c, -1)
        cv2.putText(image, label, (x1 + 2, y1 - 4), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1)


def _to_world(pt3d, platform_pos):
    """将相机局部坐标转换为世界坐标

    输入: 相机坐标系 (X=右 Y=↓ Z=前, OpenCV标准)
    输出: 世界坐标系 (X=右 Y=↑ Z=前)
    步骤: Y轴翻转 → 平台旋转(extrinsic Yaw→Pitch→Roll) → 平台平移
    """
    platform_pos = platform_pos or {}
    x, y_down, z = pt3d
    pitch = math.radians(platform_pos.get("pitch", 0))
    yaw   = math.radians(platform_pos.get("yaw", 0))
    roll  = math.radians(platform_pos.get("roll", 0))

    # 1. 摄像头坐标系 → 世界坐标系: Y轴翻转 (↓ → ↑)
    y = -y_down

    # 2. 旋转: 平台朝向 (extrinsic Yaw→Pitch→Roll)
    # Yaw: 绕世界Y(↑)轴, 正=右转
    x2 = x * math.cos(yaw) + z * math.sin(yaw)
    z2 = z * math.cos(yaw) - x * math.sin(yaw)
    x, z = x2, z2

    # Pitch: 绕世界X(右)轴, 正=抬头 → 前方(Z)贡献高度, 高度(Y)减少前方
    y2 = y * math.cos(pitch) + z * math.sin(pitch)
    z2 = z * math.cos(pitch) - y * math.sin(pitch)
    y, z = y2, z2

    # Roll: 绕世界Z(前)轴, 正=右滚
    # R_z(+θ) 使 Y 轴向 -X 旋转（左滚），正=右滚需用 R_z(-θ)
    x2 =  x * math.cos(roll) + y * math.sin(roll)
    y2 = -x * math.sin(roll) + y * math.cos(roll)
    x, y = x2, y2

    # 3. 平移
    return [
        x + platform_pos.get("pos_x", 0),
        y + platform_pos.get("pos_y", 0),
        z + platform_pos.get("pos_z", 0),
    ]


def _triangulator(platform, width, height):
    from trajectory_recognition.detection.stereo import StereoTriangulator, StereoParams
    from trajectory_recognition.detection.video_input import VideoError
    params = StereoParams(**{key: platform[key] for key in (
        "baseline", "fov_horizontal", "fov_vertical", "resolution_width",
        "resolution_height", "focal_length_px") if key in platform})
    if (params.baseline <= 0 or min(params.resolution_width, params.resolution_height) <= 0
            or params.focal_length_px < 0 or not 0 < params.fov_horizontal < 180
            or not 0 < params.fov_vertical < 180):
        raise VideoError("请检查平台的基线、焦距、视场角和单眼分辨率")
    if params.focal_length_px:
        scale = width / params.resolution_width
        if not math.isclose(scale, height / params.resolution_height, rel_tol=0.01):
            raise VideoError("单眼画幅比例与标定不符，请更新分辨率和像素焦距")
        params.focal_length_px *= scale
    params.resolution_width, params.resolution_height = width, height
    return StereoTriangulator(params)


def _update_tracks(session, a, left, right, stereo, platform):
    config = session.config_snapshot["detection"]
    tracker = session._tracker
    tracks = tracker.update(left, a.index, a.timestamp)
    # update 保存的是左目检测框本身，只关联本帧命中的目标。
    by_box = {id(t.bboxes[-1]): t for t in tracks if not t.frames_since_update}
    rows = []
    matches = stereo.match_detections(left, right, target_class_id=config.get("target_class_id"))
    for detection, _, point in matches:
        track = by_box.get(id(detection.bbox))
        if track is None or point is None:
            continue
        world = _to_world(point, platform)
        if all(map(math.isfinite, world)):
            track.add_point_3d(*world, ts=a.timestamp)
            rows.append((track.track_id, a.timestamp, *world))
            session.points_3d += 1
    session.track_count = len(tracks)
    current = session.primary
    if (not current or not current.is_active or current.frames_since_update > 5
            or a.timestamp - current.timestamps_3d[-1] > 2):
        candidates = [t for t in tracks if t.timestamps_3d and t.timestamps_3d[-1] == a.timestamp]
        session.primary = max(candidates, key=lambda t: len(t.positions), default=current)
    if config["input_source"] != "file":
        tracker.trim_live(session.primary.track_id if session.primary else None)
    return rows


def _sync(session):
    from trajectory_recognition.services.data_bridge import publish_video
    if session.config_snapshot["detection"].get("auto_save", True):
        try:
            publish_video(session)
            session.sync_error = ""
        except (OSError, ValueError):
            session.sync_error = "同步失败，请检查 data/live 写入权限和磁盘空间"


def _run_detection_pipeline(session):
    from trajectory_recognition.detection.video_input import stereo_pairs, VideoError
    from trajectory_recognition.detection.engine import YOLODetector
    from trajectory_recognition.detection.tracker import MultiTracker

    cfg = session.config_snapshot["detection"]
    platform = session.config_snapshot["platforms"].get(session.platform_id, {})
    from video_records import start_record, append_points
    db = None
    try:
        db = start_record(session)
        _sync(session)
        path = os.path.join(_PROJECT_ROOT, cfg.get("model", "models/yolo/detect.pt"))
        if not os.path.isfile(path):
            raise VideoError("未找到检测模型，请在设置中选择本地 YOLO 权重")
        detector = YOLODetector(
            model_path=path, confidence=cfg["confidence_threshold"],
            nms_threshold=cfg.get("nms_threshold", 0.45), device=cfg.get("device", "cpu"),
            input_size=(cfg.get("input_width", 640), cfg.get("input_height", 640)),
            target_classes=cfg.get("target_classes", [0]),
        )
        session._tracker = MultiTracker(tracker_type=cfg.get("tracker", "bytetrack"))
        detector.warmup()
        stereo = None
        next_sync = 0
        with closing(stereo_pairs(session)) as pairs:
            for a, b in pairs:
                if stereo is None:
                    shape = a.image.shape
                    stereo = _triangulator(platform, shape[1], shape[0])
                    session.stereo_params = vars(stereo.params)
                elif a.image.shape != shape:
                    raise VideoError("视频分辨率变化，请检查标定后重新启动")
                left, right = detector.detect(a.image), detector.detect(b.image)
                with session.lock:
                    rows = _update_tracks(session, a, left, right, stereo, platform)
                append_points(db, rows)
                for sample, detections, attr in ((a, left, "_frame_a"), (b, right, "_frame_b")):
                    _draw_bboxes(sample.image, detections)
                    ok, jpg = cv2.imencode(".jpg", sample.image, [cv2.IMWRITE_JPEG_QUALITY, 72])
                    if ok:
                        setattr(session, attr, jpg.tobytes())
                session.paired += 1
                session.current_frame_a, session.current_frame_b = a.index, b.index
                if session.total_frames:
                    session.progress = min(a.index / session.total_frames, 1)
                if time.monotonic() >= next_sync:
                    _sync(session)
                    next_sync = time.monotonic() + 0.75
        if session.total_frames and not session._stop_event.is_set():
            session.progress = 1
    except VideoError as exc:
        if not session._stop_event.is_set():
            session.error_message = str(exc)
    except Exception as exc:
        session.error_message = f"检测失败（{type(exc).__name__}），请检查模型、设备和输入参数"
        print("[检测]", session.error_message)
    finally:
        if db is not None:
            db.close()
        if session.uploads:
            session.uploads.cleanup()
        session.source_a = session.source_b = ""
        with session.lock:
            session.finished_at = time.time()
            session.status = SessionStatus.ERROR if session.error_message else SessionStatus.COMPLETED
            _sync(session)
        if session.router:
            session._stop_event.set()
            with _sessions_lock:
                if all(s.finished_at for s in session.router.sessions.values()):
                    session.router.close()


def control_detection(session, action):
    with session.lock:
        if action == "stop" and session.status in (SessionStatus.RUNNING, SessionStatus.PAUSED):
            session.status = SessionStatus.STOPPING
            session._stop_event.set()
            session._pause_event.set()
        elif action == "pause" and session.status == SessionStatus.RUNNING:
            session.status = SessionStatus.PAUSED
            session._pause_event.clear()
            _sync(session)
        elif action == "resume" and session.status == SessionStatus.PAUSED:
            session.status = SessionStatus.RUNNING
            session._pause_event.set()
        else:
            raise ValueError("当前会话状态不支持此操作")


def get_session(session_id: str) -> Optional[DetectionSession]:
    return _sessions.get(session_id)


def get_active_session() -> Optional[DetectionSession]:
    with _sessions_lock:
        return _sessions.get(_active_session_id)
