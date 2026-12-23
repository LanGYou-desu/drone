"""按采集后端枚举摄像设备，不打开摄像头，不读取视频帧。"""
from hashlib import sha256
import sys
from threading import Lock

import cv2

from .video_input import VideoError


_scan_lock = Lock()


def devices():
    try:
        from cv2_enumerate_cameras import enumerate_cameras
    except ImportError as exc:
        raise VideoError('缺少 cv2-enumerate-cameras，无法扫描本机摄像头') from exc
    backend = {'win32': cv2.CAP_DSHOW, 'darwin': cv2.CAP_AVFOUNDATION,
               'linux': cv2.CAP_V4L2}.get(sys.platform)
    if backend is None:
        raise VideoError('当前系统不支持摄像头枚举')
    try:
        with _scan_lock:
            cameras = list(enumerate_cameras(backend))
    except Exception as exc:
        raise VideoError('无法枚举摄像头，请检查系统设备和驱动') from exc
    result = {}
    for camera in cameras:
        # 不暴露硬件路径。无路径的虚拟设备只能按名称和当前序号识别。
        identity = camera.path or f'{camera.name}@{camera.index}'
        key = sha256(f'{backend}:{identity}'.encode()).hexdigest()[:32]
        result[key] = dict(id=key, name=camera.name or '摄像头', index=int(camera.index),
                           backend=backend, has_path=bool(camera.path))
    return result


def open_camera(device_id):
    info = devices().get(device_id)
    if not info:
        raise VideoError('摄像头未连接或设备标识已变化，请在流组设置中重新选择')
    cap = cv2.VideoCapture(info['index'], info['backend'])
    if not cap.isOpened():
        cap.release()
        raise VideoError('摄像头打开失败，请检查权限或设备占用')
    return cap
