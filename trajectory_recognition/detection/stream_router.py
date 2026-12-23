"""按端点或 HTTP MJPEG 每帧头分流。所有检测器使用同一组时钟。"""
from collections import defaultdict
from email.message import Message
from queue import Empty, Full, Queue
import re
import threading
import time

import cv2
import numpy as np
import requests

from .video_input import Sample, VideoError, _open


class UntaggedStream(Exception):
    '普通无长度帧的 MJPEG 交给 OpenCV 解码。'


def field_key(key):
    return key.lower().replace('-', '_').removeprefix('x_')


def validate_routes(profiles, routing):
    """配置归一化后，一条共享流只能按字段路由。"""
    routes = defaultdict(list)
    for p in profiles:
        a, b = p['source_a'], p['source_b']
        p['field_name'] = field_key(p.get('field_name') or 'platform_id')
        if p['camera_mode'] == 'sbs':
            routes[a].append((p, 'sbs'))
        elif b:
            if a == b and p.get('input_source') == 'camera':
                raise ValueError('左右目不能绑定同一个摄像头，拼接设备请选左右拼接')
            if a == b:
                raise ValueError('双目复用流只需填写第一个地址，独立左右地址必须不同')
            routes[a].append((p, 'left'))
            routes[b].append((p, 'right'))
        else:
            routes[a].append((p, None))
    for url, entries in routes.items():
        if url.startswith('usb:'):
            if len(entries) > 1:
                raise ValueError('同一摄像头不能绑定到多个平台')
            continue
        required = len(entries) > 1 or entries[0][1] is None or routing == 'field'
        if required:
            if routing == 'endpoint' or not url.lower().startswith(('http://', 'https://')):
                raise ValueError('复用流需使用带逐帧字段的 HTTP(S) MJPEG，独立双目请填写两个地址')
            if len({p['field_name'] for p, _ in entries}) != 1:
                raise ValueError('共享地址的平台字段名必须一致')
            if len({p['field_value'] for p, _ in entries}) != len(entries):
                raise ValueError('共享地址的平台标识值不能重复')
    return routes


def parts(response, fallback_key=None):
    """有界读取 multipart，每个分片需包含 Content-Length。"""
    content = Message()
    content['Content-Type'] = response.headers.get('Content-Type', '')
    boundary = content.get_boundary()
    if not boundary:
        raise VideoError('复用流缺少 MJPEG 分隔符')
    marker = b'--' + boundary.encode('ascii')
    raw = response.raw
    first = True
    while True:
        line = raw.readline(512)
        if not line or line.strip() == marker + b'--':
            return
        if not line.strip():
            continue
        if line.strip() != marker:
            raise VideoError('MJPEG 帧分隔符无效')
        headers = {}
        for _ in range(32):
            line = raw.readline(1024)
            if line in (b'\r\n', b'\n'):
                break
            k, sep, v = line.decode('ascii').strip().partition(':')
            k = field_key(k)
            if not sep or k in headers:
                raise VideoError('MJPEG 帧头无效或重复')
            headers[k] = v.strip()
        else:
            raise VideoError('MJPEG 帧头过长')
        if (first and fallback_key and fallback_key not in headers and 'platform_id' not in headers
                and 'content_length' not in headers):
            raise UntaggedStream()
        first = False
        size = int(headers.get('content_length', '0'))
        if not 0 < size <= 8 * 1024 * 1024:
            raise VideoError('每帧需携带 Content-Length，最大 8 MiB')
        jpeg = raw.read(size)
        if len(jpeg) != size:
            raise VideoError('MJPEG 帧不完整')
        yield headers, jpeg


class StreamRouter:
    """每个 URL 只开一次，按平台独立缓存，慢推理不会阻塞采集。"""
    def __init__(self, profiles, routing):
        self.routes = validate_routes(profiles, routing)
        self.routing = routing
        self.origin = time.monotonic()
        self.device_origin = None
        self.detected = {}
        self.lock = threading.Lock()
        self.sessions = {}
        self.buffers = {}
        self.threads = []
        self.closed = threading.Event()

    def start(self, sessions):
        self.sessions = {s.platform_id: s for s in sessions}
        for pid in self.sessions:
            self.buffers[pid] = Queue(maxsize=12)
        for url, entries in self.routes.items():
            thread = threading.Thread(target=self._read, args=(url, entries), daemon=True)
            self.threads.append(thread)
            thread.start()

    def close(self):
        self.closed.set()
        for t in self.threads:
            t.join(timeout=0.25)

    def _put(self, pid, value):
        q = self.buffers[pid]
        if q.full():
            try:
                q.get_nowait()
                self.sessions[pid].skipped_pairs += 1
            except Empty:
                pass
        try:
            q.put_nowait(value)
        except Full:
            self.sessions[pid].skipped_pairs += 1

    def _select(self, pid, mode):
        with self.lock:
            if self.detected.setdefault(pid, mode) != mode:
                raise VideoError('左右目字段格式不一致，请统一发送帧头或使用固定地址')
            self.sessions[pid].routing_mode = mode

    def _read(self, url, entries):
        required = len(entries) > 1 or entries[0][1] is None or self.routing == 'field'
        error = VideoError('视频连接中断，请检查地址和编码')
        try:
            if self.routing != 'endpoint' and url.lower().startswith(('http://', 'https://')):
                with requests.get(url, stream=True, timeout=(5, 5)) as response:
                    response.raise_for_status()
                    if 'multipart/' in response.headers.get('Content-Type', '').lower():
                        try:
                            self._mjpeg(response, entries, required)
                            return
                        except UntaggedStream:
                            pass
                    if required:
                        raise VideoError('共享地址需返回带字段的 multipart MJPEG')
            profile, camera = entries[0]
            pid = profile['platform_id']
            if url.startswith('usb:'):
                from .cameras import open_camera
                self._select(pid, 'camera')
                cap = open_camera(url[4:])
                error = VideoError('摄像头已断开，请检查设备后重新启动')
            else:
                self._select(pid, 'endpoint')
                cap = _open(url, 'stream', '视频流')
            try:
                index = 0
                while not self.closed.is_set() and not self.sessions[pid]._stop_event.is_set():
                    ok, image = cap.read()
                    if not ok:
                        break
                    index += 1
                    self._put(pid, (camera, Sample(index, time.monotonic() - self.origin, image), False))
            finally:
                cap.release()
        except VideoError as exc:
            error = exc
        except Exception:
            error = VideoError('无法读取视频，请检查连接、编码和逐帧字段')
        finally:
            if not self.closed.is_set():
                for p, _ in entries:
                    self.sessions[p['platform_id']].stream_error = error

    def _mjpeg(self, response, entries, required):
        key = entries[0][0]['field_name']
        table = {p['field_value']: (p, camera) for p, camera in entries}
        tagged = True if required else None
        for index, (h, jpeg) in enumerate(parts(response, None if required else key), 1):
            if self.closed.is_set():
                break
            if tagged is None:
                tagged = key in h or 'platform_id' in h
            if tagged:
                target = table.get(h.get(key))
                if not target:
                    for p, _ in entries:
                        self.sessions[p['platform_id']].rejected += 1
                    continue
                p, expected = target
            else:
                p, expected = entries[0]
                if key in h or 'platform_id' in h:
                    raise VideoError('流中途出现平台字段，请重新启动流组')
            pid = p['platform_id']
            session = self.sessions[pid]
            if session._stop_event.is_set():
                continue
            self._select(pid, 'field' if tagged else 'endpoint')
            if tagged:
                camera = h.get('camera_id', '').lower()
                allowed = ('sbs',) if p['camera_mode'] == 'sbs' else ('left', 'right')
                if (camera not in allowed or (expected and camera != expected)
                        or not all(re.fullmatch(r'[0-9]{1,18}', h.get(k, ''))
                                   for k in ('frame_seq', 'timestamp_us'))):
                    session.rejected += 1
                    continue
                seq, stamp = int(h['frame_seq']), int(h['timestamp_us'])
                with self.lock:
                    if self.device_origin is None:
                        self.device_origin = stamp, time.monotonic() - self.origin
                    ts = (stamp - self.device_origin[0]) / 1e6 + self.device_origin[1]
            else:
                camera, seq, ts = expected, index, time.monotonic() - self.origin
            image = cv2.imdecode(np.frombuffer(jpeg, dtype=np.uint8), cv2.IMREAD_COLOR)
            if image is None:
                session.rejected += 1
                continue
            self._put(pid, (camera, Sample(seq, ts, image), tagged))

    def pairs(self, session, interval):
        pending = {}
        q = self.buffers[session.platform_id]
        accepted = 0
        last_ts = last_seq = None
        deadline = time.monotonic() + 12
        paused = False
        while not session._stop_event.is_set():
            if not session._pause_event.wait(0.1):
                paused = True
                continue
            if paused:
                pending.clear()
                for _ in range(q.qsize()):
                    try:
                        q.get_nowait()
                    except Empty:
                        break
                deadline = time.monotonic() + 12
                paused = False
            if time.monotonic() > deadline:
                raise VideoError('未收到有效双目帧，请检查平台标识、帧号与时间戳')
            try:
                eye, sample, tagged = q.get(timeout=0.1)
            except Empty:
                if session.stream_error:
                    raise session.stream_error
                continue
            if session._stop_event.is_set() or not session._pause_event.is_set():
                continue
            if eye == 'sbs':
                a = b = sample
            else:
                if session.stream_error and not tagged:
                    raise session.stream_error
                key = sample.index if tagged else None
                pair = pending.setdefault(key, {})
                if eye in pair:
                    session.skipped_pairs += 1
                pair[eye] = sample
                if len(pending) > 8:
                    del pending[next(iter(pending))]
                    session.skipped_pairs += 1
                if len(pair) < 2:
                    continue
                a, b = pair['left'], pair['right']
                if abs(a.timestamp - b.timestamp) > 0.1:
                    session.skipped_pairs += 1
                    del pair['left' if a.timestamp < b.timestamp else 'right']
                    continue
                del pending[key]
            if last_ts is not None and (a.timestamp <= last_ts or (tagged and a.index <= last_seq)):
                session.skipped_pairs += 1
                continue
            last_ts, last_seq = a.timestamp, a.index
            accepted += 1
            if (accepted - 1) % interval == 0:
                yield a, b
                deadline = time.monotonic() + 12
