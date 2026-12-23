"""双目采集。文件使用媒体时钟，实时流使用同一台主机的单调时钟。"""
from contextlib import ExitStack
from dataclasses import dataclass
import math
from queue import Empty, Full, Queue
import threading
import time

import cv2


class VideoError(Exception):
    """可直接展示、不包含流地址的采集错误。"""


@dataclass
class Sample:
    index: int
    timestamp: float
    image: object


def split_stereo(image):
    width = image.shape[1]
    if width < 2 or width % 2:
        raise VideoError("左右拼接视频的总宽度必须是偶数")
    return image[:, :width // 2].copy(), image[:, width // 2:].copy()


def _open(source, kind, label):
    if kind == 'stream':
        cap = cv2.VideoCapture(source, cv2.CAP_FFMPEG, [
            cv2.CAP_PROP_OPEN_TIMEOUT_MSEC, 5000,
            cv2.CAP_PROP_READ_TIMEOUT_MSEC, 5000,
        ])
    else:
        cap = cv2.VideoCapture(int(source) if kind == 'camera' else source)
    if not cap.isOpened():
        cap.release()
        raise VideoError(f"{label}打开失败，请检查输入方式、设备占用或视频编码")
    return cap


def _capture(source, kind, label, output, done, origin):
    # 采集线程独占句柄，推理慢或暂停时仅保留最新帧。
    cap = None
    try:
        cap = _open(source, kind, label)
        index = 0
        while not done.is_set():
            ok, image = cap.read()
            if not ok:
                raise VideoError(f"{label}已断流，请检查连接后重新开始")
            index += 1
            frame = Sample(index, time.monotonic() - origin, image)
            try:
                output.put_nowait(frame)
            except Full:
                try:
                    output.get_nowait()
                except Empty:
                    pass
                output.put_nowait(frame)
    except Exception as exc:
        error = exc if isinstance(exc, VideoError) else VideoError(f"{label}采集失败")
        while not done.is_set():
            try:
                output.put(error, timeout=0.1)
                break
            except Full:
                continue
    finally:
        if cap is not None:
            cap.release()


def _live_pairs(session, sources, kind, interval):
    origin = time.monotonic()
    done = threading.Event()
    readers, buffers = [], []
    try:
        for source, label in sources:
            output = Queue(maxsize=1)
            thread = threading.Thread(target=_capture, daemon=True,
                                      args=(source, kind, label, output, done, origin))
            thread.start()
            readers.append(thread)
            buffers.append(output)
        last = 1 - interval
        pending = [None] * len(buffers)
        deadline = time.monotonic() + 12
        while not session._stop_event.is_set():
            if not session._pause_event.wait(0.1):
                pending = [None] * len(buffers)
                deadline = time.monotonic() + 12
                continue
            if time.monotonic() > deadline:
                raise VideoError("视频接收超时或左右帧持续不同步，请检查视频源")
            for i, output in enumerate(buffers):
                if pending[i] is None:
                    try:
                        item = output.get(timeout=0.1)
                    except Empty:
                        break
                    if isinstance(item, VideoError):
                        raise item
                    pending[i] = item
            if None in pending:
                continue
            a, b = pending[0], pending[-1]
            if abs(a.timestamp - b.timestamp) > 0.1:
                pending[0 if a.timestamp < b.timestamp else 1] = None
                session.skipped_pairs += 1
                continue
            pending = [None] * len(buffers)
            if a.index - last >= interval:
                last = a.index
                yield a, b
                deadline = time.monotonic() + 12
    finally:
        done.set()
        for thread in readers:
            thread.join(timeout=0.5)


def _file_pairs(session, sources, interval):
    with ExitStack() as stack:
        caps, rates, totals = [], [], []
        for source, label in sources:
            cap = _open(source, 'file', label)
            stack.callback(cap.release)
            caps.append(cap)
            rate = cap.get(cv2.CAP_PROP_FPS)
            if not math.isfinite(rate) or rate <= 0:
                raise VideoError(f"{label}帧率无效")
            rates.append(rate)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            totals.append(int(count) if math.isfinite(count) and count > 0 else 0)
        session.total_frames = min(totals)
        if abs(rates[0] - rates[-1]) > 0.01:
            raise VideoError("左右文件帧率不同，请使用帧率相同、起点对齐的双目视频")
        index = 0
        while session._pause_event.wait() and not session._stop_event.is_set():
            if not all(cap.grab() for cap in caps):
                if not index or index + 1 < session.total_frames:
                    raise VideoError("视频无法解码或提前结束")
                return
            index += 1
            if (index - 1) % interval:
                continue
            samples = []
            for cap, rate in zip(caps, rates):
                ok, image = cap.retrieve()
                if not ok:
                    raise VideoError("视频帧解码失败")
                samples.append(Sample(index, (index - 1) / rate, image))
            if abs(samples[0].timestamp - samples[-1].timestamp) > 0.1:
                raise VideoError("左右文件时间偏差超过 100 ms")
            yield samples[0], samples[-1]


def stereo_pairs(session):
    config = session.config_snapshot['detection']
    kind = config['input_source']
    interval = config['frame_interval']
    sbs = config['camera_mode'] == 'sbs'
    sources = [(session.source_a, '拼接视频' if sbs else '左目视频')]
    if not sbs:
        sources.append((session.source_b, '右目视频'))
    pairs = (session.router.pairs(session, interval) if session.router else
             _file_pairs(session, sources, interval) if kind == 'file'
             else _live_pairs(session, sources, kind, interval))
    try:
        for a, b in pairs:
            if session._stop_event.is_set():
                return
            if sbs:
                left, right = split_stereo(a.image)
                a, b = Sample(a.index, a.timestamp, left), Sample(a.index, a.timestamp, right)
            if a.image.shape != b.image.shape:
                raise VideoError("左右画面的分辨率必须一致")
            session.skew_ms = round(abs(a.timestamp - b.timestamp) * 1000, 1)
            yield a, b
    finally:
        pairs.close()


def make_web_preview(source, output):
    """浏览器不支持原编码时生成无声、低分辨率的 VP8 预览。检测始终读取原文件。"""
    cap = _open(source, 'file', '视频')
    writer = None
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0:
            raise VideoError("视频帧率无效")
        stride = max(1, math.ceil(fps / 15))
        idx = 0
        while cap.grab():
            idx += 1
            if (idx - 1) % stride:
                continue
            ok, frame = cap.retrieve()
            if not ok:
                raise VideoError("视频帧解码失败")
            if writer is None:
                h, w = frame.shape[:2]
                scale = min(1., 1280 / w, 480 / h)
                size = (max(4, int(w * scale) // 4 * 4), max(2, int(h * scale) // 2 * 2))
                writer = cv2.VideoWriter(output, cv2.VideoWriter_fourcc(*'VP80'), fps / stride, size)
                if not writer.isOpened():
                    raise VideoError("本机缺少 WebM 预览编码器")
            if frame.shape[1::-1] != size:
                frame = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            writer.write(frame)
        if not idx:
            raise VideoError("视频没有可解码的帧")
    finally:
        cap.release()
        if writer is not None:
            writer.release()
