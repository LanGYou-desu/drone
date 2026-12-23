"""双目流组在本机运行的协议、会话隔离和归档回归测试。"""
import io
import json
from pathlib import Path
from queue import Queue
import tempfile
import threading
import time
from types import SimpleNamespace
import unittest
from unittest.mock import patch

import cv2
import numpy as np

import video_records
from trajectory_recognition.app import create_app
from trajectory_recognition.detection.engine import Detection
from trajectory_recognition.detection.stream_router import StreamRouter, parts
from trajectory_recognition.detection.video_input import Sample, VideoError, split_stereo, stereo_pairs
from trajectory_recognition.services import detection_service as service, data_bridge
from trajectory_recognition.views.api_detection import _group_profiles
from trajectory_reconstruction.services.video_service import _latest_many


def part(value, platform=None, eye='left', seq=1, timestamp=1000):
    jpeg = cv2.imencode('.jpg', np.full((32, 80, 3), value, dtype=np.uint8))[1].tobytes()
    head = f'--frame\r\nContent-Type: image/jpeg\r\nContent-Length: {len(jpeg)}\r\n'
    if platform:
        head += (f'X-Platform-Id: {platform}\r\nX-Camera-Id: {eye}\r\n'
                 f'X-Frame-Seq: {seq}\r\nX-Timestamp-Us: {timestamp}\r\n')
    return (head + '\r\n').encode() + jpeg + b'\r\n'


def response(payload):
    return SimpleNamespace(headers={'Content-Type': 'multipart/x-mixed-replace; boundary=frame'},
                           raw=io.BytesIO(payload + b'--frame--\r\n'))


def router_for(config, mode='auto'):
    router = StreamRouter(_group_profiles(config, mode), mode)
    for pid in config:
        s = service.DetectionSession(platform_id=pid, _pause_event=threading.Event(),
                                     _stop_event=threading.Event())
        s._pause_event.set()
        router.sessions[pid] = s
        router.buffers[pid] = Queue(12)
    return router


class StreamTests(unittest.TestCase):
    def test_missing_last_position_does_not_corrupt_overview(self):
        from trajectory_reconstruction.core.reconstruction import reconstruct
        result = reconstruct([0., 1., 2.], [[0., 0., 0.], [1., 2., 3.], [np.nan] * 3],
                             [1., 1., np.nan]).to_dict()
        self.assertEqual(result['points'][-1], [None] * 3)
        json.dumps(result, allow_nan=False)
        points = np.zeros((15, 3))
        points[-1] = 200.
        outlier = reconstruct(np.arange(15), points, np.ones(15)).to_dict()
        self.assertTrue(outlier['outliers'][-1])
        json.dumps(outlier, allow_nan=False)

    def test_dual_files_and_sbs_use_the_same_media_clock(self):
        with tempfile.TemporaryDirectory() as tmp:
            def clip(name, colors, fps=10):
                path = str(Path(tmp) / (name + '.avi'))
                writer = cv2.VideoWriter(path, cv2.VideoWriter_fourcc(*'MJPG'), fps, (64 * len(colors), 48))
                self.assertTrue(writer.isOpened())
                try:
                    for i in range(6):
                        writer.write(np.hstack([np.full((48, 64, 3), c + i, np.uint8) for c in colors]))
                finally:
                    writer.release()
                return path

            def decode(a, b=None):
                cfg = dict(input_source='file', camera_mode='stereo' if b else 'sbs', frame_interval=2)
                s = service.DetectionSession(source_a=a, source_b=b, config_snapshot={'detection': cfg},
                                             _pause_event=threading.Event(), _stop_event=threading.Event())
                s._pause_event.set()
                return list(stereo_pairs(s))

            left, right = clip('left', [20]), clip('right', [80])
            for frames in (decode(left, right), decode(clip('sbs', [20, 80]))):
                self.assertEqual([a.timestamp for a, _ in frames], [0, .2, .4])
                for a, b in frames:
                    self.assertEqual(a.timestamp, b.timestamp)
                    self.assertEqual(a.image.shape, (48, 64, 3))
                    self.assertAlmostEqual(b.image.mean() - a.image.mean(), 60, delta=2)
            with self.assertRaises(VideoError):
                decode(left, clip('bad', [80], fps=15))

    def test_mixed_devices_and_tagged_streams(self):
        devices = ['1' * 32, '2' * 32]
        config = {'infrared': dict(input_source='camera', device_a=devices[0], device_b=devices[1]),
                  'visible': dict(source_a='http://board/mux')}
        router = router_for(config, 'field')
        self.assertEqual(len(router.routes), 3)

        class FakeCamera:
            def __init__(self, value):
                self.value = value
                self.released = False

            def read(self):
                time.sleep(.01)
                return True, np.full((48, 64, 3), self.value, np.uint8)

            def release(self):
                self.released = True

        cams = dict(zip(devices, [FakeCamera(15), FakeCamera(45)]))
        feed = response(part(50, 'visible', 'left') + part(60, 'visible', 'right'))
        with patch('trajectory_recognition.detection.cameras.open_camera', side_effect=cams.get), \
                patch('trajectory_recognition.detection.stream_router.requests.get') as get:
            get.return_value.__enter__.return_value = feed
            feed.raise_for_status = lambda: None
            router.start(router.sessions.values())
            try:
                for sid, values in [('visible', (50, 60)), ('infrared', (15, 45))]:
                    a, b = next(router.pairs(router.sessions[sid], 1))
                    self.assertEqual((a.image.mean(), b.image.mean()), values)
                self.assertEqual(router.sessions['infrared'].routing_mode, 'camera')
                self.assertEqual(router.sessions['visible'].routing_mode, 'field')
            finally:
                router.close()
            self.assertTrue(all(c.released for c in cams.values()))

    def test_usb_binding_validation_and_disconnect(self):
        usb = dict(input_source='camera', device_a='a' * 32)
        for invalid in [usb, dict(usb, device_b='a' * 32), dict(usb, device_b='not-a-device')]:
            with self.assertRaises(ValueError):
                _group_profiles({'visible': invalid}, 'auto')
        sbs = dict(usb, camera_mode='sbs')
        with self.assertRaises(ValueError):
            _group_profiles({'visible': sbs, 'infrared': sbs}, 'auto')
        router = router_for({'visible': sbs, 'infrared': dict(source_a='http://host/mux')})
        with patch('trajectory_recognition.detection.cameras.devices', return_value={}):
            key = 'usb:' + usb['device_a']
            router._read(key, router.routes[key])
        self.assertIn('未连接', str(router.sessions['visible'].stream_error))
        self.assertFalse(router.sessions['infrared'].stream_error)

    def test_endpoint_and_grayscale_sbs(self):
        router = router_for({'visible': {'source_a': 'http://v/l', 'source_b': 'http://v/r'},
                             'infrared': {'source_a': 'http://ir/both', 'camera_mode': 'sbs'}})
        for entries, color in zip(router.routes.values(), (40, 80, 120)):
            router._mjpeg(response(part(color)), entries, False)
        a, b = next(router.pairs(router.sessions['visible'], 1))
        self.assertEqual((a.image.mean(), b.image.mean()), (40, 80))
        self.assertEqual(router.sessions['visible'].routing_mode, 'endpoint')
        a, _ = next(router.pairs(router.sessions['infrared'], 1))
        self.assertEqual(split_stereo(a.image)[0].shape, (32, 40, 3))
        with self.assertRaises(VideoError):
            split_stereo(a.image[:, :-1])

    def test_shared_connection_routes_without_cross_pairing(self):
        router = router_for({pid: {'source_a': 'http://board/mux'} for pid in ['visible', 'infrared']})
        self.assertEqual(len(router.routes), 1)
        frames = [part(1), part(3, 'alien'), part(4, 'visible', 'bogus'),
                  part(10, 'visible', 'left', 2), part(20, 'infrared', 'left', 2),
                  part(30, 'visible', 'right', 1), part(40, 'infrared', 'right', 2),
                  part(50, 'visible', 'right', 2)]
        router._mjpeg(response(b''.join(frames)), router.routes['http://board/mux'], True)
        for pid, expected in [('infrared', (20, 40)), ('visible', (10, 50))]:
            session = router.sessions[pid]
            a, b = next(router.pairs(session, 1))
            self.assertEqual((a.index, b.index), (2, 2))
            self.assertEqual((a.image.mean(), b.image.mean()), expected)
            self.assertGreaterEqual(session.rejected, 2)
            self.assertEqual(session.routing_mode, 'field')

    def test_time_and_order_filter(self):
        router = router_for({'visible': {'source_a': 'http://x/stream'}})
        session = router.sessions['visible']
        for seq, t, skew in [(0, 0, .12), (1, 1, .01), (1, 1.1, 0), (2, .95, 0), (3, 2, 0)]:
            for eye, ts in [('left', t), ('right', t + skew)]:
                router._put('visible', (eye, Sample(seq, ts, None), True))
        pairs = router.pairs(session, 1)
        self.assertEqual([next(pairs)[0].index, next(pairs)[0].index], [1, 3])
        self.assertEqual(session.skipped_pairs, 3)
        session.stream_error = VideoError('断流')
        with self.assertRaises(VideoError):
            next(pairs)

    def test_invalid_configuration_and_payload(self):
        for config, mode in [
            ({'visible': {'source_a': 'rtsp://x/mux'}}, 'auto'),
            ({'visible': {'source_a': 'http://x/l', 'source_b': 'http://x/l'}}, 'endpoint'),
            ({pid: {'source_a': 'http://x/mux', 'platform_value': 'same'}
              for pid in ['visible', 'infrared']}, 'auto'),
            ({'visible': {'camera_mode': 'mono', 'source_a': 'http://x/mux'}}, 'auto'),
        ]:
            with self.assertRaises(ValueError):
                _group_profiles(config, mode)
        with self.assertRaises(VideoError):
            list(parts(response(b'--frame\r\nContent-Length: 999999999\r\n\r\n')))

    def test_session_archives_are_complete_and_independent(self):
        with tempfile.TemporaryDirectory() as tmp, patch.object(video_records, 'ROOT', Path(tmp)):
            for sid, pid in [('abcd1234', 'visible'), ('1234abcd', 'infrared')]:
                db = video_records.start_record(SimpleNamespace(session_id=sid, platform_id=pid))
                video_records.append_points(db, [(0, i, 0, 1, 2) for i in range(701)] + [(1, 1, 1, 2, 3)])
                db.close()
            for sid in ('abcd1234', '1234abcd'):
                files = video_records.archive_session(sid)['records']
                self.assertEqual(len(files), 2)
                self.assertEqual(len(video_records.read_record(files[0])['points']), 701)
                self.assertEqual(video_records.read_record(files[1])['session_id'], sid)
            with self.assertRaises(ValueError):
                video_records.archive_session('../bad')

    def test_group_lifecycle_and_snapshot_isolation(self):
        cfg = dict(detection=dict(input_source='stream', frame_interval=1, confidence_threshold=.3,
                                  model='models/yolo/detect.pt'), platforms={})
        client = create_app().test_client()
        def emit(router, url, entries):
            index = 0
            while not router.closed.wait(.03):
                index += 1
                for p, eye in entries:
                    # Independent cameras with a fixed horizontal disparity.
                    data = np.full((64, 80, 3), int(eye == 'left'), dtype=np.uint8)
                    router._put(p['platform_id'], (eye, Sample(index, index * .03, data), False))

        def detect(image):
            x = int(image[0, 0, 0]) * 5 + 30
            return [Detection([x, 20, x + 12, 32], .9, 0, 'drone')]

        with tempfile.TemporaryDirectory() as tmp, \
                patch.object(video_records, 'ROOT', Path(tmp) / 'data'), \
                patch.object(data_bridge, 'PROJECT_ROOT', tmp), \
                patch.object(service, '_sessions', {}), patch.object(service, '_groups', {}), \
                patch.object(service, '_active_session_id', None), \
                patch.object(service, '_load_config', return_value=cfg), \
                patch('trajectory_recognition.views.api_detection._load_config', return_value=cfg), \
                patch.object(StreamRouter, '_read', emit), \
                patch('trajectory_recognition.detection.engine.YOLODetector') as detector:
            detector.return_value.detect.side_effect = detect
            live = video_records.ROOT / 'live'
            live.mkdir(parents=True)
            (live / 'radar.json').write_text('{}')
            profiles = {pid: dict(source_a=f'rtsp://host/{pid}/l', source_b=f'rtsp://host/{pid}/r')
                        for pid in ('visible', 'infrared')}
            base = '/api/detection/group/'
            result = client.post(base + 'start', json={'profiles': profiles})
            self.assertEqual(result.status_code, 200)
            g = service.get_group()
            params = dict(group_id=g['group_id'])
            sessions = list(g['sessions'].values())
            try:
                self.assertEqual(client.post(base+'start', json={'profiles':profiles}).status_code, 409)
                for _ in range(100):
                    if all(s.points_3d > 2 for s in sessions):
                        break
                    time.sleep(.03)
                self.assertTrue(all(s.points_3d > 2 for s in sessions))
                service.control_detection(sessions[0], 'pause')
                self.assertEqual(sessions[1].status, 'running')
                self.assertEqual(client.post(base+'pause', json=params).json['group']['status'], 'paused')
                items = _latest_many()
                self.assertEqual({i['platform_id'] for i in items}, set(profiles))
                self.assertNotIn('rtsp://', json.dumps(client.get(base+'status').json))
                self.assertEqual(client.post(base+'resume', json=params).json['group']['status'], 'running')
                for s in sessions:
                    self.assertTrue(client.post('/api/detection/archive',json={'session_id':s.session_id}).json['success'])
                client.post(base+'pause',json=params)
            finally:
                client.post(base+'stop',json=params)
                for s in sessions:
                    s._thread.join(2)
                    self.assertFalse(s._thread.is_alive())
                    self.assertEqual(s.status, 'completed')
