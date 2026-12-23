"""请求级视频数据源，复用总览、分析与预测的原有平台和综合轨迹。"""
import hashlib
import json
import time

from flask import g, request

import video_records
from trajectory_reconstruction.core.state import detection_methods
from trajectory_reconstruction.services.data_service import synthesize_trajectory


def _latest():
    try:
        snapshot = json.loads((video_records.ROOT / 'live/latest.json').read_bytes())
    except FileNotFoundError:
        return dict(status='waiting', platform_id='visible', points=[], timestamps=[])
    if snapshot['status'] == 'running' and time.time() - snapshot['updated'] > 15:
        snapshot['status'] = 'stale'
    return snapshot


def _latest_many():
    folder = video_records.ROOT / 'live'
    try:
        manifest = json.loads((folder / 'active.json').read_bytes())
    except FileNotFoundError:
        return [_latest()]
    snapshots = []
    for pid in ('visible', 'infrared', 'radar', 'self'):
        if pid not in manifest:
            continue
        try:
            data = json.loads((folder / f'{pid}.json').read_bytes())
        except FileNotFoundError:
            data = {}
        if data.get('session_id') != manifest[pid]:
            data = dict(status='waiting', session_id=manifest[pid], platform_id=pid,
                        points=[], timestamps=[])
        if data['status'] == 'running' and time.time() - data.get('updated', 0) > 15:
            data['status'] = 'stale'
        snapshots.append(data)
    return snapshots


def bind_video():
    """只切换读取轨迹的请求，平台数据维护和配置接口仍操作原始平台。"""
    if (request.endpoint not in ('main.dashboard', 'main.predict_page', 'main.ai_page',
                                 'main.data_page', 'api.synthesize', 'api.video_trajectory')
            and request.blueprint not in ('analysis', 'sensors', 'predict')):
        return
    source = request.cookies.get('trajectory_source', 'platform')
    if source == 'platform':
        return
    try:
        if source == 'video':
            items = _latest_many()
        elif source.startswith('record-'):
            items = [video_records.read_record(source[7:])]
        else:
            return
    except (ValueError, OSError, KeyError):
        items = [dict(status='unavailable', platform_id='visible', points=[], timestamps=[])]
    if not items:
        items = [_latest()]
    statuses = [item.get('status', 'waiting') for item in items]
    statuses.sort(key=lambda status: status not in ('paused', 'error', 'stale'))
    meta = {'status': 'running' if 'running' in statuses else statuses[0],
            'session_id': ','.join(str(item.get('session_id', '')) for item in items),
            'track_id': None, 'platform_id': 'group',
            'updated': max(item.get('updated', 0) for item in items)}
    meta['source'] = source
    meta['sessions'] = [dict(session_id=item.get('session_id'), platform_id=item['platform_id'],
                              status=item['status'], count=len(item['points']),
                              track_id=item.get('track_id')) for item in items]
    # 预测文件按本次轨迹版本独立保存，旧预测不会拼接到新的观测或平台数据上。
    version = [(source, item.get('platform_id'), item.get('session_id'), item.get('track_id'),
                len(item.get('points', [])), item.get('timestamps', [])[-1:]) for item in items]
    g.video_key = hashlib.sha256(json.dumps(version).encode()).hexdigest()[:24]
    meta['revision'] = g.video_key
    g.video = meta
    g.video_methods = {}
    for item in items:
        pid = item['platform_id']
        base = detection_methods.get(pid, {})
        g.video_methods[pid] = dict(name=base.get('name', pid), color=base.get('color', '#ff9500'),
                                    points=item.get('points', []), timestamps=item.get('timestamps', []),
                                    weight=1.0, visible=True, enabled=True)
    synthetic = detection_methods.get('synthetic', {})
    g.video_methods['synthetic'] = dict(name=synthetic.get('name', '综合'),
                                        color=synthetic.get('color', '#4fc3f7'),
                                        points=[], timestamps=[], enabled=True, visible=True)
    if request.endpoint == 'api.video_trajectory' and request.args.get('revision') == g.video_key:
        return
    if sum(len(item.get('points', [])) for item in items) >= 2 and request.endpoint != 'api.synthesize':
        synthesize_trajectory()
    for mid, method in g.video_methods.items():
        method['visible'] = request.cookies.get('video_hide_' + mid) != '1'
