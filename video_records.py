"""识别与重构共用的会话记录。实时预览可裁剪，归档保留全部双目点。"""
from contextlib import closing
from datetime import datetime
from itertools import groupby
import os
from pathlib import Path
import re
import sqlite3
import tempfile

import numpy as np

ROOT = Path(__file__).resolve().parent / 'data'
RECORD_NAME = re.compile(r'[0-9]{8}_[0-9]{12}_[a-f0-9]{8}_(visible|infrared|self|radar)_([0-9]+)')


def start_record(session):
    folder = ROOT / 'live'
    folder.mkdir(parents=True, exist_ok=True)
    db = sqlite3.connect(folder / f'{session.session_id}.sqlite')
    db.execute('PRAGMA journal_mode=WAL')
    db.execute('PRAGMA synchronous=NORMAL')
    with db:
        db.execute('CREATE TABLE IF NOT EXISTS run (sid TEXT, platform TEXT)')
        db.execute('CREATE TABLE IF NOT EXISTS points (track INTEGER, t REAL, x REAL, y REAL, z REAL)')
        db.execute('DELETE FROM run')
        db.execute('DELETE FROM points')
        db.execute('INSERT INTO run VALUES (?,?)', (session.session_id, session.platform_id))
    return db


def append_points(db, rows):
    if rows:
        with db:
            db.executemany('INSERT INTO points VALUES (?,?,?,?,?)', rows)


def archive_session(sid):
    """事务内读取同一时刻的所有目标。每个目标独立成文件，重复保存不覆盖。"""
    if not isinstance(sid, str) or not re.fullmatch('[a-f0-9]{8}', sid):
        raise ValueError('会话编号无效')
    path = ROOT / 'live' / f'{sid}.sqlite'
    if not path.exists():
        raise ValueError('暂无可保存的视频会话')
    with closing(sqlite3.connect(path)) as db:
        db.execute('BEGIN')
        run = db.execute('SELECT sid, platform FROM run').fetchone()
        if not run or run[0] != sid:
            raise ValueError('检测会话已切换，请刷新后重试')
        rows = db.execute('SELECT track,t,x,y,z FROM points ORDER BY track,t')
        folder = ROOT / 'recordings'
        folder.mkdir(exist_ok=True)
        stamp = datetime.now().strftime('%Y%m%d_%H%M%S%f')
        files, total = [], 0
        for tid, group in groupby(rows, key=lambda r: r[0]):
            samples = np.asarray(list(group), dtype=float)
            name = f'{stamp}_{sid}_{run[1]}_{tid}'
            with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fh:
                np.savez_compressed(fh, timestamps=samples[:, 1], positions=samples[:, 2:],
                                    platform=run[1], session_id=sid, track_id=tid)
            os.replace(fh.name, folder / (name + '.npz'))
            files.append(name)
            total += len(samples)
    if not files:
        raise ValueError('尚无双目定位点，无法保存')
    return dict(success=True, records=files, count=total)


def recordings():
    for path in sorted((ROOT / 'recordings').glob('*.npz'), reverse=True):
        match = RECORD_NAME.fullmatch(path.stem)
        if match:
            stamp = datetime.strptime(path.stem[:15], '%Y%m%d_%H%M%S')
            yield dict(name=path.stem, time=stamp.strftime('%Y-%m-%d %H:%M:%S'),
                       platform=match[1], track=match[2], session=path.stem[22:30])


def read_record(name):
    match = RECORD_NAME.fullmatch(name)
    if not match:
        raise ValueError('记录名称无效')
    with np.load(ROOT / 'recordings' / (name + '.npz'), allow_pickle=False) as arr:
        return dict(points=arr['positions'].tolist(), timestamps=arr['timestamps'].tolist(),
                    session_id=str(arr['session_id']), track_id=int(match[2]),
                    platform_id=match[1], status='saved')


def archive_response():
    from flask import request, jsonify
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(archive_session(data.get('session_id')))
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    except (OSError, sqlite3.Error):
        return jsonify(success=False, error='保存失败，请检查磁盘空间和写入权限'), 500
