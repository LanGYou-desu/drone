"""
数据桥接 — Data Bridge

将跟踪轨迹写入 data/ 目录，供 trajectory_reconstruction 模块加载。

平台 → 文件映射:
  visible  → visible.npz
  infrared → infrared.npz
  radar    → radar.npz
  self     → self.npz
"""

import json
import os
import shutil
import tempfile
import time
from contextlib import contextmanager
import numpy as np
from datetime import datetime
from typing import Optional

PLATFORM_FACT_MAP = {
    "visible":  "visible.npz",
    "infrared": "infrared.npz",
    "radar":    "radar.npz",
    "self":     "self.npz",
}

PLATFORM_NAMES = {
    "visible": "可见光", "infrared": "红外",
    "radar": "雷达", "self": "自选",
}

PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def backup_existing_fact(
    source_dir: str = "data/fact/",
    backup_dir: str = "data/backup/",
    label: str = "auto",
    filenames: Optional[list] = None,
    platform_id: str = "",
) -> Optional[str]:
    """
    备份 data/fact/ 中的指定文件到 data/backup/。

    未指定 filenames 则备份全部 .npz/.dat 文件。
    格式: data/backup/{YYYYmmdd_HHMMSS}_{label}/
    """
    # label 用中文平台名，如 "可见光"
    if platform_id and label == "auto":
        label = PLATFORM_NAMES.get(platform_id, platform_id)
    src = os.path.join(PROJECT_ROOT, source_dir)
    if not os.path.isdir(src):
        return None

    if filenames:
        dat_files = []
        for f in filenames:
            fp = os.path.join(src, f)
            if os.path.isfile(fp):
                dat_files.append(f)
            elif f.endswith('.npz'):
                # .npz 不存在时回退检查 .dat 旧格式
                alt = f[:-4] + '.dat'
                if os.path.isfile(os.path.join(src, alt)):
                    dat_files.append(alt)
    else:
        dat_files = [f for f in os.listdir(src) if f.endswith(('.npz', '.dat'))]
    if not dat_files:
        return None

    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    backup_path = os.path.join(PROJECT_ROOT, backup_dir, f"{timestamp}_{label}")
    fact_dst = os.path.join(backup_path, "fact")
    os.makedirs(fact_dst, exist_ok=True)

    # 复制轨迹文件
    for f in dat_files:
        shutil.copy2(os.path.join(src, f), os.path.join(fact_dst, f))

    # 写 manifest（与 trajectory_reconstruction 统一格式）
    # 从文件名推断平台名 + 统计点数
    methods = {}
    for f in dat_files:
        base = os.path.splitext(f)[0]  # "visible" (兼容 .npz 和 .dat)
        for pid, fname in PLATFORM_FACT_MAP.items():
            fname_base = os.path.splitext(fname)[0]
            if base == fname_base:
                cnt = 0
                fpath = os.path.join(src, f)
                try:
                    if f.endswith('.npz'):
                        cnt = len(np.load(fpath)['positions'])
                    else:
                        with open(fpath, 'r') as fh:
                            cnt = sum(1 for _ in fh)
                except Exception:
                    pass
                methods[pid] = {"name": PLATFORM_NAMES.get(pid, pid), "point_count": cnt}

    manifest = {
        "created": datetime.now().strftime("%Y-%m-%d %H:%M:%S"),
        "label": label,
        "methods": methods,
        "files": {
            "fact": dat_files,
            "predict": [],
            "memory": [os.path.basename(f) for f in dat_files],
        },
    }
    with open(os.path.join(backup_path, "manifest.json"), 'w', encoding='utf-8') as fh:
        json.dump(manifest, fh, ensure_ascii=False, indent=2)

    print(f"[data_bridge] 已备份到 {backup_path}")
    return backup_path


@contextmanager
def atomic_output(path):
    """在同一目录写临时文件，避免另一进程读到半份内容。"""
    folder = os.path.dirname(path)
    os.makedirs(folder, exist_ok=True)
    with tempfile.NamedTemporaryFile(dir=folder, delete=False) as fh:
        try:
            yield fh
            fh.close()
            for attempt in range(4):
                try:
                    os.replace(fh.name, path)
                    break
                except PermissionError:
                    if attempt == 3:
                        raise
                    time.sleep(0.02)
        finally:
            fh.close()
            if os.path.exists(fh.name):
                os.unlink(fh.name)


def publish_video(session):
    track = session.primary
    data = {
        "session_id": session.session_id, "platform_id": session.platform_id,
        "status": session.status.value, "updated": time.time(),
        "group_id": session.group_id or session.session_id,
        "track_id": track.track_id if track else None,
        "points": track.positions[-600:] if track else [],
        "timestamps": track.timestamps_3d[-600:] if track else [],
    }
    live_dir = os.path.join(PROJECT_ROOT, "data", "live")
    with atomic_output(os.path.join(live_dir, f"{session.platform_id}.json")) as fh:
        fh.write(json.dumps(data, allow_nan=False).encode())
    if not session.group_id:
        with atomic_output(os.path.join(live_dir, "latest.json")) as fh:
            fh.write(json.dumps(data, allow_nan=False).encode())
    session.synced_points = len(data["points"])


def select_live_sessions(sessions):
    """原子切换本批输入，按会话 ID 过滤残留快照。"""
    manifest = {s.platform_id: s.session_id for s in sessions}
    with atomic_output(os.path.join(PROJECT_ROOT, "data", "live", "active.json")) as fh:
        fh.write(json.dumps(manifest).encode())


def tracks_to_dat(
    tracks: list,
    platform_id: str = "visible",
    output_dir: str = "data/fact/",
    auto_backup: bool = True,
) -> list[str]:
    """只写入一条有真实双目定位结果的轨迹。"""
    track = max(tracks, key=lambda t: len(t.positions), default=None)
    if not track or not track.positions:
        raise ValueError("没有双目定位点，无法保存")
    points = np.asarray(track.positions, dtype=float)
    times = np.asarray(track.timestamps_3d, dtype=float)
    if (points.shape != (len(times), 3) or not np.isfinite(points).all()
            or not np.isfinite(times).all() or np.any(np.diff(times) <= 0)):
        raise ValueError("三维坐标或时间戳异常")
    out = os.path.join(PROJECT_ROOT, output_dir)
    filename = PLATFORM_FACT_MAP[platform_id]
    if auto_backup:
        backup_existing_fact(source_dir=output_dir, filenames=[filename], platform_id=platform_id)
    fpath = os.path.join(out, filename)
    with atomic_output(fpath) as fh:
        np.savez(fh, positions=points, timestamps=times)

    # 清理对应的旧 .dat 文件，避免格式迁移后数据重复
    dat_file = os.path.join(out, filename[:-4] + '.dat')
    if os.path.isfile(dat_file):
        os.remove(dat_file)
        print(f"[data_bridge] 已清理旧格式文件 {dat_file}")

    return [fpath]


def list_detect_files(data_dir: str = "data/fact/") -> list[dict]:
    """列出 data/fact/ 中的所有轨迹文件"""
    d = os.path.join(PROJECT_ROOT, data_dir)
    if not os.path.isdir(d):
        return []

    files = []
    for fname in sorted(os.listdir(d)):
        if not fname.endswith(('.npz', '.dat')):
            continue
        fpath = os.path.join(d, fname)
        try:
            if fname.endswith('.npz'):
                data = np.load(fpath)
                point_count = len(data['positions'])
            else:
                with open(fpath, 'r') as fh:
                    point_count = sum(1 for _ in fh)
        except Exception:
            point_count = 0

        files.append({
            "name": fname,
            "path": f"data/fact/{fname}",
            "point_count": point_count,
            "size_kb": round(os.path.getsize(fpath) / 1024, 1),
            "modified": datetime.fromtimestamp(os.path.getmtime(fpath)).isoformat(),
        })

    return files


def notify_reconstruction():
    """通知重建模块刷新数据"""
    try:
        import requests
        requests.post('http://127.0.0.1:5000/api/refresh_data', json={'keep_self': True}, timeout=2)
    except Exception:
        pass  # 重建模块未运行，静默忽略
