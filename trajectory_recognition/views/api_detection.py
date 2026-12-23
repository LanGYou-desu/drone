"""
检测 API — Detection API

双目无人机检测的 HTTP 端点实现。
"""

import json
import os
import math
import tempfile
import re
from urllib.parse import urlsplit

from flask import jsonify, request, send_file

# 项目根目录（trajectory_recognition/views/ → trajectory_recognition/ → project/）
_PROJECT_ROOT = os.path.dirname(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from trajectory_recognition.views import api_detection_bp
from trajectory_recognition.services.detection_service import (
    start_detection, start_group, control_detection, control_group, get_group, group_to_dict,
    get_session, get_active_session, has_active_detection, _load_config,
)
from trajectory_recognition.services.data_bridge import (
    tracks_to_dat, backup_existing_fact, list_detect_files, PLATFORM_FACT_MAP, atomic_output,
)


VIDEO_FORMATS = (".avi", ".mp4", ".mov", ".mkv", ".webm", ".m4v")


@api_detection_bp.post('/file-preview')
def file_preview():
    """只在浏览器无法播放所选文件时调用。返回后随响应释放临时文件。"""
    from trajectory_recognition.detection.video_input import make_web_preview, VideoError
    video = request.files.get('video')
    ext = os.path.splitext(video.filename or '')[1].lower() if video else ''
    if ext not in VIDEO_FORMATS:
        return jsonify(success=False, error='请选择支持的视频文件'), 400
    temp = tempfile.TemporaryDirectory(ignore_cleanup_errors=True)
    try:
        source = os.path.join(temp.name, 'input' + ext)
        output = os.path.join(temp.name, 'preview.webm')
        video.save(source)
        make_web_preview(source, output)
        response = send_file(output, mimetype='video/webm', conditional=False, etag=False)
        response.direct_passthrough = False
        response.call_on_close(temp.cleanup)
        return response
    except (VideoError, OSError, RuntimeError) as exc:
        temp.cleanup()
        return jsonify(success=False, error=str(exc) if isinstance(exc, VideoError) else '无法生成预览'), 422


def _options(data):
    source = data.get("input_source", "file")
    mode = data.get("camera_mode", "stereo")
    if source not in ("file", "camera", "stream") or mode not in ("stereo", "sbs"):
        raise ValueError("请选择有效的视频来源和双目布局")
    interval = data.get("frame_interval", 3)
    threshold = data.get("confidence_threshold", 0.2)
    if type(interval) is not int or not 1 <= interval <= 120:
        raise ValueError("抽帧间隔应为 1 到 120 的整数")
    if type(threshold) not in (float, int) or not 0 <= threshold <= 1:
        raise ValueError("置信度应在 0 到 1 之间")
    if type(data.get("auto_save", True)) is not bool:
        raise ValueError("自动同步设置无效")
    return dict(input_source=source, camera_mode=mode, frame_interval=interval,
                confidence_threshold=threshold)


def _address(value, kind):
    if kind == "camera":
        if not str(value).isascii() or not str(value).isdigit() or len(str(value)) > 3:
            raise ValueError("摄像头编号应为 0 到 999 的整数")
        return int(value)
    if isinstance(value, str) and not any(c.isspace() for c in value):
        url = urlsplit(value)
        if url.scheme in ("rtsp", "rtsps", "http", "https") and url.hostname and url.port != 0:
            return value
    raise ValueError("请填写完整的 RTSP 或 HTTP(S) 视频地址")


# ── 模型列表 ──────────────────────────────────

@api_detection_bp.route('/models', methods=['GET'])
def list_models():
    """列出 models/yolo/ 中所有可用的 YOLO 模型"""
    try:
        models_dir = os.path.join(_PROJECT_ROOT, 'models', 'yolo')
        if not os.path.isdir(models_dir):
            return jsonify({'success': True, 'models': []})
        models = []
        for f in sorted(os.listdir(models_dir)):
            if f.endswith('.pt'):
                fpath = os.path.join(models_dir, f)
                size_mb = round(os.path.getsize(fpath) / (1024 * 1024), 1)
                models.append({'name': f, 'path': f'models/yolo/{f}', 'size_mb': size_mb})
        return jsonify({'success': True, 'models': models})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500

# ── 启动 / 停止 / 暂停 ──────────────────────────

@api_detection_bp.route('/start', methods=['POST'])
def start():
    """文件与实时源分开处理，流地址仅存活于本次会话。"""
    uploads = None
    try:
        data = (json.loads(request.form.get("config", "{}")) if request.files
                else request.get_json(silent=True))
        if not isinstance(data, dict):
            raise ValueError("缺少视频输入配置")
        settings = _load_config().get("detection", {})
        if request.files:
            data.setdefault("input_source", "file")
            if 'video_b' in request.files:
                data.setdefault("camera_mode", "stereo")
        options = _options({**settings, **data})
        kind = options["input_source"]
        if "input_source" not in data and not request.files and kind == "file":
            kind = "camera" if str(data.get("source_a")).isdigit() else "stream"
            options["input_source"] = kind
        pid = data.get("platform_id", "visible")
        if not isinstance(pid, str) or pid not in PLATFORM_FACT_MAP:
            raise ValueError("未知检测平台")
        channels = "ab" if options["camera_mode"] == "stereo" else "a"
        if len(channels) == 1 and ("video_b" in request.files or data.get("source_b") not in (None, "")):
            raise ValueError("左右拼接模式只接收一路视频")
        if bool(request.files) != (kind == "file"):
            raise ValueError("输入内容与视频来源不符")
        sources = []
        if kind == "file":
            folder = os.path.join(_PROJECT_ROOT, "data", "uploads")
            os.makedirs(folder, exist_ok=True)
            uploads = tempfile.TemporaryDirectory(dir=folder, ignore_cleanup_errors=True)
            for channel in channels:
                video = request.files.get("video_" + channel)
                if not video:
                    raise ValueError("请按双目布局选择视频文件")
                ext = os.path.splitext(video.filename)[1].lower()
                if ext not in VIDEO_FORMATS:
                    raise ValueError("视频文件格式不支持")
                path = os.path.join(uploads.name, channel + ext)
                video.save(path)
                sources.append(path)
        else:
            sources = [_address(data.get("source_" + ch), kind) for ch in channels]
            if len(set(sources)) != len(sources):
                raise ValueError("左目和右目必须使用不同的视频源")
        session = start_detection(sources[0], sources[1] if len(sources) > 1 else None,
                                  pid, options, uploads)
        uploads = None
        return jsonify(success=True, session=session.to_dict())
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(success=False, error=str(exc)), 409
    finally:
        if uploads:
            uploads.cleanup()


def _check_model(path):
    if (not isinstance(path, str) or not path.startswith('models/yolo/')
            or not path.endswith('.pt') or os.path.basename(path) != path[12:]
            or not os.path.isfile(os.path.join(_PROJECT_ROOT, path))):
        raise ValueError("请选择已有的本地检测模型")


@api_detection_bp.get('/cameras')
def list_cameras():
    from trajectory_recognition.detection.cameras import devices, VideoError
    try:
        return jsonify(success=True, devices=list(devices().values()))
    except VideoError as exc:
        return jsonify(success=False, error=str(exc), devices=[]), 503


def _group_profiles(profiles, routing):
    from trajectory_recognition.detection.stream_router import validate_routes
    if routing not in ('auto', 'endpoint', 'field') or not isinstance(profiles, dict):
        raise ValueError('流组配置无效')
    enabled = []
    for pid, p in profiles.items():
        if pid not in PLATFORM_FACT_MAP or not isinstance(p, dict) or type(p.get('enabled', True)) is not bool:
            raise ValueError("流组平台无效")
        if not p.get('enabled', True):
            continue
        mode = p.get('camera_mode', 'stereo')
        if mode not in ('stereo', 'sbs'):
            raise ValueError("双目布局无效")
        kind = p.get('input_source', 'stream')
        if kind == 'camera':
            ids = [p.get('device_a')]
            if mode == 'stereo':
                ids.append(p.get('device_b'))
            if any(not isinstance(d, str) or not re.fullmatch('[0-9a-f]{32}', d) for d in ids):
                raise ValueError('请在流组设置中为 USB 平台选择相应的双目设备')
            a, b = 'usb:' + ids[0], ('usb:' + ids[1] if len(ids) == 2 else None)
        elif kind == 'stream':
            if not (p.get('source_a') or p.get('source_url')):
                raise ValueError('请先在多平台视频流组中填写已启用平台的地址')
            a = _address(p.get('source_a') or p.get('source_url'), 'stream')
            b = _address(p['source_b'], 'stream') if mode != 'sbs' and p.get('source_b') else None
        else:
            raise ValueError('平台来源应为网络视频流或 USB 摄像头')
        name = p.get('field_name') or 'platform_id'
        value = p.get('platform_value') or pid
        if not all(isinstance(v, str) and re.fullmatch(r'[a-zA-Z0-9_.-]{1,64}', v) for v in (name, value)):
            raise ValueError('字段名与平台标识只允许字母、数字、点、横线和下划线')
        if p.get('model'):
            _check_model(p['model'])
        enabled.append(dict(platform_id=pid, input_source=kind, source_a=a, source_b=b, camera_mode=mode,
                            field_name=name, field_value=value, model=p.get('model')))
    if not enabled:
        raise ValueError('请在设置中至少启用一个视频平台')
    validate_routes(enabled, routing)
    return enabled


@api_detection_bp.route('/group/start', methods=['POST'])
def start_stream_group():
    try:
        data = request.get_json(silent=True) or {}
        if not isinstance(data, dict):
            raise ValueError('参数无效')
        cfg = _load_config().get('detection', {})
        routing = data.get('routing_mode', cfg.get('stream_routing', 'auto'))
        profiles = _group_profiles(data.get('profiles', cfg.get('stream_profiles')), routing)
        options = _options({**cfg, **data, 'input_source': 'stream'})
        return jsonify(success=True, group=start_group(profiles, options, routing))
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    except RuntimeError as exc:
        return jsonify(success=False, error=str(exc)), 409


@api_detection_bp.route('/group/status', methods=['GET'])
def stream_group_status():
    group = get_group(request.args.get('group_id'))
    return jsonify(success=True, group=group_to_dict(group) if group else None)


@api_detection_bp.route('/group/<action>', methods=['POST'])
def stream_group_control(action):
    if action not in ('pause', 'resume', 'stop'):
        return jsonify(success=False, error='无效的流组操作'), 400
    data = request.get_json(silent=True) or {}
    try:
        return jsonify(success=True, group=control_group(data.get('group_id'), action))
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400


@api_detection_bp.route('/stop', defaults={'action': 'stop'}, methods=['POST'])
@api_detection_bp.route('/pause', defaults={'action': 'pause'}, methods=['POST'])
@api_detection_bp.route('/resume', defaults={'action': 'resume'}, methods=['POST'])
def control(action):
    sid = (request.get_json(silent=True) or {}).get('session_id')
    if not sid and get_group():
        return jsonify(success=False, error="请指定平台会话或使用流组控制"), 400
    session = get_session(sid) if sid else get_active_session()
    if not session:
        return jsonify(success=False, error='没有活跃的检测会话'), 400
    try:
        control_detection(session, action)
        return jsonify(success=True, session=session.to_dict())
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 409


# ── 状态 / 跟踪 / 预览 ──────────────────────────

@api_detection_bp.route('/status', methods=['GET'])
def status():
    sid = request.args.get('session_id')
    session = get_session(sid) if sid else get_active_session()
    if not session:
        return jsonify({'success': True, 'session': None})
    return jsonify({'success': True, 'session': session.to_dict()})


@api_detection_bp.route('/tracks', methods=['GET'])
def tracks():
    sid = request.args.get('session_id')
    session = get_session(sid) if sid else get_active_session()
    if not session or not session._tracker:
        return jsonify({'success': True, 'tracks': []})

    fmt = request.args.get('format', 'summary')
    result = []
    with session.lock:
        for t in session._tracker.get_all_tracks():
            d = t.to_summary()
            if fmt == 'full':
                d.update(positions=t.positions[:], timestamps=t.timestamps_3d[:],
                         timestamps_3d=t.timestamps_3d[:], timestamps_2d=t.timestamps[:],
                         positions_2d=t.positions_2d[:], bboxes=t.bboxes[:])
            result.append(d)
    return jsonify(success=True, tracks=result)


@api_detection_bp.route('/preview', methods=['GET'])
def preview():
    """返回最新预览帧 JPEG"""
    channel = request.args.get('channel', 'a')  # 'a' 左目 / 'b' 右目
    sid = request.args.get('session_id')
    session = get_session(sid) if sid else get_active_session()

    if not session:
        return '', 204  # 无会话，前端静默跳过
    frame = session._frame_a if channel == 'a' else session._frame_b
    if not frame:
        return '', 204  # 暂无帧，等待检测产出

    from flask import Response
    return Response(frame, mimetype='image/jpeg',
                    headers={'Cache-Control': 'no-cache'})


# ── 备份列表（自给自足，不依赖 :5000）──

@api_detection_bp.route('/backups', methods=['GET'])
def list_backups():
    """列出 data/backup/ 中的所有备份（统一 manifest 格式）"""
    try:
        backup_dir = os.path.join(_PROJECT_ROOT, 'data', 'backup')
        if not os.path.isdir(backup_dir):
            return jsonify({'success': True, 'backups': []})

        backups = []
        for name in sorted(os.listdir(backup_dir), reverse=True):
            d = os.path.join(backup_dir, name)
            if not os.path.isdir(d):
                continue
            manifest_path = os.path.join(d, 'manifest.json')
            manifest = {}
            if os.path.isfile(manifest_path):
                with open(manifest_path, 'r', encoding='utf-8') as f:
                    manifest = json.load(f)

            # 统一格式: {created, label, files: {fact:[], predict:[], memory:[]}}
            files_dict = manifest.get('files', {})
            fact_files = files_dict.get('fact', []) if isinstance(files_dict, dict) else []
            pt_count = 0
            for ff in fact_files:
                fp = os.path.join(d, 'fact', ff)
                if not os.path.isfile(fp):
                    continue
                try:
                    if ff.endswith('.npz'):
                        import numpy as np
                        pt_count += len(np.load(fp)['positions'])
                    else:
                        with open(fp, 'r') as fh2:
                            pt_count += sum(1 for _ in fh2)
                except Exception:
                    pass

            backups.append({
                'name': name,
                'timestamp': manifest.get('created', ''),
                'label': manifest.get('label') or 'auto',
                'file_count': len(fact_files),
                'total_points': pt_count,
            })
        return jsonify({'success': True, 'backups': backups})
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ── 文件管理 ──────────────────────────────────

@api_detection_bp.route('/files', methods=['GET'])
def list_files():
    try:
        files = list_detect_files()
        return jsonify({
            'success': True,
            'files': files,
            'total': len(files),
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@api_detection_bp.route('/files/<filename>', methods=['DELETE'])
def delete_file(filename: str):
    try:
        # 安全检查：只允许删除轨迹文件
        if not filename.endswith(('.npz', '.dat')) or '..' in filename or '/' in filename or '\\' in filename:
            return jsonify({'success': False, 'error': '无效的文件名'}), 400

        fpath = os.path.join(_PROJECT_ROOT, 'data', 'fact', filename)
        if os.path.isfile(fpath):
            os.remove(fpath)
            return jsonify({'success': True, 'message': f'已删除 {filename}'})
        return jsonify({'success': False, 'error': '文件不存在'}), 404
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


# ── 配置 ─────────────────────────────────────

@api_detection_bp.route('/config', methods=['POST'])
def save_config():
    try:
        data = request.get_json(silent=True) or {}
        config_path = os.path.join(_PROJECT_ROOT, 'config.json')

        current = {}
        if os.path.isfile(config_path):
            with open(config_path, 'r', encoding='utf-8') as f:
                current = json.load(f)

        # 合并 detection 配置
        if not isinstance(data, dict):
            raise ValueError("配置应为对象")
        if 'detection' not in current:
            current['detection'] = {}
        defaults = {'input_source': 'file', 'camera_mode': 'stereo', 'auto_save': True}
        if (any(k in data and data[k] != current['detection'].get(k, default)
                for k, default in defaults.items()) and has_active_detection()):
            return jsonify(success=False, error="请先停止当前检测，再切换输入方式"), 409
        det_keys = ['input_source', 'camera_mode', 'stream_routing', 'stream_profiles', 'model', 'device', 'input_width', 'input_height',
                     'confidence_threshold', 'nms_threshold',
                     'frame_interval', 'tracker', 'auto_save', 'target_classes',
                     'target_class_id']
        for k in det_keys:
            if k in data:
                current['detection'][k] = data[k]

        detection = current['detection']
        if 'stream_profiles' in data or 'stream_routing' in data:
            _group_profiles(detection.get('stream_profiles'), detection.get('stream_routing', 'auto'))
        _options(detection)
        if 'model' in data:
            _check_model(data['model'])
        if 'target_classes' in data:
            classes = data['target_classes']
            current['detection']['target_class_id'] = classes[0] if classes else None

        # 合并 platforms 配置
        if 'platforms' in data:
            if 'platforms' not in current:
                current['platforms'] = {}
            for key, values in data["platforms"].items():
                if key not in PLATFORM_FACT_MAP or not isinstance(values, dict) or any(
                        type(v) not in (int, float) or not math.isfinite(v) for v in values.values()):
                    raise ValueError("平台参数必须是有效数字")
                if (min(values.get(k, 1) for k in ("baseline", "resolution_width", "resolution_height")) <= 0
                        or values.get("focal_length_px", 0) < 0
                        or any(not 0 < values.get(k, 90) < 180 for k in ("fov_horizontal", "fov_vertical"))):
                    raise ValueError("请检查基线、分辨率、视场角和焦距")
                current['platforms'].setdefault(key, {}).update(values)

        with atomic_output(config_path) as output:
            output.write(json.dumps(current, ensure_ascii=False, indent=4).encode())
        return get_config()
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    except OSError:
        return jsonify(success=False, error="配置文件写入失败"), 500


@api_detection_bp.route('/config', methods=['GET'])
def get_config():
    cfg = _load_config()
    detection = {"input_source": "file", "camera_mode": "stereo", "auto_save": True,
                 **cfg.get("detection", {})}
    if request.args.get('summary') == '1':
        if detection.get('input_source') == 'camera':
            detection['input_source'] = 'stream'
        detection['stream_profiles'] = {
            pid: dict(enabled=p.get('enabled', False), camera_mode=p.get('camera_mode'),
                      input_source=p.get('input_source', 'stream'),
                      configured=bool(p.get('device_a') and (p.get('camera_mode') == 'sbs' or p.get('device_b')))
                      if p.get('input_source') == 'camera' else bool(p.get('source_a') or p.get('source_url')))
            for pid, p in detection.get('stream_profiles', {}).items()
        }
    return jsonify(success=True, config=dict(detection=detection, platforms=cfg.get("platforms", {})))


# ── 保存结果 ─────────────────────────────────

@api_detection_bp.route('/save', methods=['POST'])
def save_results():
    """手动保存检测结果到 data/fact/"""
    try:
        data = request.get_json(silent=True) or {}
        sid = data.get('session_id')
        session = get_session(sid) if sid else get_active_session()

        if not session:
            return jsonify({'success': False, 'error': '没有可用的检测会话'}), 400

        platform_id = session.platform_id
        if not session.finished_at or not session.primary:
            return jsonify(success=False, error="请结束检测并确认有双目定位点"), 400
        tracks = [session.primary]
        target_file = PLATFORM_FACT_MAP[platform_id]

        # 手动保存先备份旧数据再写入
        backup_path = backup_existing_fact(filenames=[target_file], label='manual')
        files = tracks_to_dat(tracks, platform_id=platform_id, auto_backup=False)

        # 通知重建模块刷新
        from trajectory_recognition.services.data_bridge import notify_reconstruction
        notify_reconstruction()

        return jsonify({
            'success': True,
            'files': files,
            'track_count': len(tracks),
            'platform': platform_id,
            'backup': backup_path,
        })
    except Exception as e:
        return jsonify({'success': False, 'error': str(e)}), 500


@api_detection_bp.route('/archive', methods=['POST'])
def archive():
    from video_records import archive_response
    return archive_response()
