"""
数据与备份 API — 轨迹管理 + 备份恢复

路由表:
  POST /api/refresh_data       刷新默认轨迹
  POST /api/load_data          上传自选数据
  POST /api/clear_all_data     清理并自动备份
  GET  /api/list_backups        列出备份快照
  POST /api/restore_backup      恢复指定快照
  POST /api/restore_all_backups 恢复最新快照
  POST /api/backup/create       手动创建备份
  POST /api/backup/delete       删除备份
"""
import os
from flask import Blueprint, jsonify, request, g, send_from_directory, redirect, make_response

from trajectory_reconstruction.services import data_service, backup_service
from trajectory_reconstruction.services.data_service import save_metadata
from trajectory_reconstruction.core.state import detection_methods
from trajectory_reconstruction.core.io.data_loader import load_trajectory_file

api_bp = Blueprint('api', __name__)

# ═══════════════════════════ 数据管理 ═══════════════════════════

@api_bp.route('/api/refresh_data', methods=['POST'])
def refresh_data():
    data_service.refresh_fact_data(keep_self=(request.get_json(silent=True) or {}).get('keep_self') is True)
    return jsonify({'success': True})


@api_bp.route('/api/load_data', methods=['POST'])
def load_data():
    file = request.files.get('file')
    method_id = request.form.get('method_id', '')

    if not file or method_id != 'self':
        return jsonify({'success': False, 'error': '参数错误'}), 400

    from trajectory_reconstruction.core.config.config_manager import _PROJECT_ROOT
    temp = os.path.join(_PROJECT_ROOT, 'data', 'temp_upload.dat')
    file.save(temp)
    points, timestamps = load_trajectory_file(temp)
    if os.path.isfile(temp):
        os.remove(temp)

    if not points:
        return jsonify({'success': False, 'error': '文件格式无效（需要 x y z t）'}), 400

    info = data_service.load_self_data(points, timestamps)
    return jsonify({'success': True, 'method_id': 'self', 'name': info['name']})


@api_bp.route('/api/clear_all_data', methods=['POST'])
def clear_all_data():
    name = data_service.clear_all_data()
    return jsonify({'success': True, 'message': f'数据已清理，备份: {name}', 'backup_name': name})

# ═══════════════════════════ 备份管理 ═══════════════════════════

@api_bp.route('/api/list_backups', methods=['GET'])
def list_backups():
    backups = backup_service.list_backups()
    return jsonify({'success': True, 'backups': backups})


@api_bp.route('/api/restore_backup', methods=['POST'])
def restore_backup():
    data = request.get_json(silent=True) or {}
    backup_file = data.get('backup_file', '')
    full = data.get('full', False)
    if not backup_file:
        return jsonify({'success': False, 'error': '缺少 backup_file'}), 400

    ok, msg = backup_service.restore_backup(backup_file, full=full)
    key = 'message' if ok else 'error'
    return jsonify({'success': ok, key: msg}), (200 if ok else 400)


@api_bp.route('/api/restore_all_backups', methods=['POST'])
def restore_all_backups():
    restored, msg = backup_service.restore_all_latest()
    if restored:
        return jsonify({'success': True, 'message': msg, 'restored': restored})
    return jsonify({'success': False, 'error': msg}), 400


@api_bp.route('/api/backup/create', methods=['POST'])
def create_backup():
    """手动创建备份快照"""
    name = backup_service.create_backup(label='manual')
    return jsonify({'success': True, 'message': f'备份已创建: {name}', 'name': name})


@api_bp.route('/api/backup/delete', methods=['POST'])
def delete_backup():
    """删除指定备份快照"""
    data = request.get_json(silent=True) or {}
    name = data.get('backup_name', '')
    if not name:
        return jsonify({'success': False, 'error': '缺少 backup_name'}), 400
    ok, msg = backup_service.delete_backup(name)
    key = 'message' if ok else 'error'
    return jsonify({'success': ok, key: msg}), (200 if ok else 400)


@api_bp.route('/api/toggle_method', methods=['POST'])
def toggle_method():
    """切换检测平台可见性（禁用平台不可切换）"""
    data = request.get_json(silent=True) or {}
    method_id = data.get('method_id', '')
    if not method_id or method_id not in detection_methods:
        return jsonify({'success': False, 'error': '未知平台'}), 400
    if not detection_methods[method_id].get('enabled', True):
        return jsonify({'success': False, 'error': '平台已禁用'}), 400
    detection_methods[method_id]['visible'] = not detection_methods[method_id].get('visible', True)
    save_metadata()
    return jsonify({'success': True, 'visible': detection_methods[method_id]['visible']})


@api_bp.route('/api/synthesize', methods=['POST'])
def synthesize():
    """重建综合轨迹（可带同步频率/关联门限/平滑窗口/最大补洞参数）"""
    payload = request.get_json(silent=True) or {}
    result = data_service.synthesize_trajectory(payload)
    if result.get('success'):
        # 参数持久化：刷新/重启后重建面板保持上次的取值
        from trajectory_reconstruction.services.sensor_service import update_collab_params
        update_collab_params(payload)
        result['saved_params'] = {k: v for k, v in payload.items() if k in
                                  ('hz', 'gate_m', 'smooth_window', 'max_gap_s')}
    code = 200 if result.get('success') else 400
    return jsonify(result), code


@api_bp.route('/api/video/trajectory')
def video_trajectory():
    meta = g.get('video')
    if not meta:
        return jsonify(source='platform')
    payload = dict(meta)
    if request.args.get('revision') != meta['revision']:
        payload['methods'] = g.video_methods
    return jsonify(payload), 200, {'Cache-Control': 'no-store'}


@api_bp.route('/api/video/select')
def select_video_source():
    source = request.args.get('source', 'platform')
    from video_records import RECORD_NAME
    if source not in ('platform', 'video') and not (source.startswith('record-') and RECORD_NAME.fullmatch(source[7:])):
        return jsonify(success=False, error='无效的轨迹来源'), 400
    target = request.args.get('next', '/')
    if target not in ('/', '/data', '/predict', '/analysis/', '/ai'):
        target = '/'
    response = make_response(redirect(target))
    response.set_cookie('trajectory_source', source, max_age=86400 * 30, samesite='Lax')
    return response


@api_bp.route('/api/video/archive', methods=['POST'])
def archive_video():
    from video_records import archive_response
    return archive_response()


@api_bp.route('/api/video/records/<name>')
def download_video_record(name):
    from video_records import ROOT, RECORD_NAME
    if not RECORD_NAME.fullmatch(name):
        return jsonify(error="无效的轨迹名称"), 400
    return send_from_directory(ROOT / 'recordings', name + '.npz', as_attachment=True)


@api_bp.route('/api/video/records')
def video_records_list():
    import video_records
    return jsonify(records=list(video_records.recordings()))
