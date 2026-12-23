"""
页面路由 — 多页面渲染入口
每个页面独立渲染，通过模板注入后端数据
"""
import hashlib
import json
import os
from uuid import uuid4

from flask import Blueprint, render_template, request, jsonify, g

from trajectory_reconstruction.core.config.appearance import valid_color
from trajectory_reconstruction.core.state import detection_methods, current_methods, APP_VERSION, METHOD_ORDER
from trajectory_reconstruction.core.config.config_manager import ensure_config, save_config, PROJECT_ROOT

main_bp = Blueprint('main', __name__)
# 服务重启会清空预测文件，浏览器内的结果也应随之失效。
_PREDICTION_SESSION = uuid4().hex

def _page_context(active: str) -> dict:
    """构建页面公共上下文"""
    cfg = ensure_config()
    self_exists = os.path.isfile(os.path.join(PROJECT_ROOT, 'data', 'fact', 'self.npz')) or \
                  os.path.isfile(os.path.join(PROJECT_ROOT, 'data', 'fact', 'self.dat'))
    methods = current_methods()
    # 按 METHOD_ORDER 固定顺序，再追加未曾枚举的平台
    ordered_ids = [mid for mid in METHOD_ORDER if mid in methods]
    ordered_ids += [mid for mid in methods if mid not in ordered_ids]
    ordered = {}
    for mid in ordered_ids:
        m = methods[mid]
        if mid == 'self' and not self_exists and 'video' not in g and not methods[mid].get('points'):
            continue
        if not m.get('enabled', True):
            continue
        ordered[mid] = m
    from trajectory_reconstruction.services.sensor_service import get_collab_config
    collab = get_collab_config()
    return {
        'video_mode': 'video' in g,
        'live_mode': g.get('video', {}).get('source') == 'video',
        'methods_data': ordered,
        'pred_settings': cfg.get('prediction_settings', {}),
        'collab_config': collab,
        'zone': collab.get('zone', {}),
        'active_page': active,
        'theme': cfg.get('theme', 'dark'),
        'camera_speed': cfg.get('camera_speed', 0.12),
        'capture_weights': cfg.get('capture_weights', {}),
        'kinflow_config': cfg.get('kinflow_model', {}),
        'app_version': APP_VERSION,
    }


@main_bp.route('/')
def dashboard():
    """总览页 — 全屏 3D 轨迹视图"""
    ctx = _page_context('dashboard')
    return render_template('index.html', **ctx)


@main_bp.route('/predict')
def predict_page():
    """预测页 — 轨迹预测 + 3D 预览"""
    ctx = _page_context('predict')
    from trajectory_reconstruction.core.prediction.prediction import normalize_history

    # 页面和预测服务使用相同的有效观测，缓存只适用于当前历史和配置。
    for mid, method in ctx['methods_data'].items():
        points, times = normalize_history(method.get('points'), method.get('timestamps'))
        ctx['methods_data'][mid] = dict(method, points=points, timestamps=times)
    version = [_PREDICTION_SESSION, ctx['methods_data'], ctx['kinflow_config'], ctx['pred_settings']]
    ctx['revision'] = hashlib.sha256(json.dumps(version, sort_keys=True).encode()).hexdigest()
    return render_template('predict.html', **ctx)


@main_bp.route('/ai')
def ai_page():
    """AI 策略页 — 大模型捕捉建议"""
    ctx = _page_context('ai')
    return render_template('ai.html', **ctx)


@main_bp.route('/data')
def data_page():
    """数据管理页 — 上传/备份/恢复"""
    ctx = _page_context('data')
    return render_template('data.html', **ctx)


@main_bp.route('/docs')
def docs_page():
    """帮助文档中心"""
    ctx = _page_context('docs')
    return render_template('docs.html', **ctx)


@main_bp.route('/settings')
def settings_page():
    """设置页面 — 主题切换等"""
    ctx = _page_context('settings')
    # 设置页始终显示全部平台（METHOD_ORDER 优先）
    all_methods = {mid: detection_methods[mid] for mid in METHOD_ORDER if mid in detection_methods}
    all_methods.update({mid: detection_methods[mid] for mid in detection_methods if mid not in all_methods})
    ctx['all_methods'] = all_methods
    ctx['methods_data'] = all_methods
    return render_template('settings.html', **ctx)


@main_bp.route('/api/weights', methods=['POST'])
def api_weights():
    """更新合成权重或捕捉权重"""
    cfg = ensure_config()
    data = request.get_json(silent=True) or {}
    updated = False

    colors = data.get('colors', {})
    if not isinstance(colors, dict) or not all(valid_color(color) for color in colors.values()):
        return jsonify(success=False, error='请使用六位十六进制颜色值'), 400

    # 更新平台设置（权重/名称/颜色）
    if 'synth_weights' in data:
        for mid, w in data['synth_weights'].items():
            if mid in cfg.get('detection_methods', {}):
                cfg['detection_methods'][mid]['weight'] = float(w)
                if mid in detection_methods:
                    detection_methods[mid]['weight'] = float(w)
                updated = True
    if 'names' in data:
        for mid, name in data['names'].items():
            if mid in cfg.get('detection_methods', {}) and name.strip():
                cfg['detection_methods'][mid]['name'] = name.strip()
                if mid in detection_methods:
                    detection_methods[mid]['name'] = name.strip()
                updated = True
    if 'colors' in data:
        for mid, color in data['colors'].items():
            if mid in cfg.get('detection_methods', {}) and color.strip():
                cfg['detection_methods'][mid]['color'] = color.strip()
                if mid in detection_methods:
                    detection_methods[mid]['color'] = color.strip()
                updated = True
    if 'enabled' in data:
        for mid, val in data['enabled'].items():
            if mid in cfg.get('detection_methods', {}):
                enabled = bool(val)
                cfg['detection_methods'][mid]['enabled'] = enabled
                cfg['detection_methods'][mid]['visible'] = enabled
                if mid in detection_methods:
                    detection_methods[mid]['enabled'] = enabled
                    detection_methods[mid]['visible'] = enabled
                updated = True

    # 更新捕捉权重
    if 'capture_weights' in data:
        cw = cfg.get('capture_weights', {})
        for k, v in data['capture_weights'].items():
            if k in cw:
                cw[k] = float(v)
        cfg['capture_weights'] = cw
        updated = True

    if updated:
        from trajectory_reconstruction.services.data_service import synthesize_trajectory, save_metadata
        synthesize_trajectory()
        save_metadata()
        save_config(cfg)
        return jsonify({'success': True})
    return jsonify({'success': False, 'error': '无有效更新'}), 400


@main_bp.route('/api/kinflow_model', methods=['POST'])
def api_kinflow_model():
    """保存 KinFlow 预测模型配置"""
    cfg = ensure_config()
    data = request.get_json(silent=True) or {}
    if 'kinflow_model' not in cfg:
        cfg['kinflow_model'] = {}

    # 支持的字段及其类型
    float_fields = ['v_h_max', 'v_up_max', 'v_down_max', 'max_tilt',
                    'y_min', 'y_max', 'g', 'sigma']
    int_fields = ['n_euler_steps']
    bool_fields = ['enabled', 'project']
    str_fields = ['device']

    for key in float_fields:
        if key in data:
            cfg['kinflow_model'][key] = float(data[key])
    for key in int_fields:
        if key in data:
            cfg['kinflow_model'][key] = int(data[key])
    for key in bool_fields:
        if key in data:
            cfg['kinflow_model'][key] = bool(data[key])
    for key in str_fields:
        if key in data:
            cfg['kinflow_model'][key] = str(data[key])

    # 运行中修改参数后需要重新加载模型（丢弃进程内缓存）
    try:
        from trajectory_reconstruction.core.prediction import prediction as _pred
        _pred._model_cache = None
    except Exception:
        pass

    save_config(cfg)
    return jsonify({'success': True, 'kinflow_model': cfg['kinflow_model']})


@main_bp.route('/api/theme', methods=['GET', 'POST'])
def api_theme():
    """读取或更新主题设置"""
    cfg = ensure_config()
    if request.method == 'POST':
        data = request.get_json(silent=True) or {}
        new_theme = data.get('theme', 'dark')
        if new_theme not in ('dark', 'light'):
            return jsonify({'success': False, 'error': 'theme must be dark or light'}), 400
        cfg['theme'] = new_theme
        save_config(cfg)
        return jsonify({'success': True, 'theme': new_theme})
    return jsonify({'theme': cfg.get('theme', 'dark')})
