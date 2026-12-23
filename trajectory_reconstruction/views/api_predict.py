"""
预测 API — 单平台/全平台轨迹预测 + AI 建议
"""
from flask import Blueprint, jsonify, request

from trajectory_reconstruction.services import predict_service
from trajectory_reconstruction.core.state import current_methods, AI_API_KEY, AI_URL, AI_MODEL
from trajectory_reconstruction.core.ai.ai_service import get_ai_suggestion

predict_bp = Blueprint('predict', __name__)


@predict_bp.route('/api/predict', methods=['POST'], defaults={'all_methods': False})
@predict_bp.route('/api/predict_all', methods=['POST'], defaults={'all_methods': True}, endpoint='predict_all')
def predict(all_methods):
    """使用服务端已加载的轨迹。可传 num_points、time_step，单平台需 method_id。"""
    data = request.get_json(silent=True) if request.data else {}
    if not isinstance(data, dict):
        return jsonify(success=False, error='请求体必须是 JSON 对象'), 400
    mode = data.get('mode', 'auto')
    if mode not in ('auto', 'linear'):
        return jsonify(success=False, error='预测模式应为 auto 或 linear'), 400
    count, step = data.get('num_points'), data.get('time_step')
    from flask import g
    extra = {'history': current_methods()} if 'video_methods' in g else {}
    try:
        if all_methods:
            results = predict_service.predict_all(count, step, mode)
            if results:
                return jsonify(success=True, results=results, **extra)
        else:
            method_id = data.get('method_id')
            if not isinstance(method_id, str) or method_id not in current_methods():
                return jsonify(success=False, error='请指定有效的平台'), 400
            result = predict_service.predict_single(method_id, count, step, mode)
            if result:
                return jsonify(success=True, **result, **extra)
    except ValueError as exc:
        return jsonify(success=False, error=str(exc)), 400
    return jsonify(success=False, error='有效轨迹不足，至少需要两个不同观测时刻'), 400


@predict_bp.route('/api/ai_suggestion', methods=['POST'])
def ai_suggestion():
    """
    获取 AI 无人机捕捉策略建议
    Body: { methods_data: { methodId: { name, points, timestamps } } }
    """
    data = request.get_json(silent=True) or {}
    methods_data = data.get('methods_data', {})

    if not methods_data:
        return jsonify({'success': False, 'error': '缺少 methods_data'}), 400

    try:
        suggestion = get_ai_suggestion(methods_data, AI_API_KEY, AI_URL, AI_MODEL)
        return jsonify({'success': True, 'suggestion': suggestion})
    except Exception as e:
        return jsonify({'success': False, 'error': f'AI 服务异常: {str(e)}'}), 500
