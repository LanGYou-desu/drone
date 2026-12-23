"""预测编排。按真实时间对齐各平台，每条轨迹只保存最终结果。"""
import math

import numpy as np

from trajectory_reconstruction.core.config.config_manager import ensure_config
from trajectory_reconstruction.core.io.data_loader import save_predict_data
from trajectory_reconstruction.core.prediction.prediction import forecast, normalize_history
from trajectory_reconstruction.core.state import current_methods, detection_methods


def get_predict_config() -> dict:
    return ensure_config()['prediction_settings']


def clamp_params(num_points, time_step) -> tuple[int, float]:
    settings = get_predict_config()
    if num_points is None:
        num_points = settings['default_points']
    if type(num_points) is not int:
        raise ValueError('预测点数必须是整数')
    count = max(settings['min_points'], min(num_points, settings['max_points']))
    if time_step is None:
        time_step = settings['time_step']
    if (type(time_step) not in (int, float) or not 0.05 <= time_step <= 5):
        raise ValueError('时间步长应在 0.05 到 5 秒之间')
    return count, float(time_step)


def _history(data):
    if not data.get('enabled', True):
        return [], []
    return normalize_history(data.get('points', []), data.get('timestamps', []))


def predict_single(method_id: str, num_points=None, time_step=None, mode="auto") -> dict | None:
    count, step = clamp_params(num_points, time_step)
    points, times = _history(current_methods().get(method_id, {}))
    if not points:
        return None
    result = forecast(points, times, count, step, mode=mode)
    save_predict_data(method_id, result['prediction'], result['pred_times'])
    return result


def predict_all(num_points=None, time_step=None, mode="auto") -> dict:
    count, step = clamp_params(num_points, time_step)
    histories = {}
    for mid, data in current_methods().items():
        points, times = _history(data)
        if points:
            histories[mid] = points, times
    if not histories:
        return {}

    # 较早结束的平台从真实末点推到公共起点，不能只替换时间戳。
    start = max(times[-1] for _, times in histories.values())
    results = {
        mid: forecast(points, times, count, step, start_time=start, mode=mode)
        for mid, (points, times) in histories.items()
    }
    syn = current_methods().get('synthetic')
    if syn is not None and syn.get('enabled', True) and 'synthetic' not in results:
        # 没有有效重建时，按已经对齐的时间逐点合成。
        tracks, weights = [], []
        for mid, result in results.items():
            weight = current_methods()[mid].get('weight', 1.0)
            if math.isfinite(weight) and weight > 0:
                tracks.append(result['prediction'])
                weights.append(weight)
        if tracks:
            results['synthetic'] = {
                'prediction': np.average(tracks, axis=0, weights=weights).tolist(),
                'pred_times': next(iter(results.values()))['pred_times'],
                'source': 'weighted', 'confidence': None, 'model_horizon_s': None,
            }

    for mid, result in results.items():
        save_predict_data(mid, result['prediction'], result['pred_times'])
    return results
