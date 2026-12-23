"""只验证推理与接口，不改动运行目录中的轨迹。"""
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import Mock, patch

from flask import Flask
import numpy as np

from trajectory_reconstruction.core.io.data_loader import load_npz_file, save_trajectory_file
from trajectory_reconstruction.core.prediction import prediction
from trajectory_reconstruction.services import predict_service
from trajectory_reconstruction.views.api_predict import predict_bp


def track(times, shift=0):
    return {'timestamps': times, 'points': [[2 * t + shift, 8, -t] for t in times]}


class PredictionTests(unittest.TestCase):
    def setUp(self):
        app = Flask(__name__)
        app.register_blueprint(predict_bp)
        self.client = app.test_client()
        self.history = {'early': track([-3, -2]), 'late': track([-2, -1.75]), 'synthetic': {}}
        for mock in (
            patch.dict(predict_service.detection_methods, self.history, clear=True),
            patch.object(predict_service, 'get_predict_config', return_value={
                'min_points': 3, 'max_points': 60, 'default_points': 10, 'time_step': 0.2,
            }),
        ):
            mock.start()
            self.addCleanup(mock.stop)

        save = patch.object(predict_service, 'save_predict_data')
        self.save = save.start()
        self.addCleanup(save.stop)

    def test_alignment_uses_actual_positions_and_saves_once(self):
        response = self.client.post('/api/predict_all', json={'num_points': 3, 'time_step': 0.5})
        results = response.json['results']
        self.assertEqual(set(results), set(self.history))
        expected = track([-1.75, -1.25, -0.75, -0.25])
        for result in results.values():
            self.assertEqual(result['pred_times'], expected['timestamps'])
            np.testing.assert_allclose(result['prediction'], expected['points'])
        self.assertEqual(results['early']['start_offset_s'], 0.25)
        self.assertEqual(results['synthetic']['source'], 'weighted')
        self.assertEqual(self.save.call_count, len(results))
        for call in self.save.call_args_list:
            mid, pts, ts = call.args
            self.assertEqual(pts, results[mid]['prediction'])
            self.assertEqual(ts, results[mid]['pred_times'])

    def test_disabled_and_empty(self):
        for record in self.history.values():
            record['enabled'] = False
        self.assertEqual(self.client.post('/api/predict_all', json={}).status_code, 400)
        self.save.assert_not_called()

    def test_invalid_requests(self):
        for params in ({'method_id': []}, {'num_points': True}, {'num_points': 1.3},
                       {'mode': 'unknown'}, {'time_step': 0}, {'time_step': 'bad'},
                       {'time_step': float('nan')}, {'time_step': 6}):
            response = self.client.post('/api/predict', json={'method_id': 'early', **params})
            self.assertEqual(response.status_code, 400, params)
        for body in ('[]', 'null', '{'):
            response = self.client.post('/api/predict_all', data=body, content_type='application/json')
            self.assertEqual(response.status_code, 400)
        self.save.assert_not_called()

    def test_default_count_no_false_confidence(self):
        result = self.client.post('/api/predict', json={'method_id': 'early'}).json
        self.assertEqual(len(result['prediction']), 11)
        self.assertEqual(result['source'], 'linear')
        self.assertIsNone(result['confidence'])
        self.assertEqual(result['fallback_reason'], 'short_history')

    def test_history_order_duplicates_and_invalid_samples(self):
        p, t = prediction.normalize_history(
            [[2, 0, 0], [1, 0, 0], [3, 0, 0], [4, np.inf, 0]], [2, 1, 2, 3])
        self.assertEqual(t, [1, 2])
        self.assertEqual(p[-1], [3, 0, 0])
        self.assertEqual(prediction.normalize_history(p, [1]), ([], []))
        self.assertEqual(prediction.normalize_history(p, [1, 1]), ([], []))

    def test_explicit_linear_skips_model(self):
        data = track([0, 0.1, 0.2, 0.5, 1])
        predict_service.detection_methods['early'] = data
        with patch.object(prediction, 'load_kinflow_model') as loader:
            result = self.client.post('/api/predict', json={
                'method_id': 'early', 'mode': 'linear', 'num_points': 999,
            }).json
            loader.assert_not_called()
        self.assertEqual(len(result['prediction']), 61)
        np.testing.assert_allclose(result['prediction'], track(result['pred_times'])['points'])

    def test_model_failure_is_reported(self):
        history = track([1, 2, 3, 4, 5])
        with patch.object(prediction, '_get_kinflow_config', return_value={}), \
                patch.object(prediction, 'load_kinflow_model') as loader:
            loader.return_value.predict_with_confidence.side_effect = RuntimeError('test')
            loader.return_value.parameters.return_value = iter([Mock(device='cpu')])
            result = prediction.forecast(history['points'], history['timestamps'], 5, 0.25)
        self.assertEqual(result['source'], 'linear')
        self.assertEqual(result['fallback_reason'], 'inference_failed')
        self.assertIsNone(result['confidence'])

    def test_timestamps_round_trip(self):
        t = [1700000000 + i * 0.05 for i in range(5)]
        with TemporaryDirectory() as folder:
            path = str(Path(folder) / 'example.npz')
            save_trajectory_file(path, track(range(5))['points'], t)
            self.assertEqual(load_npz_file(path)[1], t)


@unittest.skipIf(prediction.torch is None, '需要 PyTorch 运行推理检查')
class ModelInferenceTests(unittest.TestCase):
    def test_native_grid_alignment_and_projection(self):
        model = prediction.load_kinflow_model('cpu')
        if model is None:
            self.skipTest('未安装或未启用 KinFlow 权重')
        t = [1700000000 + i * 0.1 for i in range(40)]
        points = [[i * 0.1, 10, 0] for i in range(len(t))]
        short, ts, _ = model.predict_with_confidence(t, points, 6, 0.2, sigma=0)
        long, _, scores = model.predict_with_confidence(t, points, 30, 0.2, sigma=0)
        self.assertEqual(short[0], points[-1])
        self.assertEqual(ts[0], t[-1])
        np.testing.assert_allclose(short, long[:7], atol=1e-5)
        self.assertTrue(np.isfinite(long).all())
        self.assertTrue(np.all(np.diff(scores) <= 0))
        self.assertLess(scores[-1], 1)
        offset, times, _ = model.predict_with_confidence(t, points, 5, 0.2, sigma=0, start_offset=0.2)
        np.testing.assert_allclose(offset, short[1:], atol=1e-5)
        np.testing.assert_allclose(times, ts[1:], rtol=0, atol=1e-6)
        if model.project:
            fast = [[i * 10, i * 2, 0] for i in range(40)]
            pred = model.predict(t, fast, 20, 0.1, sigma=0)[0]
            vel = np.diff(pred, axis=0) / 0.1
            self.assertTrue((np.linalg.norm(vel[:, [0, 2]], axis=1) <= model.bounds.v_h_max + 1e-3).all())
            self.assertTrue((vel[:, 1] <= model.bounds.v_up_max + 1e-3).all())
            self.assertTrue((vel[:, 1] >= -model.bounds.v_down_max - 1e-3).all())


if __name__ == '__main__':
    unittest.main()
