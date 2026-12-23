"""分析和检测共用的只读外观配置。写入仅由分析设置页处理。"""
import re

from .config_manager import DEFAULT_CONFIG, ensure_config


def valid_color(color):
    return isinstance(color, str) and bool(re.fullmatch(r'#[0-9A-Fa-f]{6}', color))


def appearance():
    cfg = ensure_config()
    colors, names = {}, {}
    for key, defaults in DEFAULT_CONFIG['detection_methods'].items():
        method = cfg['detection_methods'].get(key, {})
        color = method.get('color')
        if key != 'synthetic':
            names[key] = method.get('name') or defaults['name']
        colors[key] = color if valid_color(color) else defaults['color']
    return {'theme': 'light' if cfg.get('theme') == 'light' else 'dark', 'colors': colors, 'names': names}


def register_appearance(app):
    app.context_processor(lambda: {'appearance': appearance()})
    app.add_url_rule('/api/appearance', view_func=appearance)
