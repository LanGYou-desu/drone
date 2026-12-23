/**
 * 检测设置页面
 */

var _platformsData = {};
var _streamNames = window.platformNames;

// ── 加载平台参数（立体+位置）───────────────────

function loadPlatformParams() {
    var pid = document.getElementById('platSelect').value;
    var p = (_platformsData && _platformsData[pid]) ? _platformsData[pid] : {};
    setVal('stereoFocal', p.focal_length_px, 0);
    setVal('stereoBaseline', p.baseline, 1.0);
    setVal('stereoFovH', p.fov_horizontal, 90.0);
    setVal('stereoFovV', p.fov_vertical, 60.0);
    setVal('stereoResW', p.resolution_width, 1920);
    setVal('stereoResH', p.resolution_height, 1080);
    setVal('posX', p.pos_x, 0.0);
    setVal('posY', p.pos_y, 1.5);
    setVal('posZ', p.pos_z, 0.0);
    setVal('posPitch', p.pitch, 0.0);
    setVal('posYaw', p.yaw, 0.0);
    setVal('posRoll', p.roll, 0.0);
}

// ── 分区域保存 ──────────────────────────────────

let cameraList = [];
let scanning = false;
function populateDevices(select, selected = select.value) {
    const options = [new Option(cameraList.length ? '选择摄像头' : '未发现摄像头', '')];
    for (const device of cameraList) {
        const suffix = device.has_path ? '' : ' · 按编号绑定';
        options.push(new Option(device.name + ' · #' + device.index + suffix, device.id));
    }
    if (selected && !cameraList.some(d => d.id === selected)) {
        options.push(new Option('上次选择的设备未连接 · ' + selected.slice(0, 6), selected));
    }
    select.replaceChildren(...options);
    select.value = selected;
}
async function scanCameras() {
    if (scanning || document.hidden) return;
    scanning = true;
    const button = document.getElementById('scanCameras');
    const status = document.getElementById('cameraScanStatus');
    button.disabled = true;
    try {
        const response = await fetch('/api/detection/cameras', {cache: 'no-store'});
        const result = await response.json();
        if (!result.success) throw new Error(result.error);
        if (JSON.stringify(cameraList) !== JSON.stringify(result.devices)) {
            cameraList = result.devices;
            document.querySelectorAll('.camera-picker').forEach(s => populateDevices(s));
        }
        const count = cameraList.length;
        status.textContent = count ? '已发现 ' + count + ' 个本机摄像设备 · 请按平台指定左右目' :
            '未发现摄像设备，连接 USB 摄像头后可刷新。网络流仍可使用。';
    } catch (err) {
        status.textContent = '设备扫描失败 · ' + err.message;
    } finally {
        button.disabled = false;
        scanning = false;
    }
}
document.getElementById('scanCameras').onclick = scanCameras;
document.addEventListener('visibilitychange', scanCameras);
navigator.mediaDevices?.addEventListener('devicechange', scanCameras);
setInterval(scanCameras, 6000);
scanCameras();

function routingHint() {
    const routing = document.getElementById('groupRouting').value;
    document.getElementById('routingHint').textContent = {
        auto: '独立视频按地址区分。共享 HTTP MJPEG 流按帧头区分，多个平台可填写同一地址。',
        field: '读取 HTTP MJPEG 帧头中的平台、左右目、帧号与微秒时间戳。复用双目只填第一个地址。',
        endpoint: '每路视频独占一个地址。双路模式请分别填写左目和右目地址。'
    }[routing];
    for (const row of document.querySelectorAll('.stream-profile-row')) {
        row.querySelector('.field-settings').hidden = routing === 'endpoint' || row.querySelector('.profile-kind').value === 'camera';
        row.querySelector('.profile-b').placeholder = routing === 'endpoint' ? '右目视频地址' : '复用双目留空';
    }
}

function renderStreamProfiles(profiles) {
    const box = document.getElementById('streamProfileRows');
    box.replaceChildren();
    for (const pid of ['visible', 'infrared', 'radar', 'self']) {
        const p = profiles[pid] || {};
        const row = document.createElement('section');
        row.className = 'stream-profile-row';
        row.dataset.platform = pid;
        row.innerHTML = `
            <label class="profile-enabled"><input type="checkbox"><span class="legend-dot" aria-hidden="true"></span><strong></strong><small>${pid}</small></label>
            <div class="profile-fields">
                <div class="profile-options">
                <label>接入方式<select class="profile-kind"><option value="stream">网络视频流</option><option value="camera">USB 摄像头</option></select></label>
                <label>双目布局<select class="profile-mode"><option value="stereo">双路独立 / 字段复用</option><option value="sbs">左右拼接（SBS）</option></select></label>
                <label>检测模型<select class="profile-model"><option value="">跟随全局设置</option></select></label>
                </div>
                <label><span class="first-label">左目或复用流</span><input type="text" class="profile-a" autocomplete="off" placeholder="rtsp:// 或 http(s)://"></label>
                <label>右目地址<input type="text" class="profile-b" autocomplete="off"></label>
                <label><span class="device-label">左目摄像头</span><select class="profile-device-a camera-picker"></select></label>
                <label>右目摄像头<select class="profile-device-b camera-picker"></select></label>
                <details class="field-settings">
                    <summary>帧字段映射</summary>
                    <div class="profile-fields">
                        <label>平台字段名<input type="text" class="profile-field-name" placeholder="platform_id"></label>
                        <label>平台标识值<input type="text" class="profile-field"></label>
                    </div>
                </details>
            </div>`;
        row.querySelector('.profile-enabled strong').textContent = _streamNames[pid];
        const get = cls => row.querySelector('.profile-' + cls);
        const mode = get('mode'), enabled = row.querySelector('input');
        const kind = get('kind');
        kind.value = p.input_source || 'stream';
        mode.value = p.camera_mode || 'stereo';
        populateDevices(get('device-a'), p.device_a || '');
        populateDevices(get('device-b'), p.device_b || '');
        get('a').value = p.source_a || p.source_url || '';
        get('b').value = p.source_b || '';
        get('field-name').value = p.field_name || 'platform_id';
        get('field').value = p.platform_value || pid;
        for (const o of document.getElementById('detModel').options) {
            if (o.value) get('model').add(new Option(o.text, o.value));
        }
        get('model').value = p.model || '';
        enabled.checked = p.enabled === true;
        const update = () => {
            row.querySelector('.profile-fields').hidden = !enabled.checked;
            const usb = kind.value === 'camera', sbs = mode.value === 'sbs';
            get('a').parentElement.hidden = usb;
            get('b').parentElement.hidden = usb || sbs;
            get('device-a').parentElement.hidden = !usb;
            get('device-b').parentElement.hidden = !usb || sbs;
            row.querySelector('.field-settings').hidden = usb || document.getElementById('groupRouting').value === 'endpoint';
            get('a').parentElement.classList.toggle('full', sbs);
            get('device-a').parentElement.classList.toggle('full', sbs);
            mode.options[0].textContent = usb ? '左右独立设备' : '双路独立 / 字段复用';
            row.querySelector('.first-label').textContent = sbs ? '左右拼接流' : '左目或复用流';
            row.querySelector('.device-label').textContent = sbs ? '左右拼接摄像头' : '左目摄像头';
        };
        mode.onchange = enabled.onchange = kind.onchange = update;
        update();
        box.append(row);
    }
    document.getElementById('groupRouting').onchange = routingHint;
    routingHint();
    document.getElementById('saveStreams').disabled = false;
}

function readStreamProfiles() {
    const profiles = {};
    for (const row of document.querySelectorAll('.stream-profile-row')) {
        const pid = row.dataset.platform;
        const val = cls => row.querySelector('.profile-' + cls).value.trim();
        profiles[pid] = {
            enabled: row.querySelector('input').checked, camera_mode: val('mode'),
            input_source: val('kind'), device_a: val('device-a'), device_b: val('device-b'),
            source_a: val('a'), source_b: val('b'),
            field_name: val('field-name') || 'platform_id', platform_value: val('field') || pid,
            model: val('model')
        };
    }
    return profiles;
}

async function saveSection(section) {
    var config = {};
    if (section === 'streamGroup') {
        config.stream_profiles = readStreamProfiles();
        config.stream_routing = document.getElementById('groupRouting').value;
    }
    if (section === 'model') {
        config.model = document.getElementById('detModel').value;
        if (!config.model) {
            showToast('没有可保存的模型，请检查模型文件', true);
            return;
        }
        config.device = document.getElementById('detDevice').value;
        config.input_width = parseInt(document.getElementById('detInputW').value);
        config.input_height = parseInt(document.getElementById('detInputH').value);
    }
    if (section === 'detection') {
        config.confidence_threshold = parseFloat(document.getElementById('detConfidence').value);
        config.nms_threshold = parseFloat(document.getElementById('detNms').value);
        config.frame_interval = parseInt(document.getElementById('detFrameInterval').value);
        config.tracker = document.getElementById('detTracker').value;
        var tc = document.getElementById('detTargetClasses').value.trim();
        if (tc) config.target_classes = tc.split(',').map(function(s){return parseInt(s.trim());}).filter(function(n){return !isNaN(n);});
        else config.target_classes = null;
    }
    if (section === 'platform') {
        var pid = document.getElementById('platSelect').value;
        _platformsData[pid] = {
            focal_length_px: parseFloat(document.getElementById('stereoFocal').value) || 0,
            baseline: parseFloat(document.getElementById('stereoBaseline').value),
            fov_horizontal: parseFloat(document.getElementById('stereoFovH').value),
            fov_vertical: parseFloat(document.getElementById('stereoFovV').value),
            resolution_width: parseInt(document.getElementById('stereoResW').value),
            resolution_height: parseInt(document.getElementById('stereoResH').value),
            pos_x: parseFloat(document.getElementById('posX').value),
            pos_y: parseFloat(document.getElementById('posY').value),
            pos_z: parseFloat(document.getElementById('posZ').value),
            pitch: parseFloat(document.getElementById('posPitch').value),
            yaw: parseFloat(document.getElementById('posYaw').value),
            roll: parseFloat(document.getElementById('posRoll').value),
        };
        config.platforms = { [pid]: _platformsData[pid] };
    }

    try {
        var r = await fetch('/api/detection/config', { method: 'POST', headers: {'Content-Type':'application/json'}, body: JSON.stringify(config) });
        var data = await r.json();
        if (data.success) {
            var names = {streamGroup:'多平台视频流组', model:'模型设置', detection:'检测参数', platform:'平台参数'};
            showToast(names[section] + ' 已保存');
        } else { showToast(data.error || '保存失败', true); }
    } catch (err) { showToast('保存失败', true); }
}

// ── 加载模型列表 ─────────────────────────────────

async function loadModelList() {
    try {
        var r = await fetch('/api/detection/models');
        var data = await r.json();
        var sel = document.getElementById('detModel');
        if (!data.success || !data.models || !data.models.length) {
            sel.innerHTML = '<option value="">无可用模型</option>';
            return;
        }
        sel.replaceChildren(...data.models.map(m =>
            new Option(m.name + ' (' + m.size_mb + ' MB)', m.path)
        ));
    } catch (e) {
        document.getElementById('detModel').innerHTML = '<option value="">加载失败</option>';
    }
}

// ── 加载配置 ─────────────────────────────────────

async function loadConfig() {
    try {
        var r = await fetch('/api/detection/config');
        var data = await r.json();
        var c = (data && data.config) ? data.config : {};
        var d = c.detection || {};
        const model = document.getElementById('detModel');
        if (d.model && ![...model.options].some(option => option.value === d.model)) {
            model.add(new Option('未在列表中找到 · ' + d.model, d.model));
        }
        document.getElementById('groupRouting').value = d.stream_routing || 'auto';
        renderStreamProfiles(d.stream_profiles || {});
        setVal('detModel', d.model);
        setVal('detDevice', d.device);
        setVal('detInputW', d.input_width); setVal('detInputH', d.input_height);
        setVal('detFrameInterval', d.frame_interval); setVal('detTracker', d.tracker);
        if (d.target_classes && d.target_classes.length) {
            setVal('detTargetClasses', d.target_classes.join(','));
        } else if (d.target_classes !== undefined) {
            setVal('detTargetClasses', '');  // null/空数组 → 清空输入框（检测全部）
        }
        if (d.confidence_threshold != null) {
            document.getElementById('detConfidence').value = d.confidence_threshold;
            document.getElementById('confLabel').textContent = d.confidence_threshold.toFixed(2);
        }
        if (d.nms_threshold != null) {
            document.getElementById('detNms').value = d.nms_threshold;
            document.getElementById('nmsLabel').textContent = d.nms_threshold.toFixed(2);
        }
        _platformsData = c.platforms || {};
        loadPlatformParams();
    } catch (e) { showToast('读取配置失败，请刷新重试', true); }
}

function setVal(id, value, def) {
    var el = document.getElementById(id);
    if (el && value != null) el.value = value;
    else if (el && def != null) el.value = def;
}

async function showToast(msg, isError) {
    const { toast } = await import('../common/toast.js');
    if (isError) toast.error(msg);
    else toast.success(msg);
}

// ── 初始化 ──────────────────────────────────────

document.addEventListener('DOMContentLoaded', async function () {
    await loadModelList();       // 先加载模型列表
    await loadConfig();           // 再加载配置（会选中当前模型）
    document.querySelectorAll('.page input[type="range"]').forEach(slider => {
        slider.dispatchEvent(new Event('input'));
    });
    var cs = document.getElementById('detConfidence');
    if (cs) cs.addEventListener('input', function(){document.getElementById('confLabel').textContent = parseFloat(this.value).toFixed(2);});
    var ns = document.getElementById('detNms');
    if (ns) ns.addEventListener('input', function(){document.getElementById('nmsLabel').textContent = parseFloat(this.value).toFixed(2);});
});
