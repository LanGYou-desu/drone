import { toast } from '../common/toast.js';
import { DetectionAPI as api } from './detection.js';
import { createVideoPreview } from './video-preview.js';

const $ = id => document.getElementById(id);
const platforms = window.platformNames;
const platformOrder = ['visible', 'infrared', 'radar', 'self'];
const states = {running: '检测中', paused: '已暂停', stopping: '正在停止', completed: '已结束', error: '检测中断'};
const files = {};
let config, session, group, preview, busy = false, timer, lastFrame;
const active = () => ['running', 'paused', 'stopping'].includes(session?.status);
const channels = () => config.camera_mode === 'sbs' ? ['A'] : ['A', 'B'];
const source = ch => files[ch];

function configure(d) {
    config = d;
    const sbs = d.camera_mode === 'sbs';
    const file = d.input_source === 'file';
    const streams = d.input_source === 'stream';
    $('streamConsole').hidden = !streams;
    $('singleConsole').hidden = streams;
    const base = location.protocol + '//' + location.hostname + ':5000';
    $('recordsLink').href = base + '/data#videoRecordsCard';
    $('groupView').href = base + '/api/video/select?source=video';
    $('groupView').hidden = !d.auto_save;
    $('detectionFooter').hidden = false;
    $('detectionControls').hidden = false;
    $('currentInput').textContent = file ? '导入视频' : '实时视频';
    $('fileInput').hidden = file;
    $('liveInput').hidden = !file;
    $('manageInput').hidden = !streams;
    $('cameraMode').hidden = streams;
    $('cameraMode').value = d.camera_mode;
    $('syncEnabled').checked = d.auto_save;
    $('groupStatus').hidden = !streams;
    $('btnStart').onclick = streams ? DetectionControl.startGroup : DetectionControl.start;
    $('btnPause').onclick = streams ? () => run(() => api.groupControl(group?.status === 'paused' ? 'resume' : 'pause', group?.group_id)) : DetectionControl.pause;
    $('btnStop').onclick = streams ? () => run(() => api.groupControl('stop', group?.group_id)) : DetectionControl.stop;
    if (streams) {
        $('btnStart').querySelector('span').textContent = '启动流组';
        $('btnStop').querySelector('span').textContent = '全部停止';
        return;
    }
    $('sourceHint').textContent = sbs ? '拖入一个左右拼接视频，自动拆分为左目和右目。' :
        '分别拖入起点、帧率和分辨率一致的左右目视频。';
    $('sourceHint').dataset.initial = $('sourceHint').textContent;
    $('detStatus').textContent = file ? '待导入' : '待启动';
    $('groupTotals').textContent = '共 0 个三维点';
    preview = createVideoPreview(sbs, (ch, f) => {
        files[ch] = f;
        resetSession();
        controls();
    });
    $('confidenceSlider').value = d.confidence_threshold ?? 0.2;
    $('confidenceSlider').dispatchEvent(new Event('input'));
    const interval = String(d.frame_interval || 3);
    if (![...$('frameInterval').options].some(o => o.value === interval)) {
        $('frameInterval').add(new Option(interval, interval));
    }
    $('frameInterval').value = interval;
}

function controls() {
    const locked = busy || active();
    document.querySelectorAll('.video-controls input, .video-controls select')
        .forEach(el => el.disabled = locked);
    preview?.lock(locked);
    $('btnStart').disabled = locked || !config || !channels().every(source);
    const canControl = ['running', 'paused'].includes(session?.status);
    $('btnStop').disabled = $('btnPause').disabled = busy || !canControl;
    $('btnPause').querySelector('span').textContent = session?.status === 'paused' ? '继续' : '暂停';
    lockInputs(locked);
    $('btnSave').disabled = locked || !session?.points_3d;
}

function resetSession() {
    session = null;
    lastFrame = null;
    $('sourceHint').textContent = $('sourceHint').dataset.initial;
    $('detStatus').textContent = channels().every(source) ? '已就绪' : '待导入';
    $('detStatus').className = 'badge badge-blue';
    $('progressFill').parentElement.hidden = $('trackDetails').hidden = true;
    $('previewCard').querySelectorAll('.monitor-metrics b').forEach(el => el.textContent = '—');
    $('archiveVideo').disabled = true;
    $('videoSync').textContent = '等待检测';
    $('groupTotals').textContent = '共 0 个三维点';
    $('errorMessage').textContent = '';
    setPlatform($('platformSelect').value);
}

function setPlatform(id) {
    $('previewCard').dataset.platform = id;
    $('detPlatform').textContent = platforms[id];
}

$('confidenceSlider').oninput = e => $('confidenceVal').textContent = e.target.value;
$('platformSelect').onchange = e => { if (!session) setPlatform(e.target.value); };

function showSession(s) {
    session = s;
    controls();
    if (!s) return;
    const live = s.input_source !== 'file';
    $('detStatus').textContent = states[s.status];
    $('detStatus').className = 'badge ' + (s.error ? 'badge-red' : s.status === 'running' ? 'badge-green' : 'badge-blue');
    setPlatform(s.platform_id);
    $('groupTotals').textContent = '共 ' + s.points_3d + ' 个三维点';
    if (active()) $('platformSelect').value = s.platform_id;
    $('detProgress').textContent = live ? '实时采集' : s.total_frames ? Math.round(s.progress * 100) + '%' : '—';
    $('progressFill').parentElement.hidden = live;
    $('progressFill').style.width = (s.progress * 100) + '%';
    $('frameLabel').textContent = live ? '左目帧 / 右目帧' : '当前帧 / 总帧';
    $('detFrames').textContent = s.current_frame_a + ' / ' + (live ? s.current_frame_b : s.total_frames || '—');
    $('skew').textContent = s.skew_ms + ' ms / ' + s.skipped_pairs;
    $('detTrackCount').textContent = s.track_count;
    $('det3DPoints').textContent = s.points_3d;
    $('detDuration').textContent = s.duration.toFixed(1) + ' s';
    $('errorMessage').textContent = s.error || s.sync_error;
    $('archiveVideo').disabled = !s.points_3d;
    $('videoSync').textContent = !s.auto_save ? '自动同步已关闭' : s.synced_points ?
        '目标 #' + s.primary_id + ' · 已同步 ' + s.synced_points + ' 点' : active() ? '等待双目定位' : '无可同步的三维点';
    $('trackDetails').hidden = !s.track_count;
    if (!live && s.current_frame_a) $('sourceHint').textContent = '检测画面 · ' +
        (s.camera_mode === 'sbs' ? '左右拼接' : '双目双路');
    $('resultInfo').textContent = '目标 #' + s.primary_id + ' · 归档前将备份原平台数据' + (live ? '，实时流保留最近 600 点' : '');
    const key = s.session_id + '-' + s.current_frame_a;
    if (key === lastFrame) return;
    lastFrame = key;
    for (const ch of ['A', 'B']) {
        const img = $('img' + ch);
        img.hidden = !s.current_frame_a;
        if (s.current_frame_a) img.src = api.previewUrl(ch.toLowerCase(), s.session_id) + '&t=' + s.current_frame_a;
        else img.removeAttribute('src');
    }
    preview?.setDetection(!!s.current_frame_a);
    api.tracks('summary', s.session_id).then(({tracks}) => {
        if (lastFrame !== key) return;
        const list = $('trackList');
        list.replaceChildren();
        for (const track of tracks.filter(t => t.is_active || t.track_id === s.primary_id).slice(0, 30)) {
            const row = document.createElement('div');
            row.className = 'stat-row';
            row.textContent = '#' + track.track_id + ' ' + track.class_name +
                (track.track_id === s.primary_id ? ' · 主目标' : '') + ' · ' +
                Math.round(track.confidence_avg * 100) + '% · ' + track.point_count + ' 个三维点';
            list.append(row);
        }
        if (!list.childElementCount) list.textContent = '暂无目标';
    }).catch(() => { $('trackList').textContent = '目标列表暂不可用'; });
}

const routes = {auto: '自动识别', endpoint: '固定地址', field: '逐帧字段'};
const isLive = s => ['running', 'paused', 'stopping'].includes(s.status);
const monitors = new Map();

async function archive(id, name, button) {
    button.disabled = true;
    try {
        const r = await fetch('/api/detection/archive', {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session_id: id})
        });
        const result = await r.json();
        if (!result.success) throw new Error(result.error);
        toast.success(name + '已保存 ' + result.records.length + ' 条轨迹，共 ' + result.count + ' 点');
    } catch (err) { toast.error(err.message); }
    finally { button.disabled = false; }
}

function renderMonitor(s) {
    const pid = s.platform_id;
    if (!monitors.has(pid)) {
        const el = $('platformCard').content.firstElementChild.cloneNode(true);
        el.dataset.platform = pid;
        el.querySelector('.platform-name').textContent = platforms[pid];
        $('groupPlatformList').append(el);
        monitors.set(pid, el);
    }
    const el = monitors.get(pid);
    const find = cls => el.querySelector('.monitor-' + cls);
    const tag = find('state');
    tag.textContent = s.status === 'running' && !s.paired ? '正在连接' : states[s.status] || '待启动';
    tag.className = 'monitor-state badge ' + (s.status === 'running' && s.paired ? 'badge-green' :
        s.status === 'error' ? 'badge-red' : 'badge-blue');
    const route = s.input_source === 'camera' ? 'USB 摄像头' : '网络流 · ' + routes[s.routing_mode || config.stream_routing || 'auto'];
    find('meta').textContent = (s.camera_mode === 'sbs' ? '左右拼接' : '双目双路') + '  ·  ' + route +
        (s.duration ? '  ·  ' + s.duration.toFixed(1) + ' s' : '');
    const metrics = s.session_id ? [s.current_frame_a + ' / ' + s.current_frame_b, s.skew_ms + ' ms',
        s.skipped_pairs + ' / ' + s.rejected, s.track_count, s.points_3d] : [];
    el.querySelectorAll('b').forEach((b, i) => b.textContent = metrics[i] ?? '—');
    find('error').textContent = s.error || s.sync_error || '';
    find('sync').textContent = !config.auto_save ? '同步已关闭' :
        s.synced_points ? '已同步 ' + s.synced_points + ' 点' : '等待双目定位';
    const save = find('save'), pause = find('pause'), stop = find('stop');
    save.disabled = !s.points_3d || busy;
    save.onclick = () => archive(s.session_id, platforms[pid], save);
    stop.disabled = pause.disabled = busy || !['running', 'paused'].includes(s.status);
    pause.textContent = s.status === 'paused' ? '继续' : '暂停';
    const control = action => run(async () => {
        const r = await api.control(action, s.session_id);
        return r.success ? api.groupStatus(s.group_id) : r;
    });
    pause.onclick = () => control(s.status === 'paused' ? 'resume' : 'pause');
    stop.onclick = () => control('stop');
    const frameKey = s.session_id + '-' + s.paired;
    if (el.dataset.frame === frameKey) return;
    el.dataset.frame = frameKey;
    el.querySelectorAll('img').forEach((img, i) => {
        if (!s.paired) {
            img.hidden = true;
            img.removeAttribute('src');
            return;
        }
        img.onload = () => img.hidden = false;
        img.onerror = () => img.hidden = true;
        img.src = api.previewUrl(i ? 'b' : 'a', s.session_id) + '&t=' + s.paired;
    });
}

function showGroup(g) {
    const configured = Object.entries(config.stream_profiles || {}).filter(([, p]) => p.enabled);
    if (g && !g.sessions.some(isLive) && (g.sessions.length !== configured.length ||
        configured.some(([pid, p]) => !g.sessions.some(s => s.platform_id === pid && s.camera_mode === p.camera_mode && s.input_source === p.input_source)))) {
        g = null;
    }
    group = g;
    const sessions = g?.sessions || configured.map(([platform_id, p]) => ({...p, platform_id}));
    sessions.sort((a,b) => platformOrder.indexOf(a.platform_id) - platformOrder.indexOf(b.platform_id));
    for (const [pid, el] of monitors) {
        if (!sessions.some(s => s.platform_id === pid)) {
            el.remove();
            monitors.delete(pid);
        }
    }
    sessions.forEach(renderMonitor);
    const running = sessions.filter(s => s.status === 'running').length;
    const paused = sessions.filter(s => s.status === 'paused').length;
    const errors = sessions.filter(s => s.status === 'error').length;
    $('groupStatus').textContent = sessions.length + ' 个平台 · ' + running + ' 运行' +
        (paused ? ' · ' + paused + ' 暂停' : '') + (errors ? ' · ' + errors + ' 异常' : '');
    $('groupTotals').textContent = '共 ' + sessions.reduce((sum, s) => sum + (s.points_3d || 0), 0) +
        ' 个三维点';
    const incomplete = !configured.length || configured.some(([,p]) => !p.configured);
    $('groupMessage').textContent = incomplete ? '请在“管理流组”中启用平台，并填写网络地址或选择摄像头。' : '';
    lockInputs(busy || sessions.some(isLive));
    $('btnStart').disabled = busy || sessions.some(isLive) || incomplete;
    $('btnPause').disabled = busy || !(running || paused);
    $('btnPause').querySelector('span').textContent = running || !paused ? '全部暂停' : '全部继续';
    $('btnStop').disabled = busy || !(running || paused);
}

async function poll() {
    try {
        if (group || config?.input_source === 'stream') {
            const data = await api.groupStatus();
            if (!busy) showGroup(data.group);
        } else {
            const data = await api.status();
            const s = data.session;
            if (s && !isLive(s) && Object.keys(files).length && s.session_id !== session?.session_id) return;
            if (!busy) showSession(s && (isLive(s) || (s.input_source === config.input_source &&
                s.camera_mode === config.camera_mode)) ? s : null);
        }
    } catch {
        $(config?.input_source === 'stream' ? 'groupMessage' : 'errorMessage').textContent = '状态连接中断，正在重试…';
    }
    if ((active() || ['running', 'paused', 'stopping'].includes(group?.status) || config?.input_source === 'stream') && !busy) timer = setTimeout(poll, 650);
}

async function run(action, starting = false) {
    clearTimeout(timer);
    busy = true;
    if (config.input_source === 'stream') showGroup(group); else controls();
    try {
        const result = await action();
        if (!result.success) throw new Error(result.error);
        if (result.session) {
            if (starting && result.session.auto_save) document.cookie = 'trajectory_source=video; Path=/; SameSite=Lax';
            showSession(result.session);
        }
        if (result.group) {
            if (starting && result.group.sessions.some(s => s.auto_save)) document.cookie = 'trajectory_source=video; Path=/; SameSite=Lax';
            showGroup(result.group);
        }
    } catch (err) {
        toast.error(err.message);
    } finally {
        busy = false;
        if (config.input_source === 'stream') showGroup(group); else controls();
        timer = setTimeout(poll, 300);
    }
}

window.DetectionControl = {
    start: () => run(() => api.start(source('A'), channels().length === 2 ? source('B') : undefined, {
        input_source: config.input_source, camera_mode: config.camera_mode,
        platform_id: $('platformSelect').value, confidence_threshold: Number($('confidenceSlider').value),
        frame_interval: Number($('frameInterval').value)
    }), true),
    pause: () => run(() => api.control(session.status === 'paused' ? 'resume' : 'pause', session.session_id)),
    stop: () => run(() => api.control('stop', session.session_id)),
    startGroup: () => run(() => api.groupStart(), true),
    async saveResults() {
        $('btnSave').disabled = true;
        try {
            const result = await api.saveResults(session.session_id);
            if (!result.success) throw new Error(result.error);
            toast.success('已归档至' + platforms[result.platform] + '平台');
        } catch (err) {
            toast.error(err.message);
            controls();
        }
    }
};

function lockInputs(locked) {
    $('fileInput').disabled = $('liveInput').disabled = busy;
    for (const id of ['cameraMode', 'syncEnabled']) {
        $(id).disabled = locked;
        $(id).title = locked ? '停止检测后可更改输入与同步选项' : '';
    }
}

const switchDialog = $('switchDialog');
function switchSource() {
    if (busy) return;
    const streams = config.input_source === 'stream';
    const patch = {input_source: streams ? 'file' : 'stream'};
    const task = streams ? group : session;
    if (!task || !isLive(task)) return changeInput(patch);

    const id = streams ? task.group_id : task.session_id;
    $('switchTitle').textContent = streams ? '停止流组并切换到导入视频？' : '停止检测并切换到实时视频？';
    $('switchDescription').textContent = (streams ?
        '所有正在运行或暂停的平台都会停止采集。' :
        '当前文件检测将结束，返回时需要重新选择视频。') +
        '切换不会自动归档轨迹。如需保留，请先取消并点击“保存本次轨迹”。';
    switchDialog.returnValue = '';
    switchDialog.onclose = () => {
        if (switchDialog.returnValue === 'switch') changeInput(patch, id);
    };
    switchDialog.showModal();
}

async function stopForSwitch(id) {
    const streams = config.input_source === 'stream';
    const current = streams ? group : session;
    if (!current || id !== (streams ? current.group_id : current.session_id)) {
        throw new Error('检测任务已变更，请重新确认切换');
    }
    if (!isLive(current)) return;
    $('currentInput').textContent = '正在停止…';
    if (current.status !== 'stopping') {
        const result = streams ? await api.groupControl('stop', id) : await api.control('stop', id);
        if (!result.success) throw new Error(result.error);
    }
    // 停止请求是异步的，等原任务释放设备后才能写入新模式。
    const deadline = Date.now() + 15000;
    while (Date.now() < deadline) {
        await new Promise(resolve => setTimeout(resolve, 200));
        const result = streams ? await api.groupStatus(id) : await api.status(id);
        if (!result.success) throw new Error(result.error);
        const task = streams ? result.group : result.session;
        if (!task || !isLive(task)) return;
    }
    throw new Error('检测仍在停止中，输入方式未更改，请稍后重试');
}

async function changeInput(patch, stopId) {
    if (busy || (!stopId && (active() || group?.sessions.some(isLive)))) return;
    busy = true;
    clearTimeout(timer);
    if (config.input_source === 'stream') showGroup(group); else controls();
    try {
        if (stopId) await stopForSwitch(stopId);
        const result = await api.saveConfig(patch);
        if (!result.success) throw new Error(result.error);
        if ('auto_save' in patch) {
            config.auto_save = patch.auto_save;
            $('groupView').hidden = !config.auto_save;
            toast.success(config.auto_save ? '下次检测将自动同步' : '下次检测仅在本机记录');
        } else {
            location.reload();
            return;
        }
    } catch (err) {
        $('currentInput').textContent = config.input_source === 'file' ? '导入视频' : '实时视频';
        $('cameraMode').value = config.camera_mode;
        $('syncEnabled').checked = config.auto_save;
        toast.error(err.message);
    }
    busy = false;
    if (config.input_source === 'stream') showGroup(group); else controls();
    timer = setTimeout(poll, 300);
}

$('fileInput').onclick = $('liveInput').onclick = switchSource;
$('cameraMode').onchange = e => changeInput({camera_mode: e.target.value});
$('syncEnabled').onchange = e => changeInput({auto_save: e.target.checked});

try {
    const {config: settings} = await api.getConfig();
    configure(settings.detection);
    await poll();
} catch {
    toast.error('无法读取检测配置，请刷新重试');
}

$('archiveVideo').onclick = () => archive(session.session_id, platforms[session.platform_id], $('archiveVideo'));
