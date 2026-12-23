/**
 * Predict Page — 轨迹预测 + 3D 预览 + 动画播放
 */
import { toast } from '../common/toast.js';
import { lerp } from '../common/utils.js';
import { buildAxes, getSceneBackground, getFogColor, getGridColor, buildLights } from '../common/three-utils.js';
import { bindWASD, bindCoordTooltip, bindResize, bindViewerPanels } from '../common/three-input.js';

const { methodsData } = window._PAGE_DATA_ || {};
const detectionMethods = methodsData || {};

let scene, camera, renderer, controls, THREE, CSS2DObject;
let lines = {}, predLines = {};
let movingSpheres = {};
let animActive = false, animId = null, animSpeed = 1.0;
let animElapsed = 0;
let animRange = { start: 0, end: 0 };
const PREDICT_KEY = 'predictedData';

// 会话中的结果只对当前数据版本有效。
const $ = id => document.getElementById(id);
const { revision } = window._PAGE_DATA_;
const platform = $('predictPlatform');
const mode = $('forecastMode');
const slider = $('numPointsSlider');
const stepInput = $('timeStep');
const { panels, compact } = bindViewerPanels();
let predictedData = {};
let tracks = {};
let predictionStart = null;
let ready = false;
let lastRequest = '';

function requestKey() {
    return JSON.stringify([platform.value, mode.value, Number(slider.value), Number(stepInput.value)]);
}

function restorePredictions() {
    try {
        if (sessionStorage.getItem('predictionRevision') !== revision) return;
        const saved = JSON.parse(sessionStorage.getItem(PREDICT_KEY));
        if (!saved || !Object.keys(saved).length) return;
        for (const [id, pred] of Object.entries(saved)) {
            if (!detectionMethods[id] || !Array.isArray(pred.pred_times)
                || pred.pred_times.length < 2 || !pred.pred_times.every(Number.isFinite)
                || pred.prediction?.length !== pred.pred_times.length
                || !pred.prediction.every(p => p.length === 3 && p.every(Number.isFinite))) return;
        }
        lastRequest = sessionStorage.getItem('predictionRequest');
        if (!lastRequest) return;
        predictedData = saved;
        mode.value = sessionStorage.getItem('predictionMode') || 'auto';
        platform.value = sessionStorage.getItem('predictionPlatform') || 'all';
    } catch { /* 浏览器可能禁用存储 */ }
}

function savePredictedData() {
    try {
        sessionStorage.setItem(PREDICT_KEY, JSON.stringify(predictedData));
        sessionStorage.setItem('predictionRequest', lastRequest);
        sessionStorage.setItem('predictionPlatform', platform.value);
        sessionStorage.setItem('predictionMode', mode.value);
        sessionStorage.setItem('predictionRevision', revision);
    } catch { /* 无持久化时继续本次预览 */ }
}

// ═══════════════════════════ 3D 场景 ═══════════════════════════

async function initViewer() {
    THREE = await import('three');
    const { OrbitControls } = await import('three/addons/controls/OrbitControls.js');
    const css = await import('three/addons/renderers/CSS2DRenderer.js');
    CSS2DObject = css.CSS2DObject;

    const container = document.getElementById('predictViewer');
    const W = container.clientWidth, H = container.clientHeight;

    scene = new THREE.Scene();
    scene.background = new THREE.Color(getSceneBackground());
    scene.fog = new THREE.Fog(getFogColor(), 30, 120);

    camera = new THREE.PerspectiveCamera(50, W / H, 0.1, 500);
    camera.position.set(12, 7, 14);
    camera.lookAt(4, 2, 4);

    renderer = new THREE.WebGLRenderer({ antialias: true });
    renderer.setSize(W, H);
    renderer.setPixelRatio(Math.min(devicePixelRatio, 2));
    renderer.shadowMap.enabled = true;
    renderer.shadowMap.type = THREE.PCFSoftShadowMap;
    renderer.toneMapping = THREE.ACESFilmicToneMapping;

    renderer.toneMappingExposure = 1.2;
    container.appendChild(renderer.domElement);

    const labelRenderer = new css.CSS2DRenderer();
    labelRenderer.setSize(W, H);
    labelRenderer.domElement.style.cssText = 'position:absolute;top:0;pointer-events:none;';
    container.appendChild(labelRenderer.domElement);

    controls = new OrbitControls(camera, renderer.domElement);
    controls.enableDamping = true;
    controls.target.set(4, 2, 4);
    controls.minDistance = 1;
    controls.maxDistance = 200;
    controls.autoRotate = false;

    // 地面（与总览一致）
    const gGeo = new THREE.PlaneGeometry(200, 200);
    const gMat = new THREE.MeshStandardMaterial({ color: getSceneBackground(), roughness: 0.95, metalness: 0.2, transparent: true, opacity: 0.6 });
    const plane = new THREE.Mesh(gGeo, gMat);
    plane.rotation.x = -Math.PI / 2;
    plane.position.y = -0.55;
    plane.receiveShadow = true;
    scene.add(plane);

    // 网格
    const gc = getGridColor();
    const grid = new THREE.GridHelper(100, 20, gc.main, gc.sub);
    grid.position.y = -0.5;
    scene.add(grid);

    buildAxes(scene, CSS2DObject);
    buildLights(scene);
    buildRiskZone(window._PAGE_DATA_ && window._PAGE_DATA_.zone);

    function loop() {
        requestAnimationFrame(loop);
        controls.update();
        renderer.render(scene, camera);
        labelRenderer.render(scene, camera);
    }
    loop();

    bindResize(camera, renderer, labelRenderer, fitCameraToData);
    bindWASD(camera, controls, () => (window._PAGE_DATA_ && window._PAGE_DATA_.cameraSpeed) || 0.12);
    bindCoordTooltip(renderer, camera, lines, predLines, 'coordTooltip');
    document.addEventListener('keydown', e => {
        if (e.code === 'Space' && e.target === document.body) {
            e.preventDefault();
            togglePlay();
        }
    });

    drawTrails();
}

function fitCameraToData() {
    if (!controls) return;
    const box = new THREE.Box3();
    for (const track of Object.values(tracks)) {
        for (const point of track.points) box.expandByPoint(new THREE.Vector3(...point));
    }
    if (box.isEmpty()) return;
    const center = box.getCenter(new THREE.Vector3());
    const size = box.getSize(new THREE.Vector3());
    const radius = Math.max(size.length() / 2, 3);
    const distance = radius * 1.15 / (Math.sin(camera.fov * Math.PI / 360) * Math.min(1, camera.aspect));
    controls.target.copy(center);
    controls.maxDistance = Math.max(200, distance * 3);
    camera.far = Math.max(500, distance * 5);
    camera.updateProjectionMatrix();
    scene.fog.near = distance + radius;
    scene.fog.far = scene.fog.near * 2;
    camera.position.set(1, 0.65, 1.25).normalize().multiplyScalar(distance).add(center);
    controls.update();
}

function drawPrediction(mid, pred, showLabel) {
    const color = showLabel ? 0xffaf48 : detectionMethods[mid].color;
    const pts = pred.prediction.map(p => new THREE.Vector3(...p));
    // 异步平台需要显示从末次观测到公共时间起点的衔接段。
    const history = detectionMethods[mid].points;
    const path = pred.start_offset_s > 0 && history.length
        ? [new THREE.Vector3(...history.at(-1)), ...pts] : pts;
    const line = new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(path),
        new THREE.LineDashedMaterial({ color, dashSize: 0.42, gapSize: 0.2 })
    );
    line.computeLineDistances();
    const points = new THREE.Group();
    const mat = new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.5 });
    const geometry = new THREE.SphereGeometry(0.09, 10, 10);
    pts.forEach((p, idx) => {
        const sphere = new THREE.Mesh(geometry, mat);
        sphere.position.copy(p);
        sphere.userData = { ts: pred.pred_times, idx };
        points.add(sphere);
    });
    scene.add(line, points);
    predLines[mid] = { line, points };
    if (showLabel) {
        const div = document.createElement('div');
        const duration = pred.pred_times.at(-1) - pred.pred_times[0];
        div.textContent = detectionMethods[mid].name + ' · 预测终点 +' + duration.toFixed(2) + ' s';
        div.style.cssText = 'color:#ffd59b;font-size:11px;background:#302415ed;padding:3px 8px;border-radius:6px;white-space:nowrap;margin-top:-24px';
        const label = new CSS2DObject(div);
        label.position.copy(pts.at(-1));
        scene.add(label);
        predLines[mid].label = label;
    }
}

// 起点标记
let startMarkers = {};

const RECON_COLOR = detectionMethods.synthetic?.color || '#4fc3f7';

/** 综合轨迹（重建结果）: 青色管状体，与总览保持一致 */
function buildReconTrail(points, radius = 0.1, opacity = 1) {
    if (!points || points.length < 2) return null;
    const curve = new THREE.CatmullRomCurve3(points.map(p => new THREE.Vector3(p[0], p[1], p[2])));
    const segs = Math.max(150, points.length * 5);
    const group = new THREE.Group();
    group.add(new THREE.Mesh(
        new THREE.TubeGeometry(curve, segs, radius, 12, false),
        new THREE.MeshStandardMaterial({
            color: RECON_COLOR, emissive: RECON_COLOR, emissiveIntensity: 0.32,
            roughness: 0.45, metalness: 0.05, transparent: opacity < 1, opacity,
        }),
    ));
    group.add(new THREE.Line(
        new THREE.BufferGeometry().setFromPoints(curve.getPoints(segs)),
        new THREE.LineBasicMaterial({
            color: RECON_COLOR, transparent: true, opacity: 0.25 * opacity,
            blending: THREE.AdditiveBlending, depthWrite: false,
        }),
    ));
    return group;
}

/** 防护区（圆柱）: 与总览一致的红色细环 + 半透明侧壁 */
function buildRiskZone(zone) {
    if (!zone || !Array.isArray(zone.center) || zone.center.length !== 3) return;
    const [cx, cy, cz] = zone.center;
    const radius = Number(zone.radius) || 4;
    const y0 = Number(zone.y_min ?? 0);
    const y1 = Number(zone.y_max ?? (y0 + 20));
    const height = Math.max(y1 - y0, 1);
    const color = 0xff6b6b;
    const group = new THREE.Group();

    const wall = new THREE.Mesh(
        new THREE.CylinderGeometry(radius, radius, height, 48, 1, true),
        new THREE.MeshBasicMaterial({
            color, transparent: true, opacity: 0.02, side: THREE.DoubleSide, depthWrite: false,
        }),
    );
    wall.position.set(cx, y0 + height / 2, cz);
    group.add(wall);

    for (const y of [y0, y1]) {
        const ring = new THREE.Mesh(
            new THREE.RingGeometry(Math.max(radius - 0.03, 0.05), radius, 64),
            new THREE.MeshBasicMaterial({
                color, transparent: true, opacity: 0.45, side: THREE.DoubleSide, depthWrite: false,
            }),
        );
        ring.rotation.x = -Math.PI / 2;
        ring.position.set(cx, y, cz);
        group.add(ring);
    }

    for (let i = 0; i < 8; i++) {
        const a = (i * Math.PI) / 4;
        const g = new THREE.BufferGeometry().setFromPoints([
            new THREE.Vector3(cx + radius * Math.cos(a), y0, cz + radius * Math.sin(a)),
            new THREE.Vector3(cx + radius * Math.cos(a), y1, cz + radius * Math.sin(a)),
        ]);
        group.add(new THREE.Line(g, new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.22 })));
    }

    scene.add(group);
    const div = document.createElement('div');
    div.textContent = '防护区';
    div.style.cssText = 'color:#ffb3b3;font-size:10px;font-weight:600;background:rgba(0,0,0,0.65);'
        + 'padding:2px 8px;border-radius:10px;white-space:nowrap;';
    const label = new CSS2DObject(div);
    label.position.set(cx, y1, cz);
    scene.add(label);
}

function drawTrails() {
    for (const id in lines) { removeObj(lines[id]); delete lines[id]; }
    for (const id in predLines) { removeObj(predLines[id]); delete predLines[id]; }
    for (const id in startMarkers) { scene.remove(startMarkers[id]); delete startMarkers[id]; }

    for (const [id, data] of Object.entries(detectionMethods)) {
        if (!data.visible || !data.points || data.points.length < 2) continue;
        const isRecon = id === 'synthetic';
        const color = isRecon ? RECON_COLOR : data.color;

        let line;
        if (isRecon) {
            line = buildReconTrail(data.points);
        } else {
            const curve = new THREE.CatmullRomCurve3(data.points.map(p => new THREE.Vector3(p[0], p[1], p[2])));
            line = new THREE.Line(
                new THREE.BufferGeometry().setFromPoints(curve.getPoints(100)),
                new THREE.LineBasicMaterial({ color, transparent: true, opacity: 0.45 }),
            );
        }
        if (line) scene.add(line);

        // 观测点：点云较密时按间隔抽样、缩小半径，突出综合轨迹
        const every = isRecon ? (data.points.length > 120 ? 2 : 1) : 4;
        const size = isRecon ? 0.07 : 0.03;
        const grp = new THREE.Group();
        const mat = new THREE.MeshStandardMaterial({
            color, emissive: color, emissiveIntensity: isRecon ? 0.3 : 0.1,
            roughness: 0.35, transparent: !isRecon, opacity: isRecon ? 1 : 0.4,
        });
        const geometry = new THREE.SphereGeometry(size, 10, 10);
        data.points.forEach((p, i) => {
            if (i % every) return;
            const s = new THREE.Mesh(geometry, mat);
            s.position.set(p[0], p[1], p[2]);
            s.userData = { pts: data.points, ts: data.timestamps, idx: i };
            grp.add(s);
        });
        scene.add(grp);
        lines[id] = { line, points: grp };

        // 仅综合轨迹标注起终点，避免多平台标签重叠
        if (isRecon) {
            const div = document.createElement('div');
            div.textContent = '重建起点';
            div.style.cssText = 'color:#fff;font-size:10px;font-weight:600;background:rgba(0,0,0,0.7);'
                + 'padding:2px 8px;border-radius:10px;white-space:nowrap;';
            const label = new CSS2DObject(div);
            label.position.set(data.points[0][0], data.points[0][1], data.points[0][2]);
            scene.add(label);
            startMarkers[id] = label;
        }
    }
}

function removeObj(obj) {
    const resources = new Set();
    for (const root of Object.values(obj)) {
        if (!root) continue;
        scene.remove(root);
        root.traverse(child => {
            if (child.geometry) resources.add(child.geometry);
            if (child.material) resources.add(child.material);
        });
    }
    resources.forEach(item => item.dispose());
}

const reasons = {
    selected: '手动选择', disabled: '模型已关闭', short_history: '历史少于 5 点',
    unavailable: '模型不可用', inference_failed: '模型推理异常',
};

function describe(pred) {
    const n = pred.pred_times.length - 1;
    if (pred.source === 'linear') return n + ' 点 · 线性外推 · ' + (reasons[pred.fallback_reason] || '无模型评分');
    if (pred.source === 'weighted') return n + ' 点 · 加权合成';
    const score = pred.confidence?.at(-1);
    return n + ' 点 · KinFlow' + (score != null ? ' · 末端 ' + score.toFixed(2) : '');
}

function renderResults() {
    pauseAnim();
    for (const obj of Object.values(predLines)) removeObj(obj);
    for (const id in predLines) delete predLines[id];
    for (const sphere of Object.values(movingSpheres)) removeObj({ sphere });
    movingSpheres = {};
    tracks = {};
    const ids = Object.keys(predictedData).filter(id => detectionMethods[id]?.visible);
    const primary = ids.includes('synthetic') ? 'synthetic' : ids[0];
    predictionStart = primary ? predictedData[primary].pred_times[0] : null;
    let min = Infinity, max = -Infinity;
    for (const [id, data] of Object.entries(detectionMethods)) {
        if (!data.visible) continue;
        const pred = predictedData[id];
        const points = [...data.points], times = [...data.timestamps];
        $('pred-' + id).textContent = pred ? describe(pred) : '';
        if (pred) {
            const skip = times.at(-1) === pred.pred_times[0] ? 1 : 0;
            points.push(...pred.prediction.slice(skip));
            times.push(...pred.pred_times.slice(skip));
            if (controls) drawPrediction(id, pred, id === primary);
        }
        if (times.length < 2) continue;
        min = Math.min(min, times[0]);
        max = Math.max(max, times.at(-1));
        tracks[id] = { points, times, fields: $('stat-' + id).querySelectorAll('b') };
    }
    animRange = min < max ? { start: min, end: max } : { start: 0, end: 0 };
    $('jumpBtn').disabled = predictionStart === null;
    $('playBtn').disabled = $('animProgress').disabled = !(min < max);
    $('animEndLabel').textContent = (animRange.end - animRange.start).toFixed(2) + 's';
    const results = Object.values(predictedData);
    const models = results.filter(p => p.source === 'kinflow');
    const notes = [];
    if (models.length) {
        const horizon = models[0].model_horizon_s;
        const extended = models.some(p => p.start_offset_s + p.pred_times.at(-1) - p.pred_times[0] > horizon + 1e-6);
        notes.push('模型覆盖观测后 ' + horizon.toFixed(2) + ' 秒' + (extended ? '，超出部分为运动外推' : ''));
        notes.push('末端评分仅反映时长衰减');
    }
    const linear = results.filter(p => p.source === 'linear');
    if (linear.length) notes.push(linear.length + ' 路采用线性外推，无置信度');
    if (results.length && !ids.length) notes.push('结果平台已隐藏，可在总览中开启');
    $('confidenceHint').dataset.summary = notes.join('。');
    updateSummary();
    fitCameraToData();
    seek(predictionStart === null ? 0 : predictionStart - animRange.start);
}

async function runPrediction(event) {
    event.preventDefault();
    if (!ready || $('predictBtn').disabled) return;
    const btn = $('predictBtn');
    const original = btn.innerHTML;
    const isAll = platform.value === 'all';
    const body = { mode: mode.value, num_points: Number(slider.value), time_step: Number(stepInput.value) };
    if (!isAll) body.method_id = platform.value;
    const inputs = [btn, platform, mode, stepInput, slider];
    inputs.forEach(el => el.disabled = true);
    btn.textContent = '正在预测…';
    try {
        const resp = await fetch(isAll ? '/api/predict_all' : '/api/predict', {
            method: 'POST', headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        const result = await resp.json();
        if (!resp.ok || !result.success) throw new Error(result.error || '暂时无法预测');
        if (result.history) {
            if (Object.keys(result.history).sort().join() !== Object.keys(detectionMethods).sort().join()) {
                throw new Error('输入平台已切换，请刷新后预测');
            }
            Object.assign(detectionMethods, result.history);
            for (const [id, m] of Object.entries(detectionMethods)) {
                const label = document.querySelector('#stat-' + id + ' header span:last-child');
                if (label) label.textContent = m.points.length + ' 点';
            }
            delete result.history;
        }
        predictedData = isAll ? result.results : { [platform.value]: result };
        lastRequest = requestKey();
        renderResults();
        savePredictedData();
        if (compact.matches) panels.forEach(panel => panel.open = false);
        toast.success(predictionStart === null ? '预测完成，所选平台已隐藏' : '预测完成，已定位到预测起点');
    } catch (e) {
        toast.error('预测失败 · ' + e.message);
    } finally {
        inputs.forEach(el => el.disabled = false);
        btn.innerHTML = original;
    }
}

function makeGlowSphere(color) {
    const g = new THREE.Group();
    g.add(new THREE.Mesh(
        new THREE.SphereGeometry(0.15, 16, 16),
        new THREE.MeshStandardMaterial({ color, emissive: color, emissiveIntensity: 0.8, roughness: 0.2 })));
    g.add(new THREE.Mesh(
        new THREE.SphereGeometry(0.3, 12, 12),
        new THREE.MeshBasicMaterial({ color, transparent: true, opacity: 0.2, blending: THREE.AdditiveBlending, depthWrite: false })));
    return g;
}

// 播放和拖动共用同一条时间轴，进度始终以首帧为零点。
function seek(elapsed) {
    const duration = animRange.end - animRange.start;
    animElapsed = Math.max(0, Math.min(elapsed, duration));
    const ts = animRange.start + animElapsed;
    const progress = duration ? animElapsed * 100 / duration : 0;
    $('animProgress').value = progress;
    $('animProgress').style.setProperty('--progress', progress + '%');
    $('animTimeLabel').textContent = animElapsed.toFixed(2) + 's';
    for (const [id, { points, times, fields }] of Object.entries(tracks)) {
        const active = ts >= times[0] - 1e-6 && ts <= times.at(-1) + 1e-6;
        if (!active) {
            if (movingSpheres[id]) movingSpheres[id].visible = false;
            fields.forEach(field => field.textContent = '—');
            continue;
        }
        const pos = lerp(points, times, ts);
        if (controls) {
            if (!movingSpheres[id]) {
                movingSpheres[id] = makeGlowSphere(detectionMethods[id].color);
                scene.add(movingSpheres[id]);
            }
            movingSpheres[id].position.set(...pos);
            movingSpheres[id].visible = true;
        }
        const t0 = Math.max(times[0], ts - 0.1);
        const t1 = Math.min(times.at(-1), Math.max(ts, t0 + 0.1));
        const prev = lerp(points, times, t0);
        const next = lerp(points, times, t1);
        const dx = next[0] - prev[0], dz = next[2] - prev[2];
        const speed = Math.hypot(dx, dz) / (t1 - t0);
        fields[0].textContent = speed.toFixed(1) + ' m/s';
        fields[1].textContent = pos[1].toFixed(1) + ' m';
        fields[2].textContent = speed < 0.01 ? '—' : (Math.atan2(dz, dx) * 180 / Math.PI).toFixed(0) + '°';
    }
}

function pauseAnim() {
    cancelAnimationFrame(animId);
    animActive = false;
    $('playBtn').children[0].hidden = false;
    $('playBtn').children[1].hidden = true;
}

function togglePlay() {
    if (animActive) return pauseAnim();
    if (!ready || $('playBtn').disabled) return;
    const duration = animRange.end - animRange.start;
    if (animElapsed >= duration) seek(0);
    animActive = true;
    $('playBtn').children[0].hidden = true;
    $('playBtn').children[1].hidden = false;
    let last = performance.now();
    function frame(now) {
        seek(animElapsed + Math.max(0, now - last) * animSpeed / 1000);
        last = now;
        if (animElapsed >= duration) pauseAnim();
        else animId = requestAnimationFrame(frame);
    }
    animId = requestAnimationFrame(frame);
}

function updateSummary() {
    const hint = $('confidenceHint');
    hint.textContent = lastRequest && lastRequest !== requestKey()
        ? '参数已更改，图中仍为上次结果。请重新预测。'
        : hint.dataset.summary || '';
}

function updateOptions() {
    updateSummary();
    $('numPointsLabel').textContent = slider.value;
    const ratio = (slider.value - slider.min) / (slider.max - slider.min);
    slider.style.setProperty('--progress', (ratio || 0) * 100 + '%');
    $('horizonHint').textContent = stepInput.validity.valid
        ? (Number(slider.value) * Number(stepInput.value)).toFixed(2) + ' s' : '—';
    const m = detectionMethods[platform.value];
    if (!m) {
        $('reconStatus').textContent = '按最晚观测时刻对齐各平台';
    } else {
        const health = m.pipeline?.fusion?.health;
        const sigma = m.pipeline?.reconstruction?.mean_sigma;
        $('reconStatus').textContent = (health ? Object.keys(health).length + ' 路重建 · ' : '')
            + m.points.length + ' 帧' + (sigma != null ? ' · 平均不确定度 ' + sigma.toFixed(2) + ' m' : '')
            + (!m.visible ? ' · 当前已隐藏' : '');
    }
    try {
        localStorage.setItem('pred.numPoints', slider.value);
        if (stepInput.validity.valid) localStorage.setItem('pred.timeStep', stepInput.value);
    } catch { /* 可在禁用存储的浏览器中使用 */ }
}

async function init() {
    $('predictBtn').disabled = true;
    if (detectionMethods.synthetic?.points.length >= 2) platform.value = 'synthetic';
    try {
        slider.value = localStorage.getItem('pred.numPoints') || slider.value;
        stepInput.value = localStorage.getItem('pred.timeStep') || stepInput.value;
        if (!stepInput.validity.valid) stepInput.value = stepInput.defaultValue;
    } catch { /* 使用页面默认值 */ }
    restorePredictions();
    updateOptions();
    $('forecastForm').addEventListener('input', updateOptions);
    $('forecastForm').addEventListener('submit', runPrediction);
    $('playBtn').addEventListener('click', togglePlay);
    $('fitBtn').addEventListener('click', fitCameraToData);
    $('jumpBtn').addEventListener('click', () => {
        pauseAnim();
        seek(predictionStart - animRange.start);
    });
    $('animProgress').addEventListener('input', e => {
        pauseAnim();
        seek(Number(e.target.value) / 100 * (animRange.end - animRange.start));
    });
    $('speedSelect').addEventListener('change', e => animSpeed = Number(e.target.value));
    try {
        await initViewer();
    } catch (error) {
        console.warn(error);
        controls = null;
        $('fitBtn').disabled = true;
        toast.warning('三维预览不可用，仍可预测并查看平台数据');
    }
    renderResults();
    ready = true;
    const empty = !Object.values(detectionMethods).some(m => m.points.length >= 2);
    $('predictBtn').disabled = empty;
    if (empty) {
        $('reconStatus').textContent = '暂无有效轨迹，请先在数据页导入观测';
        panels[0].open = true;
    }
}

init();
