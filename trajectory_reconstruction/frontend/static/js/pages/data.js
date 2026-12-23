/**
 * Data Page — 数据管理
 * 高内聚：上传/备份/恢复/清理全部在此模块
 * 低耦合：通过 API 与后端交互，刷新即同步
 */
import { toast } from '../common/toast.js';

async function loadVideoRecords() {
    const box = document.getElementById('videoRecords');
    if (!box) return;
    try {
        const response = await fetch('/api/video/records');
        const data = await response.json();
        if (!data.records?.length) { box.textContent = '暂无保存的视频轨迹'; return; }
        box.replaceChildren();
        for (const record of data.records) {
            const row = document.createElement('div'); row.className = 'source-strip';
            const label = document.createElement('span');
            const name = window.platformNames[record.platform] || record.platform;
            label.textContent = record.time + ' · ' + name + ' · 目标 #' + record.track;
            const view = document.createElement('a'); view.className = 'btn btn-secondary btn-sm';
            view.textContent = '载入总览'; view.href = '/api/video/select?source=record-' + encodeURIComponent(record.name) + '&next=/';
            const download = document.createElement('a'); download.className = 'btn btn-ghost btn-sm';
            download.textContent = '下载'; download.href = '/api/video/records/' + encodeURIComponent(record.name);
            row.append(label, view, download); box.append(row);
        }
    } catch { box.textContent = '视频轨迹记录暂不可用'; }
}
loadVideoRecords();
const timestamp = document.querySelector('#dataTimestamp time');
const loaded = new Date();
timestamp.dateTime = loaded.toISOString();
timestamp.textContent = loaded.toLocaleTimeString('zh-CN', { hour12: false });

// ---- 拖拽上传 ----
const dropZone = document.getElementById('dropZone');
const dataFile = document.getElementById('dataFile');
const fileInfo = document.getElementById('fileInfo');

const upload = document.getElementById('uploadBtn');
function displayFile() {
    const file = dataFile.files[0];
    const valid = file && file.size > 0 && /\.(dat|txt)$/i.test(file.name);
    upload.disabled = !valid;
    fileInfo.classList.toggle('invalid', Boolean(file && !valid));
    fileInfo.textContent = !file ? '' : valid
        ? file.name + ' · ' + (file.size / 1024).toFixed(1) + ' KB'
        : '请选择非空的 DAT 或 TXT 文件';
}
dropZone.addEventListener('dragover', event => {
    event.preventDefault();
    dropZone.classList.add('drag-over');
});
dropZone.addEventListener('dragleave', () => dropZone.classList.remove('drag-over'));
dropZone.addEventListener('drop', event => {
    event.preventDefault();
    dropZone.classList.remove('drag-over');
    if (!event.dataTransfer.files.length) return;
    dataFile.files = event.dataTransfer.files;
    displayFile();
});
dataFile.addEventListener('change', displayFile);

// 导入、恢复或刷新成功后直接显示这批平台数据，避免仍显示上一次的回放。
function showUpdatedPlatforms() {
    document.cookie = 'trajectory_source=; Max-Age=0; Path=/; SameSite=Lax';
    sessionStorage.clear();
    setTimeout(() => location.reload(), 800);
}

// ---- 上传 ----
document.getElementById('uploadBtn').addEventListener('click', async () => {
    const file = document.getElementById('dataFile').files[0];
    if (!file) { toast.warning('请先选择文件'); return; }
    const btn = document.getElementById('uploadBtn');
    btn.disabled = true; btn.textContent = '上传中...';
    try {
        const fd = new FormData();
        fd.append('file', file);
        fd.append('method_id', 'self');
        const resp = await fetch('/api/load_data', { method: 'POST', body: fd });
        const r = await resp.json();
        r.success ? toast.success(`已加载 ${r.name}`) : toast.error(r.error);
        if (r.success) showUpdatedPlatforms();
    } catch (e) { toast.error(e.message); }
    finally { btn.disabled = false; btn.textContent = '上传为自选平台'; }
});

// ---- 刷新 ----
document.getElementById('refreshBtn').addEventListener('click', async () => {
    if (!confirm('重新加载平台数据会清空自选轨迹与预测结果。继续吗？')) return;
    const btn = document.getElementById('refreshBtn');
    btn.disabled = true;
    try {
        const r = await (await fetch('/api/refresh_data', { method: 'POST' })).json();
        r.success ? toast.success('已重新加载') : toast.error('加载失败');
        if (r.success) showUpdatedPlatforms();
    } catch (e) { toast.error(e.message); }
    finally { btn.disabled = false; }
});

// ---- 清理 ----
document.getElementById('clearAllBtn').addEventListener('click', async () => {
    if (!confirm('确认清理所有数据？数据会自动备份到 backup/。')) return;
    const btn = document.getElementById('clearAllBtn');
    btn.disabled = true; btn.textContent = '清理中...';
    try {
        const r = await (await fetch('/api/clear_all_data', { method: 'POST' })).json();
        r.success ? toast.success('已清理并备份') : toast.error('清理失败');
        if (r.success) showUpdatedPlatforms();
    } catch (e) { toast.error(e.message); }
    finally { btn.disabled = false; btn.innerHTML = '<svg width="1em" height="1em" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:text-bottom;"><line x1="2" y1="3.5" x2="14" y2="3.5"/><line x1="5.5" y1="3.5" x2="5.5" y2="2"/><line x1="10.5" y1="3.5" x2="10.5" y2="2"/><rect x="3.5" y="4" width="9" height="10" rx="0.8"/><line x1="6.5" y1="6" x2="6.5" y2="12"/><line x1="9.5" y1="6" x2="9.5" y2="12"/></svg> 清理全部数据'; }
});

// ---- 手动备份 ----
document.getElementById('createBackupBtn').addEventListener('click', async () => {
    const btn = document.getElementById('createBackupBtn');
    btn.disabled = true; btn.textContent = '备份中...';
    try {
        const r = await (await fetch('/api/backup/create', { method: 'POST' })).json();
        r.success ? toast.success(r.message) : toast.error(r.error);
    } catch (e) { toast.error(e.message); }
    finally { btn.disabled = false; btn.innerHTML = '<svg width="1em" height="1em" viewBox="0 0 16 16" fill="none" stroke="currentColor" stroke-width="1.2" stroke-linecap="round" stroke-linejoin="round" style="vertical-align:text-bottom;"><rect x="1.5" y="4" width="13" height="10" rx="2"/><circle cx="8" cy="9" r="2.5"/><path d="M5 4L6 2h4l1 2"/></svg> 立即备份'; }
});

// ---- 备份列表 ----
let selectedBackups = new Set();

async function loadBackupList() {
    const list = document.getElementById('backupList');
    list.innerHTML = '<p style="color:var(--text-secondary);"><span class="spinner"></span> 加载中...</p>';
    selectedBackups.clear();
    updateBackupFooter();
    try {
        const r = await (await fetch('/api/list_backups')).json();
        if (r.success && r.backups?.length) {
            list.innerHTML = '';
            r.backups.forEach(b => {
                const labelTag = b.label === 'auto' ? '自动' : '手动';
                const pts = b.point_count ? `${b.point_count} 点` : '';

                const el = document.createElement('div');
                el.className = 'backup-item';
                el.style.cssText = 'display:flex;align-items:center;gap:10px;';

                // 复选框
                const cb = document.createElement('input');
                cb.type = 'checkbox';
                cb.style.cssText = 'flex-shrink:0;cursor:pointer;';
                cb.addEventListener('click', (e) => e.stopPropagation());
                cb.addEventListener('change', () => {
                    cb.checked ? selectedBackups.add(b.filename) : selectedBackups.delete(b.filename);
                    updateBackupFooter();
                });

                // 信息区
                const info = document.createElement('div');
                info.style.cssText = 'flex:1;min-width:0;';
                const title = document.createElement('div');
                title.className = 'backup-item-name';
                title.textContent = [b.method, pts].filter(Boolean).join(' · ');
                const date = document.createElement('div');
                date.className = 'backup-item-date';
                date.textContent = b.timestamp + ' · ' + labelTag;
                info.append(title, date);
                cb.setAttribute('aria-label', title.textContent + ' ' + b.timestamp);

                // 点击行切换选中
                el.addEventListener('click', (ev) => {
                    if (ev.target.tagName === 'INPUT') return;
                    cb.checked = !cb.checked;
                    cb.dispatchEvent(new Event('change'));
                });

                el.appendChild(cb);
                el.appendChild(info);
                list.appendChild(el);
            });
        } else { list.innerHTML = '<p style="color:var(--text-secondary);">暂无备份</p>'; }
    } catch (e) { list.innerHTML = `<p style="color:var(--red);">加载失败</p>`; }
    updateBackupFooter();
}

function updateBackupFooter() {
    const select = document.getElementById('selectAllBtn');
    const total = document.querySelectorAll('#backupList input').length;
    select.disabled = !total;
    select.textContent = total && total === selectedBackups.size ? '取消全选' : '全选';
    const btn = document.getElementById('deleteSelectedBtn');
    const restoreBtn = document.getElementById('restoreSelectedBtn');
    if (btn) btn.disabled = selectedBackups.size === 0;
    if (restoreBtn) restoreBtn.disabled = selectedBackups.size !== 1;
}

// 全选
document.getElementById('selectAllBtn')?.addEventListener('click', () => {
    const list = document.getElementById('backupList');
    const cbs = list.querySelectorAll('input[type="checkbox"]');
    const allChecked = Array.from(cbs).every(c => c.checked);
    cbs.forEach(cb => { cb.checked = !allChecked; cb.dispatchEvent(new Event('change')); });
});

const dialog = document.getElementById('backupModal');
document.getElementById('listBackupsBtn').addEventListener('click', () => {
    dialog.showModal();
    loadBackupList();
});
document.getElementById('closeModalBtn').addEventListener('click', () => dialog.close());
dialog.addEventListener('close', () => {
    selectedBackups.clear();
    document.getElementById('fullRestoreCheck').checked = false;
});

// 恢复选中（单个或批量恢复最新）
document.getElementById('restoreSelectedBtn').addEventListener('click', async () => {
    if (selectedBackups.size === 0) { toast.warning('请先勾选备份'); return; }
    const name = [...selectedBackups][0];
    try {
        const full = document.getElementById('fullRestoreCheck')?.checked || false;
        if (full && !confirm('完整覆盖会替换当前平台数据。确认恢复吗？')) return;
        const r = await (await fetch('/api/restore_backup', {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify({ backup_file: name, full }),
        })).json();
        r.success ? toast.success(r.message) : toast.error(r.error);
        if (r.success) showUpdatedPlatforms();
    } catch (e) { toast.error(e.message); }
});

// 批量删除选中
async function deleteSelected() {
    if (selectedBackups.size === 0) return;
    if (!confirm(`确认删除 ${selectedBackups.size} 个备份？`)) return;
    let ok = 0, fail = 0;
    for (const name of selectedBackups) {
        try {
            const r = await (await fetch('/api/backup/delete', {
                method: 'POST',
                headers: { 'Content-Type': 'application/json' },
                body: JSON.stringify({ backup_name: name }),
            })).json();
            r.success ? ok++ : fail++;
        } catch { fail++; }
    }
    if (ok > 0) toast.success(`已删除 ${ok} 个备份` + (fail ? `，${fail} 个失败` : ''));
    else toast.error('删除失败');
    loadBackupList();
}

document.getElementById('deleteSelectedBtn').addEventListener('click', deleteSelected);

// ---- 一键恢复 ----
document.getElementById('restoreAllBtn').addEventListener('click', async () => {
    if (!confirm('一键恢复将覆盖所有当前数据，确认？')) return;
    try {
        const r = await (await fetch('/api/restore_all_backups', { method: 'POST' })).json();
        r.success ? toast.success(r.message) : toast.error(r.error);
        if (r.success) showUpdatedPlatforms();
    } catch (e) { toast.error(e.message); }
});

