/**
 * 无人机检测 — API 通信模块
 *
 * 封装所有检测相关的 HTTP API 调用。
 * 支持双目视频源 + 多平台选择。
 */

const BASE = '/api/detection';

export const DetectionAPI = {
    async start(sourceA, sourceB, config) {
        let options;
        if (config.input_source === 'file') {
            const body = new FormData();
            body.append('video_a', sourceA);
            if (sourceB) body.append('video_b', sourceB);
            body.append('config', JSON.stringify(config));
            options = {body};
        } else {
            options = {
                headers: {'Content-Type': 'application/json'},
                body: JSON.stringify({...config, source_a: sourceA, source_b: sourceB}),
            };
        }
        return (await fetch(BASE + '/start', {method: 'POST', ...options})).json();
    },

    async control(action, sessionId) {
        return (await fetch(BASE + '/' + action, {
            method: 'POST', headers: {'Content-Type': 'application/json'},
            body: JSON.stringify({session_id: sessionId})
        })).json();
    },
    async groupStart(config = {}) {
        const r = await fetch(BASE + '/group/start', {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify(config)});
        return r.json();
    },
    async groupStatus(groupId) {
        const q = groupId ? '?group_id=' + encodeURIComponent(groupId) : '';
        const r = await fetch(BASE + '/group/status' + q); return r.json();
    },
    async groupControl(action, groupId) {
        const r = await fetch(BASE + '/group/' + action, {method:'POST', headers:{'Content-Type':'application/json'}, body:JSON.stringify({group_id:groupId})});
        return r.json();
    },

    async status(sessionId) {
        const q = sessionId ? `?session_id=${sessionId}` : '';
        const r = await fetch(`${BASE}/status${q}`);
        return r.json();
    },

    async tracks(format = 'summary', sessionId = '') {
        const r = await fetch(`${BASE}/tracks?format=${format}&session_id=${sessionId}`);
        return r.json();
    },

    /** 获取指定摄像头的预览帧 URL */
    previewUrl(channel, sessionId) {
        const q = sessionId ? `&session_id=${sessionId}` : '';
        return `${BASE}/preview?channel=${channel}${q}`;
    },

    /** 列出 data/fact/ 中的检测文件 */
    async listFiles() {
        const r = await fetch(`${BASE}/files`);
        return r.json();
    },

    /** 删除指定检测文件 */
    async deleteFile(filename) {
        const r = await fetch(`${BASE}/files/${encodeURIComponent(filename)}`, { method: 'DELETE' });
        return r.json();
    },

    async saveConfig(config) {
        const r = await fetch(`${BASE}/config?summary=1`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(config),
        });
        return r.json();
    },

    async getConfig() {
        const r = await fetch(`${BASE}/config?summary=1`);
        return r.json();
    },

    /**
     * 保存检测结果到指定平台
     * @param {string} [sessionId] - 会话 ID
     * @param {string} [platformId] - 目标平台 ID，默认使用会话中记录的
     */
    async saveResults(sessionId, platformId) {
        const body = {};
        if (sessionId) body.session_id = sessionId;
        if (platformId) body.platform_id = platformId;
        const r = await fetch(`${BASE}/save`, {
            method: 'POST',
            headers: { 'Content-Type': 'application/json' },
            body: JSON.stringify(body),
        });
        return r.json();
    },
};
