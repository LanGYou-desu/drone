import { toast } from '../common/toast.js';

const $ = id => document.getElementById(id);
const stamp = t => Math.floor(t / 60) + ':' + String(Math.floor(t % 60)).padStart(2, '0');

// 预览始终读取本机文件。检测从第一帧开始，预览进度不影响送入检测器的内容。
export function createVideoPreview(sbs, onSelect) {
    const eyes = ['A', 'B'].map(ch => {
        const box = $('dropZone' + ch);
        return { ch, box, input: $('fileInput' + ch), video: $('source' + ch), image: $('img' + ch),
            info: $('fileInfo' + ch), choose: box.querySelector('.choose-file'),
            replace: box.querySelector('.replace-file') };
    });
    const play = $('playSource'), seek = $('mediaSeek'), result = $('showDetections');
    let locked = false, detected = false, viewingResult = false;
    const converted = new WeakMap();
    async function fallback(e) {
        const file = e.file;
        if (!file || e.tried) return render();
        e.tried = true;
        e.info.textContent = '正在生成兼容预览…';
        try {
            if (!converted.has(file)) {
                const body = new FormData();
                body.append('video', file);
                converted.set(file, fetch('/api/detection/file-preview', {method: 'POST', body})
                    .then(r => { if (!r.ok) throw new Error(); return r.blob(); }));
            }
            const blob = await converted.get(file);
            if (e.file !== file) return;
            URL.revokeObjectURL(e.url);
            e.url = URL.createObjectURL(blob);
            e.video.src = e.url;
            e.video.load();
            e.info.textContent = file.name;
        } catch {
            if (e.file === file) e.info.textContent = '此编码无法预览，仍可尝试检测';
        }
    }
    const playable = () => eyes.filter(e => e.url && !e.video.error && e.video.readyState >= 1);
    const duration = () => Math.min(...playable().map(e => e.video.duration));
    function stop() {
        eyes.forEach(e => e.video.pause());
        play.textContent = '播放原片';
    }
    function tick() {
        const clips = playable();
        const total = duration();
        if (!clips.length || !Number.isFinite(total)) return;
        const first = clips[0].video;
        const time = Math.min(first.currentTime, total);
        if (time >= total) stop();
        if (clips.length === 2 && !first.paused && Math.abs(clips[1].video.currentTime - time) > .08) {
            clips[1].video.currentTime = time;
        }
        seek.max = total;
        seek.value = time;
        seek.style.setProperty('--progress', (time / total * 100) + '%');
        $('mediaTime').textContent = stamp(time) + ' / ' + stamp(total);
    }
    function render() {
        const ready = playable().length && playable().length === eyes.filter(e => e.file).length && Number.isFinite(duration()) && duration() > 0;
        $('mediaControls').hidden = locked || !ready;
        result.hidden = !detected || viewingResult;
        if (detected) $('sourceHint').textContent = (viewingResult ? '检测画面' : '原片预览') + ' · ' +
            (sbs ? '左右拼接' : '双目双路');
        for (const e of eyes) {
            const failed = !!e.video.error;
            e.video.hidden = viewingResult || !e.url || failed;
            e.image.hidden = !viewingResult;
            e.choose.hidden = viewingResult || !!e.url || locked;
            e.replace.hidden = locked || !(e.url || viewingResult);
            e.info.hidden = viewingResult || !e.url;
            e.box.classList.toggle('empty', !e.choose.hidden);
            if (failed) e.info.textContent = '浏览器无法预览此编码，仍可尝试检测';
        }
        tick();
    }
    function select(eye, file) {
        if (!file || locked) return;
        if (!file.size || !/\.(mp4|avi|mov|mkv|webm|m4v)$/i.test(file.name)) {
            toast.warning('请选择有效的 MP4、MOV、AVI、MKV、M4V 或 WebM 视频');
            return;
        }
        stop();
        detected = viewingResult = false;
        for (const e of eyes) {
            if (sbs || eye === e) {
                if (e.url) URL.revokeObjectURL(e.url);
                e.file = file;
                e.tried = false;
                e.url = URL.createObjectURL(file);
                e.video.src = e.url;
                e.video.load();
                e.info.textContent = file.name;
            } else if (e.url && e.video.readyState) e.video.currentTime = 0;
        }
        onSelect(sbs ? 'A' : eye.ch, file);
        render();
    }
    for (const e of eyes) {
        if (sbs) {
            e.box.classList.add('split-eye');
            e.choose.querySelector('strong').textContent = '拖入左右拼接视频';
            e.choose.setAttribute('aria-label', '选择左右拼接视频');
        }
        e.choose.onclick = e.replace.onclick = () => { if (!locked) e.input.click(); };
        e.input.onchange = () => { select(e, e.input.files[0]); e.input.value = ''; };
        e.box.ondragover = ev => {
            ev.preventDefault();
            if (!locked) e.box.classList.add('drag-over');
        };
        e.box.ondragleave = () => e.box.classList.remove('drag-over');
        e.box.ondrop = ev => {
            ev.preventDefault();
            e.box.classList.remove('drag-over');
            if (ev.dataTransfer.files.length !== 1) return toast.warning('每次请向一个画面拖入一个文件');
            select(e, ev.dataTransfer.files[0]);
        };
        e.video.onloadedmetadata = render;
        e.video.onerror = () => fallback(e);
        e.video.ontimeupdate = tick;
        e.video.onended = stop;
    }
    for (const event of ['dragover', 'drop']) {
        window.addEventListener(event, ev => ev.preventDefault());
    }
    play.onclick = async () => {
        const clips = playable();
        if (!clips.length) return;
        if (clips.some(e => !e.video.paused)) return stop();
        viewingResult = false;
        const t = clips[0].video.currentTime;
        clips.forEach(e => e.video.currentTime = t >= duration() - .01 ? 0 : t);
        render();
        try {
            await Promise.all(clips.map(e => e.video.play()));
            play.textContent = '暂停原片';
        } catch {
            stop();
            if (!locked) toast.warning('无法播放原片，请检查视频编码');
        }
    };
    seek.oninput = () => {
        viewingResult = false;
        const time = Number(seek.value);
        playable().forEach(e => e.video.currentTime = time);
        render();
    };
    result.onclick = () => { stop(); viewingResult = true; render(); };
    render();
    return {
        lock(value) {
            if (locked === value) return;
            locked = value;
            if (locked) stop();
            render();
        },
        setDetection(value) {
            detected = viewingResult = value;
            render();
        }
    };
}
