// 两个模块共用的页面导航和表单行为。
// 两个模块在同一台主机的不同端口运行，局域网访问时沿用当前主机。
for (const link of document.querySelectorAll('a[href^="http://127.0.0.1:5000"], a[href^="http://127.0.0.1:5001"]')) {
    link.hostname = location.hostname;
    link.protocol = location.protocol;
}
// 两个模块使用不同端口。检测时仅同步配色，保留已打开的视频和未保存的表单。
let checkingAppearance = false;
async function refreshAppearance() {
    const root = document.documentElement;
    if (document.hidden || checkingAppearance || root.dataset.savingTheme) return;
    checkingAppearance = true;
    const initial = root.dataset.theme;
    try {
        const response = await fetch('/api/appearance', {cache: 'no-store'});
        if (!response.ok) return;
        const next = await response.json();
        if (root.dataset.savingTheme || initial !== root.dataset.theme) return;
        window.applyAppearance(next);
        if (initial !== next.theme) window.dispatchEvent(new Event('appearancechange'));
    } catch {
        // 网络断开时保留已加载的主题。
    } finally {
        checkingAppearance = false;
    }
}
window.addEventListener('focus', refreshAppearance);
window.addEventListener('pageshow', e => { if (e.persisted) refreshAppearance(); });
if (document.documentElement.dataset.module === 'recognition') setInterval(refreshAppearance, 4000);

const header = document.querySelector('.navbar');
const current = header?.querySelector('.active');
if (current) {
    current.setAttribute('aria-current', 'page');
    if (current.getBoundingClientRect().right > header.clientWidth) {
        header.scrollLeft = current.offsetLeft - 16;
    }
}
for (const link of document.querySelectorAll('.navbar-actions a[title]')) {
    link.setAttribute('aria-label', link.title);
}

const page = document.querySelector('.indexed-page');
if (page && !page.querySelector('.section-links')) {
    const nav = document.createElement('nav');
    nav.className = 'section-links';
    nav.setAttribute('aria-label', '页内导航');
    for (const section of page.querySelectorAll(':scope > [id]')) {
        const link = document.createElement('a');
        link.href = '#' + section.id;
        link.textContent = section.querySelector('h2, h3').textContent.trim();
        nav.append(link);
    }
    page.querySelector('.page-header').after(nav);
}

const nav = document.querySelector('.section-links');
if (nav) {
    const links = [...nav.querySelectorAll('a')];
    const sections = links.map(link => document.querySelector(link.hash));
    let active = -1;
    function syncNav() {
        const bottom = window.scrollY + innerHeight >= document.documentElement.scrollHeight - 2;
        const anchor = links.findIndex(link => link.hash === location.hash);
        const last = anchor >= 0 && sections[anchor].getBoundingClientRect().top >= 48
            ? anchor : links.length - 1;
        const index = bottom ? last : Math.max(0,
            sections.findLastIndex(section => section.getBoundingClientRect().top <= 125));
        if (index === active) return;
        links[active]?.removeAttribute('aria-current');
        active = index;
        links[index].setAttribute('aria-current', 'location');
        if (nav.scrollHeight > nav.clientHeight) {
            nav.scrollTop = links[index].offsetTop - (nav.clientHeight - links[index].offsetHeight) / 2;
        }
        if (nav.scrollWidth > nav.clientWidth) {
            nav.scrollLeft = links[index].offsetLeft - (nav.clientWidth - links[index].offsetWidth) / 2;
        }
    }
    syncNav();
    window.addEventListener('scroll', syncNav, { passive: true });
    window.addEventListener('resize', syncNav);
    window.addEventListener('hashchange', syncNav);
}

for (const label of document.querySelectorAll('.form-label')) {
    const control = label.parentElement.querySelector('input, select');
    if (control?.id && !label.htmlFor) label.htmlFor = control.id;
}

for (const toggle of document.querySelectorAll('[role="switch"]')) {
    const thumb = toggle.querySelector('.toggle-switch');
    if (!thumb) continue;
    const sync = () => toggle.setAttribute('aria-checked', String(thumb.classList.contains('active')));
    new MutationObserver(sync).observe(thumb, { attributes: true, attributeFilter: ['class'] });
    sync();
    toggle.addEventListener('keydown', event => {
        if (event.key === 'Enter' || event.key === ' ') {
            event.preventDefault();
            toggle.click();
        }
    });
}

for (const slider of document.querySelectorAll('.page input[type="range"]')) {
    const update = () => {
        const ratio = (slider.value - slider.min) / (slider.max - slider.min);
        slider.style.setProperty('--progress', ratio * 100 + '%');
    };
    slider.addEventListener('input', update);
    update();
}
for (const zone of document.querySelectorAll('.drop-zone')) {
    zone.addEventListener('click', event => {
        if (!event.target.closest('input, button')) zone.querySelector('input[type="file"]')?.click();
    });
}
