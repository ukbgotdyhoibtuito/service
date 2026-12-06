const { app, BrowserWindow, Menu, nativeTheme, protocol, net, shell, session } = require('electron');
const path = require('path'), fs = require('fs'), { pathToFileURL } = require('url');

// ---------- 성능 ----------
// WebGPU·GPU 가속을 최대한 쓰고, 백그라운드에서도 느려지지 않게 함
app.commandLine.appendSwitch('enable-unsafe-webgpu');
app.commandLine.appendSwitch('ignore-gpu-blocklist');
app.commandLine.appendSwitch('enable-features', 'Vulkan,WebGPU,SharedArrayBuffer');
app.commandLine.appendSwitch('disable-renderer-backgrounding');
app.commandLine.appendSwitch('disable-background-timer-throttling');

protocol.registerSchemesAsPrivileged([{ scheme: 'app', privileges: { standard: true, secure: true, supportFetchAPI: true, corsEnabled: true, stream: true } }]);

nativeTheme.themeSource = 'dark'; // 기본 다크 (사이트 설정에서 라이트를 고르면 그쪽이 우선)
const RENDERER = path.join(__dirname, 'renderer');
let win = null;

function createWindow() {
  win = new BrowserWindow({
    width: 1280, height: 840, minWidth: 720, minHeight: 520,
    backgroundColor: '#101114', show: false, title: 'Local AI Studio',
    autoHideMenuBar: true,
    webPreferences: {
      preload: path.join(__dirname, 'preload.js'),
      contextIsolation: true, nodeIntegration: false, sandbox: true,
      backgroundThrottling: false, v8CacheOptions: 'bypassHeatCheck', spellcheck: false,
    },
  });
  win.once('ready-to-show', () => win.show());
  win.webContents.on('did-finish-load', () => {
    try { win.webContents.insertCSS(fs.readFileSync(path.join(__dirname, 'theme.css'), 'utf8')); } catch (e) {}
  });
  // 바깥 링크는 기본 브라우저로, 앱 안에서는 app:// 만 허용
  win.webContents.setWindowOpenHandler(({ url }) => { if (/^https?:/.test(url)) shell.openExternal(url); return { action: 'deny' }; });
  win.webContents.on('will-navigate', (e, url) => { if (!url.startsWith('app://')) { e.preventDefault(); if (/^https?:/.test(url)) shell.openExternal(url); } });
  win.loadURL('app://local/index.html');
}

app.whenReady().then(() => {
  // app://local/… → renderer 폴더의 파일 (폴더 밖 접근 차단)
  protocol.handle('app', (req) => {
    const rel = decodeURIComponent(new URL(req.url).pathname).replace(/^\/+/, '') || 'index.html';
    const file = path.normalize(path.join(RENDERER, rel));
    if (!file.startsWith(RENDERER + path.sep)) return new Response('forbidden', { status: 403 });
    return net.fetch(pathToFileURL(file).toString());
  });
  // 필요한 권한만 허용 (클립보드·마이크·전체화면), 나머지는 거절
  session.defaultSession.setPermissionRequestHandler((wc, perm, cb) => cb(['clipboard-read', 'clipboard-sanitized-write', 'media', 'fullscreen'].includes(perm)));
  if (process.platform !== 'darwin') Menu.setApplicationMenu(null);
  createWindow();
  app.on('activate', () => { if (!BrowserWindow.getAllWindows().length) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
