const { app, BrowserWindow, Menu, nativeTheme, protocol, net, shell, session, ipcMain, dialog } = require('electron');
const path = require('path'), fs = require('fs'), { pathToFileURL } = require('url');
const perm = require('./perm'), tools = require('./tools');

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
let win = null, permWin = null;

// ---------- 권한 설정 창 ----------
function openPermissions() {
  if (permWin && !permWin.isDestroyed()) { permWin.focus(); return; }
  permWin = new BrowserWindow({
    width: 600, height: 700, minWidth: 460, minHeight: 520, parent: win || undefined,
    backgroundColor: '#101114', title: '권한 설정', autoHideMenuBar: true, minimizable: false,
    webPreferences: { preload: path.join(__dirname, 'perm-preload.js'), contextIsolation: true, nodeIntegration: false, sandbox: true },
  });
  permWin.setMenu(null);
  permWin.webContents.on('will-navigate', e => e.preventDefault());
  permWin.webContents.setWindowOpenHandler(() => ({ action: 'deny' }));
  permWin.loadFile(path.join(__dirname, 'permissions.html'));
}
tools.init({ getWin: () => (permWin && !permWin.isDestroyed() && permWin.isFocused() ? permWin : win), openPermissions });

// 호출한 쪽이 맞는지 확인 (사이트 창의 최상위 프레임 / 권한 설정 창)
const fromSite = e => win && e.sender === win.webContents && e.senderFrame === e.sender.mainFrame && e.senderFrame.url.startsWith('app://local/');
const fromPerm = e => permWin && !permWin.isDestroyed() && e.sender === permWin.webContents && e.senderFrame === e.sender.mainFrame;
ipcMain.handle('desk:tool', async (e, op, args) => { if (!fromSite(e)) throw new Error('허용되지 않은 호출이에요'); return tools.run(op, args); });
ipcMain.handle('desk:status', e => { if (!fromSite(e)) return null; const p = perm.snapshot(); return { read: p.read, write: p.write, shell: p.shell, folders: p.folders.length }; });
ipcMain.handle('desk:openPerm', e => { if (fromSite(e)) openPermissions(); });
ipcMain.handle('perm:get', e => { if (!fromPerm(e)) throw new Error('허용되지 않은 호출이에요'); return perm.snapshot(); });
ipcMain.handle('perm:setMode', (e, k, v) => { if (!fromPerm(e)) throw new Error('허용되지 않은 호출이에요'); perm.setMode(k, v); });
ipcMain.handle('perm:removeFolder', (e, p) => { if (!fromPerm(e)) throw new Error('허용되지 않은 호출이에요'); perm.removeFolder(p); });
ipcMain.handle('perm:addFolder', async e => {
  if (!fromPerm(e)) throw new Error('허용되지 않은 호출이에요');
  const r = await dialog.showOpenDialog(permWin, { title: '에이전트가 접근할 폴더 선택', properties: ['openDirectory'] });
  if (!r.canceled && r.filePaths[0]) perm.addFolder(r.filePaths[0]);
});

function buildMenu() {
  const mac = process.platform === 'darwin';
  const T = [
    ...(mac ? [{ role: 'appMenu' }] : []),
    { label: '파일', submenu: [{ label: '권한 설정', accelerator: 'CmdOrCtrl+,', click: openPermissions }, { type: 'separator' }, mac ? { role: 'close' } : { role: 'quit', label: '종료' }] },
    { label: '편집', submenu: [{ role: 'undo' }, { role: 'redo' }, { type: 'separator' }, { role: 'cut' }, { role: 'copy' }, { role: 'paste' }, { role: 'selectAll' }] },
    { label: '보기', submenu: [{ role: 'reload', label: '새로고침' }, { role: 'togglefullscreen', label: '전체 화면' }, { role: 'zoomIn' }, { role: 'zoomOut' }, { role: 'resetZoom' }, { type: 'separator' }, { role: 'toggleDevTools', label: '개발자 도구' }] },
  ];
  Menu.setApplicationMenu(Menu.buildFromTemplate(T));
}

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
  buildMenu();
  createWindow();
  app.on('activate', () => { if (!BrowserWindow.getAllWindows().length) createWindow(); });
});
app.on('window-all-closed', () => { if (process.platform !== 'darwin') app.quit(); });
