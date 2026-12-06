// 사이트 창에 노출하는 브리지: 도구 호출(권한 검사는 메인 프로세스가 함)과 설정 창 열기만 가능
const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('laisDesktop', {
  version: '1.0.0',
  platform: process.platform,
  tool: (op, args) => ipcRenderer.invoke('desk:tool', op, args),
  status: () => ipcRenderer.invoke('desk:status'),
  openPermissions: () => ipcRenderer.invoke('desk:openPerm'),
});
