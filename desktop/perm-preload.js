// 권한 설정 창 전용 브리지 (사이트 창에는 노출하지 않음)
const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('permApi', {
  get: () => ipcRenderer.invoke('perm:get'),
  setMode: (k, v) => ipcRenderer.invoke('perm:setMode', k, v),
  addFolder: () => ipcRenderer.invoke('perm:addFolder'),
  removeFolder: p => ipcRenderer.invoke('perm:removeFolder', p),
});
