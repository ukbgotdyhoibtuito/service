const { contextBridge, ipcRenderer } = require('electron');
contextBridge.exposeInMainWorld('laisDesktop', {
  version: '1.0.0',
  platform: process.platform,
});
