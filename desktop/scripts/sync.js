// ../local-ai-studio.html 을 renderer/index.html 로 복사 (사이트 파일이 원본)
const fs = require('fs'), path = require('path');
const src = path.join(__dirname, '..', '..', 'local-ai-studio.html');
const dstDir = path.join(__dirname, '..', 'renderer');
if (!fs.existsSync(src)) { console.error('원본이 없어요: ' + src); process.exit(1); }
fs.mkdirSync(dstDir, { recursive: true });
fs.copyFileSync(src, path.join(dstDir, 'index.html'));
console.log('synced local-ai-studio.html -> desktop/renderer/index.html');
