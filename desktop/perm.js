// 권한 저장소: userData/permissions.json (파일 읽기·쓰기는 off/ask/allow, 명령 실행은 off/ask)
const { app } = require('electron');
const fs = require('fs'), path = require('path');
const file = () => path.join(app.getPath('userData'), 'permissions.json');
const OK = { read: ['off', 'ask', 'allow'], write: ['off', 'ask', 'allow'], shell: ['off', 'ask'] };
const norm = j => {
  const o = { read: 'off', write: 'off', shell: 'off', folders: [] };
  for (const k of Object.keys(OK)) if (j && OK[k].includes(j[k])) o[k] = j[k];
  if (j && Array.isArray(j.folders)) o.folders = [...new Set(j.folders.filter(f => typeof f === 'string' && path.isAbsolute(f)))].slice(0, 50);
  return o;
};
let P = null;
const get = () => P || (P = (() => { try { return norm(JSON.parse(fs.readFileSync(file(), 'utf8'))); } catch (e) { return norm(null); } })());
const save = () => { fs.mkdirSync(path.dirname(file()), { recursive: true }); fs.writeFileSync(file(), JSON.stringify(P, null, 2)); };
const snapshot = () => JSON.parse(JSON.stringify(get()));
function setMode(k, v) { if (!OK[k] || !OK[k].includes(v)) throw new Error('잘못된 값이에요'); get()[k] = v; save(); }
function addFolder(p) {
  if (typeof p !== 'string' || !path.isAbsolute(p)) throw new Error('잘못된 폴더예요');
  const r = path.resolve(p);
  if (r === path.parse(r).root) throw new Error('드라이브 전체(루트)는 허용할 수 없어요. 폴더를 골라 주세요');
  if (!get().folders.includes(r)) { get().folders.push(r); save(); }
}
function removeFolder(p) { get().folders = get().folders.filter(f => f !== p); save(); }
module.exports = { get, snapshot, setMode, addFolder, removeFolder };
