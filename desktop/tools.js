// 에이전트 도구(파일·명령). 권한 검사는 전부 여기(메인 프로세스)에서 함 — 렌더러 말은 믿지 않음
const { dialog, shell } = require('electron');
const fs = require('fs'), path = require('path'), cp = require('child_process');
const perm = require('./perm');

let host = { getWin: () => null, openPermissions: () => {} };
const init = h => { host = h; };

const CAP = { read: '파일 읽기', write: '파일 쓰기', shell: '명령 실행' };
const lastOff = {};
const box = (o) => dialog.showMessageBox(host.getWin() || undefined, { noLink: true, ...o });

// 경로를 실제 경로로 풀기(없는 파일은 가장 가까운 기존 상위 폴더 기준) → ../ · 심볼릭 링크 탈출 차단
function real(p) {
  let cur = path.resolve(p); const rest = [];
  for (;;) {
    try { return path.join(fs.realpathSync.native(cur), ...rest.reverse()); }
    catch (e) { const par = path.dirname(cur); if (par === cur) return path.resolve(p); rest.push(path.basename(cur)); cur = par; }
  }
}
const inside = (p, root) => { const r = path.relative(root, p); return r === '' || (!r.startsWith('..') && !path.isAbsolute(r)); };
const roots = () => perm.get().folders.map(f => real(f));
function resolve(p) {
  const rs = roots();
  if (!rs.length) throw new Error('허용된 폴더가 없어요. 권한 설정에서 폴더를 추가해야 해요');
  p = String(p == null ? '' : p).trim();
  if (!p) throw new Error('경로가 비어 있어요');
  const abs = path.isAbsolute(p) ? p : path.resolve(perm.get().folders[0], p);
  const r = real(abs);
  if (!rs.some(x => inside(r, x))) throw new Error('허용된 폴더 밖이에요: ' + abs + '\n허용된 폴더: ' + perm.get().folders.join(', '));
  return { abs: path.resolve(abs), real: r, isRoot: rs.includes(r) };
}

// 권한 확인: off면 설정을 열지 물어보고, ask면 실행 직전에 내용을 보여 주고 허락받음
async function gate(cap, what, detail) {
  const mode = perm.get()[cap];
  if (mode === 'off') {
    if (!lastOff[cap] || Date.now() - lastOff[cap] > 20000) {
      lastOff[cap] = Date.now();
      const r = await box({ type: 'info', title: '권한이 꺼져 있어요', message: `에이전트가 '${CAP[cap]}' 권한을 쓰려고 해요.`, detail: what + '\n\n권한 설정에서 직접 켜야 쓸 수 있어요.', buttons: ['권한 설정 열기', '닫기'], defaultId: 0, cancelId: 1 });
      if (r.response === 0) host.openPermissions();
    }
    throw new Error(`${CAP[cap]} 권한이 꺼져 있어요. 사용자가 권한 설정에서 허용해야 해요`);
  }
  if (mode === 'ask') {
    const sh = cap === 'shell';
    const r = await box({ type: 'question', title: '에이전트 권한 요청', message: `에이전트가 '${CAP[cap]}'을(를) 하려고 해요`, detail: what + (detail ? '\n\n' + detail : ''), buttons: sh ? ['이번만 실행', '거절'] : ['이번만 허용', '항상 허용', '거절'], defaultId: sh ? 1 : 2, cancelId: sh ? 1 : 2 });
    if (r.response === (sh ? 1 : 2)) throw new Error('사용자가 거절했어요');
    if (!sh && r.response === 1) perm.setMode(cap, 'allow');
  }
}

const isText = buf => { for (let i = 0; i < Math.min(buf.length, 4096); i++) if (buf[i] === 0) return false; return true; };
const fmtSize = n => n < 1024 ? n + 'B' : n < 1048576 ? (n / 1024).toFixed(1) + 'KB' : (n / 1048576).toFixed(1) + 'MB';
const clip = (t, n) => t.length > n ? t.slice(0, n) + '\n…(이하 생략)' : t;

const OPS = {
  async roots() { const f = perm.get().folders; return f.length ? '허용된 폴더:\n' + f.join('\n') : '허용된 폴더가 없어요. 사용자가 권한 설정에서 폴더를 추가해야 해요'; },

  async list(a) {
    const t = resolve(a.path); await gate('read', '폴더 목록 보기\n' + t.abs);
    const ents = fs.readdirSync(t.real, { withFileTypes: true }).sort((x, y) => (y.isDirectory() - x.isDirectory()) || x.name.localeCompare(y.name));
    const L = ents.slice(0, 300).map(e => { if (e.isDirectory()) return '[폴더] ' + e.name; let s = ''; try { s = ' (' + fmtSize(fs.statSync(path.join(t.real, e.name)).size) + ')'; } catch (x) {} return e.name + s; });
    return `${t.abs} — ${ents.length}개` + (ents.length > 300 ? ' (300개만 표시)' : '') + '\n' + L.join('\n');
  },

  async read(a) {
    const t = resolve(a.path); await gate('read', '파일 읽기\n' + t.abs);
    const st = fs.statSync(t.real); if (!st.isFile()) throw new Error('파일이 아니에요');
    if (st.size > 8 * 1048576) throw new Error('파일이 너무 커요 (' + fmtSize(st.size) + '). 8MB까지만 읽어요');
    const buf = fs.readFileSync(t.real); if (!isText(buf)) throw new Error('텍스트 파일이 아니에요');
    const tx = buf.toString('utf8'), s0 = Math.max(0, parseInt(a.start, 10) || 0), L = 3000;
    if (s0 >= tx.length) return '끝까지 다 읽었어요 (전체 ' + tx.length + '자)';
    const e = Math.min(tx.length, s0 + L);
    return `${path.basename(t.abs)} (${s0 + 1}~${e}자 / 전체 ${tx.length}자)\n${tx.slice(s0, e)}` + (e < tx.length ? `\n(이어 읽으려면 start:${e})` : '');
  },

  async write(a) {
    const t = resolve(a.path); if (t.isRoot) throw new Error('허용 폴더 자체에는 쓸 수 없어요');
    const c = String(a.content == null ? '' : a.content); if (c.length > 2e6) throw new Error('내용이 너무 길어요 (2MB까지)');
    const ex = fs.existsSync(t.real), app = a.append === true || a.append === 'true';
    await gate('write', (ex ? (app ? '파일 끝에 덧붙이기' : '기존 파일 덮어쓰기') : '새 파일 만들기') + '\n' + t.abs, '내용 미리보기:\n' + clip(c, 600));
    fs.mkdirSync(path.dirname(t.real), { recursive: true });
    (app ? fs.appendFileSync : fs.writeFileSync)(t.real, c, 'utf8');
    return `${app ? '덧붙였어요' : ex ? '덮어썼어요' : '만들었어요'}: ${t.abs} (${c.length}자)`;
  },

  async search(a) {
    const t = resolve(a.path || perm.get().folders[0]); const q = String(a.query || '').trim().toLowerCase(); if (!q) throw new Error('query가 비어 있어요');
    await gate('read', `파일 검색 "${q}"\n${t.abs}`);
    const hits = [], t0 = Date.now(), skip = /^(node_modules|\.git|\.cache|dist|build|__pycache__)$/;
    let scanned = 0;
    const walk = (d, depth) => {
      if (hits.length >= 20 || depth > 6 || Date.now() - t0 > 5000 || scanned > 4000) return;
      let ents; try { ents = fs.readdirSync(d, { withFileTypes: true }); } catch (e) { return; }
      for (const e of ents) {
        if (hits.length >= 20) return; const f = path.join(d, e.name);
        if (e.isDirectory()) { if (!skip.test(e.name)) walk(f, depth + 1); continue; }
        if (!e.isFile()) continue; scanned++;
        if (e.name.toLowerCase().includes(q)) { hits.push(f + '  (파일 이름)'); continue; }
        try { const st = fs.statSync(f); if (st.size > 524288) continue; const b = fs.readFileSync(f); if (!isText(b)) continue;
          const ls = b.toString('utf8').split('\n'); const i = ls.findIndex(l => l.toLowerCase().includes(q));
          if (i >= 0) hits.push(`${f}:${i + 1}  ${ls[i].trim().slice(0, 120)}`); } catch (x) {}
      }
    };
    walk(t.real, 0);
    return hits.length ? hits.join('\n') + (hits.length >= 20 ? '\n(20개까지만 표시)' : '') : '찾지 못했어요 (' + scanned + '개 파일 확인)';
  },

  async mkdir(a) { const t = resolve(a.path); await gate('write', '폴더 만들기\n' + t.abs); fs.mkdirSync(t.real, { recursive: true }); return '폴더를 만들었어요: ' + t.abs; },

  async move(a) {
    const s = resolve(a.from), d = resolve(a.to); if (s.isRoot || d.isRoot) throw new Error('허용 폴더 자체는 옮길 수 없어요');
    if (!fs.existsSync(s.real)) throw new Error('원본이 없어요'); if (fs.existsSync(d.real)) throw new Error('이미 같은 이름이 있어요: ' + d.abs);
    await gate('write', `이동/이름 바꾸기\n${s.abs}\n→ ${d.abs}`);
    fs.mkdirSync(path.dirname(d.real), { recursive: true }); fs.renameSync(s.real, d.real); return `옮겼어요: ${s.abs} → ${d.abs}`;
  },

  async trash(a) {
    const t = resolve(a.path); if (t.isRoot) throw new Error('허용 폴더 자체는 지울 수 없어요'); if (!fs.existsSync(t.real)) throw new Error('없는 파일이에요');
    await gate('write', '휴지통으로 보내기\n' + t.abs); await shell.trashItem(t.real); return '휴지통으로 보냈어요: ' + t.abs;
  },

  async run(a) {
    const cmd = String(a.command || '').trim(); if (!cmd) throw new Error('command가 비어 있어요'); if (cmd.length > 2000) throw new Error('명령이 너무 길어요');
    const cwd = resolve(a.cwd || perm.get().folders[0]);
    await gate('shell', '명령:\n' + cmd + '\n\n위치: ' + cwd.abs, '이 명령은 허용 폴더 밖에도 영향을 줄 수 있어요. 내용을 꼭 확인하세요.');
    return new Promise(res => cp.exec(cmd, { cwd: cwd.real, timeout: 30000, maxBuffer: 1048576, windowsHide: true }, (err, so, se) => {
      const out = clip(String(so || ''), 2500), er = clip(String(se || ''), 1000);
      res(`종료 코드 ${err ? (err.killed ? '시간 초과(30초)' : err.code) : 0}\n${out}${er ? '\n[오류 출력]\n' + er : ''}`.trim());
    }));
  },
};

async function run(op, args) {
  if (!Object.prototype.hasOwnProperty.call(OPS, op)) throw new Error('없는 도구예요: ' + op);
  return OPS[op](args && typeof args === 'object' ? args : {});
}
module.exports = { init, run, _test: { real, inside, resolve } };
