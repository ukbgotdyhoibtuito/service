const CAPS = [
  { k: 'read', t: '파일 읽기', s: '폴더 목록 보기, 파일 내용 읽기, 검색', opts: [['off', '끔'], ['ask', '물어보기'], ['allow', '항상 허용']] },
  { k: 'write', t: '파일 쓰기', s: '만들기, 수정, 이동, 휴지통으로 보내기', opts: [['off', '끔'], ['ask', '물어보기'], ['allow', '항상 허용']] },
  { k: 'shell', t: '명령 실행', s: '터미널 명령 실행 (매번 확인)', opts: [['off', '끔'], ['ask', '매번 물어보기']] },
];
const $ = id => document.getElementById(id);
let P = null;
async function load() { P = await permApi.get(); draw(); }
function draw() {
  $('caps').innerHTML = '';
  for (const c of CAPS) {
    const r = document.createElement('div'); r.className = 'row';
    const l = document.createElement('div'); const b = document.createElement('b'); b.textContent = c.t; const s = document.createElement('div'); s.className = 's'; s.textContent = c.s; l.append(b, s);
    const sg = document.createElement('div'); sg.className = 'seg';
    for (const [v, n] of c.opts) {
      const x = document.createElement('button'); x.textContent = n;
      x.className = (P[c.k] === v ? 'on ' : '') + (v === 'off' ? 'off' : v === 'allow' ? 'warn' : '');
      x.onclick = async () => { await permApi.setMode(c.k, v); load(); };
      sg.append(x);
    }
    r.append(l, sg); $('caps').append(r);
  }
  $('fl').innerHTML = '';
  if (!P.folders.length) { const e = document.createElement('div'); e.className = 'empty'; e.textContent = '아직 허용한 폴더가 없어요. 폴더를 추가해야 파일 도구를 쓸 수 있어요.'; $('fl').append(e); }
  for (const f of P.folders) {
    const d = document.createElement('div'); d.className = 'fl';
    const s = document.createElement('span'); s.textContent = f;
    const x = document.createElement('button'); x.textContent = '×'; x.title = '허용 해제';
    x.onclick = async () => { await permApi.removeFolder(f); load(); };
    d.append(s, x); $('fl').append(d);
  }
}
$('add').onclick = async () => { $('err').textContent = ''; try { await permApi.addFolder(); } catch (e) { $('err').textContent = String(e.message || e).replace(/^Error invoking remote method '[^']*': (Error: )?/, ''); } load(); };
load();
