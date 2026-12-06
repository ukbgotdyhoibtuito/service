# Local AI Studio 데스크톱 앱 — 인수인계서

다른 AI(GPT 등)나 사람이 이어받아도 바로 이해할 수 있게 쓴 문서입니다.

## 목표
`local-ai-studio.html`(단일 HTML, 브라우저 로컬 AI)을 Electron 데스크톱 프로그램으로 만든다.
- 에이전트 접근 권한 확대 (파일·명령 실행). 단, **권한 설정 페이지에서 사용자가 직접 허용**해야 동작
- 프로그램다운 UI/UX, **기본 다크 모드**, 지금의 탁한(따뜻한 회갈색) 색 대신 깔끔한 중립 색
- 웹보다 좋은 성능 (WebGPU 플래그, 백그라운드 스로틀 해제, 넉넉한 저장소)

## 지켜야 할 원칙 (사용자 요청)
- 브랜치 없이 main에 바로 커밋·푸시. 기능 하나 끝날 때마다 커밋
- 기존 사이트(`local-ai-studio.html`)는 요청 범위 밖은 건드리지 않음. 웹에서는 동작이 달라지면 안 됨
  (데스크톱 전용 코드는 전부 `window.laisDesktop`이 있을 때만 켜짐)
- 한도를 아껴 쓸 것

## 구조
```
desktop/
  package.json          electron / electron-builder 설정, npm 스크립트
  main.js               메인 프로세스: 창, app:// 프로토콜, 메뉴, 권한 IPC, 파일·명령 도구
  preload.js            window.laisDesktop 브리지 (contextIsolation)
  theme.css             데스크톱 전용 다크 테마 덮어쓰기 (사이트 CSS 변수 재정의)
  permissions.html      권한 설정 페이지 (별도 창)
  scripts/sync.js       ../local-ai-studio.html → renderer/index.html 복사 (renderer/는 git 무시)
  HANDOVER.md           이 문서
```
- 앱은 사이트 HTML을 복사해서 `app://local/index.html`로 띄운다. HTML을 고치면 `npm start`가 다시 복사함
- 권한 데이터: `userData/permissions.json` (기능별 off/ask/allow + 허용 폴더 목록)

## 권한 모델
| 기능 | 값 | 설명 |
|---|---|---|
| 파일 읽기 | off / ask / allow | 허용 폴더 안에서만 |
| 파일 쓰기·이동·휴지통 | off / ask / allow | 허용 폴더 안에서만, 삭제는 휴지통으로 |
| 명령 실행 | off / ask | **항상 매번 확인** (allow 없음) |
- 기본값은 전부 off. 에이전트가 off인 기능을 쓰려 하면 "권한 설정을 열까요?" 대화상자가 뜬다
- ask 모드: 실행 직전 네이티브 대화상자(허용 / 이번만 / 거절)에 정확한 동작을 보여 줌
- 경로는 `realpath`로 풀어서 허용 폴더 안인지 검사 (`..`, 심볼릭 링크 탈출 차단)

## 에이전트 도구 (HTML의 `TOOLS`에 데스크톱일 때만 추가)
`fs_roots`, `fs_list`, `fs_read`, `fs_write`, `fs_search`, `fs_mkdir`, `fs_move`, `fs_trash`, `run_command`
- 한 번에 쓸 수 있는 도구 횟수: 웹 6회, 데스크톱 12회

## 진행 상황
- [x] 1. 앱 껍데기 + 다크 테마
- [x] 2. 권한 설정 페이지 + 파일·명령 IPC
- [x] 3. 에이전트 도구 연결
- [x] 4. exe/dmg/AppImage 자동 빌드 (GitHub Actions `desktop-build.yml`)

## 실행·빌드
```
cd desktop
npm install
npm start              # 개발 실행
npm run dist           # 현재 OS용 설치 파일 (desktop/dist/)
```
GitHub의 Actions 탭 → "desktop-build" → Run workflow 로 Windows·Mac·Linux 설치 파일을 받을 수 있음.

## 주의 / 알려진 한계
- 로컬 모델 다운로드(Hugging Face)와 CDN 스크립트는 인터넷이 필요함 (사이트와 동일)
- 코드 서명 안 함 → Windows SmartScreen / macOS Gatekeeper 경고가 뜰 수 있음
- 다른 계정·도구에서 같은 파일에 커밋이 올라올 수 있으니 작업 전에 `git pull`부터
