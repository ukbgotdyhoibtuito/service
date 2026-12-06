# Local AI Studio (Python) — 인수인계서

다른 AI(GPT 등)나 사람이 이어받아도 바로 이해할 수 있게 쓴 문서입니다.

## 목적 (기존 Local AI Studio와 동일)
내 PC 안에서만 돌아가는 AI 작업실. 모델 파일을 한 번 받아 두면 이후엔 인터넷 없이, 데이터가 밖으로 나가지 않고 대화한다.
기존 `local-ai-studio.html`(브라우저/WebGPU)과 `desktop/`(Electron)의 **코드는 쓰지 않는다**. 가져온 것은 목적과 로고(✳ + "Local AI Studio")뿐.
이 폴더는 엔진부터 새로 만든 파이썬 프로그램이다.

## 지켜야 할 원칙 (사용자 요청)
- 브랜치 없이 main에 바로 커밋·푸시, 기능 하나 끝날 때마다 커밋
- 요청하지 않은 합치기·구조 변경 금지 (기존 사이트·desktop/ 폴더는 건드리지 않음)
- 한도를 아껴 쓸 것. 기본 다크 모드, 깔끔한 색. 완전 로컬(모델 다운로드 외 외부 통신 없음)

## 왜 파이썬인가
- 추론 코어는 어차피 C/C++(llama.cpp)이고 파이썬은 "지휘자" 역할이라 속도 손해가 거의 없다
- 브라우저(WebGPU)와 달리 CUDA / Metal / Vulkan / AVX 같은 네이티브 가속을 그대로 쓰고, 메모리를 mmap으로 직접 다룬다
- 브라우저 탭 메모리 한계, 모델 로딩 때 화면 멈춤이 없다

## 엔진 설계 ("LAIS Core")
llama.cpp를 그대로 감싼 것이 아니라, 아래 계층을 직접 만들었다. 추론 커널만 `llama-cpp-python`을 쓴다.

| 계층 | 파일 | 하는 일 |
|---|---|---|
| GGUF 리더 | `lais/gguf.py` | 모델을 로드하기 전에 헤더만 읽어 레이어 수·컨텍스트·KV 크기 파악 (의존성 0) |
| 하드웨어 프로파일러 | `lais/hw.py` | CPU 물리/논리 코어, ISA(AVX2/AVX512/NEON), RAM 여유, NVIDIA VRAM 여유, Apple 통합 메모리 |
| 자동 튜너 | `lais/tuner.py` | 위 두 정보로 GPU 오프로드 레이어 수, 컨텍스트, KV 캐시 양자화, 배치, 스레드를 계산하고 이유를 설명 |
| 로드 사다리 | `lais/engine.py` | 로드 실패(메모리 부족 등) 시 자동으로 한 단계씩 낮춰 재시도 (flash 끄기 → GPU 레이어 절반 → 컨텍스트 절반) |
| 모델 관리자 | `lais/models.py` | 카탈로그, 이어받기(Range) 다운로더, 내 PC 적합도(쾌적/보통/느림/불가) 판정 |
| 서버 | `lais/server.py` | 표준 라이브러리만 쓰는 로컬 서버(127.0.0.1). SSE 스트리밍, OpenAI 호환 `/v1/*` |
| 저장소 | `lais/store.py` | 설정·채팅 JSON (`~/.local-ai-studio/`, 환경변수 `LAIS_HOME`으로 변경) |
| UI | `lais/ui/index.html` | 단일 HTML, 기본 다크 |

성능 포인트: 멀티턴에서 이전 대화의 KV 캐시를 접두 일치로 재사용(첫 토큰 지연 최소화), 토큰마다 즉시 flush(TCP_NODELAY),
생성 중단은 토큰 단위로 즉시, 하드웨어 프로파일은 시작 때 1회만 측정, 모델 로드는 백그라운드 스레드(화면 안 멈춤),
실측 tok/s를 모델별로 저장해 다음에 보여 줌.

## 보안·프라이버시
- 서버는 127.0.0.1에만 바인딩, Host 헤더 검사(DNS 리바인딩 방지), 브라우저 요청은 같은 Origin만 허용
- 외부 통신은 모델 다운로드(huggingface.co)뿐. `--offline`이면 그것도 막음. 분석·원격 로깅 없음

## 실행
```
python install.py      # 하드웨어에 맞는 llama-cpp-python 휠 자동 선택 설치
python -m lais         # 서버 시작 + (pywebview 있으면 창, 없으면 브라우저)
python -m unittest discover -s tests -v
```
`LAIS_BACKEND=mock python -m lais` 는 모델 없이 UI·서버만 시험하는 모의 엔진.

## 검증 상태
- 작성 환경은 외부망이 막혀 있어 **실제 모델 추론은 시험하지 못했다.** GGUF 파서·튜너·다운로더 로직·서버·UI는 모의 엔진과 합성 GGUF로 시험함
- 카탈로그의 HuggingFace 파일명은 기억 기반이라 틀릴 수 있음 → `lais/catalog.json`만 고치면 되고, UI의 "직접 추가"로 아무 GGUF 주소나 받을 수 있음

## 로드맵 (미구현)
1. 이미지 생성 (stable-diffusion.cpp 백엔드, `engine.py`와 같은 플러그인 형태)
2. 자막 추출 (faster-whisper)
3. 이미지 첨부(비전 모델, mmproj)
4. 에이전트 도구 (파일·명령, 권한 설정 페이지에서 사용자가 직접 허용 — `desktop/HANDOVER.md`의 권한 모델 참고)
5. 단일 실행 파일 패키징(PyInstaller)
