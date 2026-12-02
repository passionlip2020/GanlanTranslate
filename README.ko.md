<div align="center">

# 간란 번역 · Ganlan Translate (Lip 커뮤니티 포크)

**VRChat을 위한 실시간 음성 및 공간 스크린샷 번역기**

> 이 저장소는 [ganlanqwq/GanlanTranslate](https://github.com/ganlanqwq/GanlanTranslate)(MIT 라이선스)를 기반으로 한 2차 개발 포크이며, 원작자의 저작권 표시·특별 감사·내장 용어집을 그대로 유지합니다.
> 이 포크의 버그 제보나 기능 건의는 원작자가 아닌 **[passionlip2020/GanlanTranslate](https://github.com/passionlip2020/GanlanTranslate/issues)** 에 등록해 주세요.

[简体中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · **한국어**

[포크 최신 버전 다운로드](https://github.com/passionlip2020/GanlanTranslate/releases/latest) · [원본 프로젝트](https://github.com/ganlanqwq/GanlanTranslate) · [MIT 라이선스](LICENSE.md)

<img src="images/screenshot.jpg" alt="간란 번역 메인 화면" width="860">

</div>

## 이 포크의 주요 변경 사항 (v2 UX & 아키텍처 개편)

- **초고속 순수 스위치 전환 (기본 켜짐)**: 자기 번역 / 상대 번역 / 스크린샷 번역을 지연 없는 빠른 토글로 개편했으며, 끄면 즉시 오디오 캡처와 원격 세션을 중단합니다(대기 과금 없음). **「VRC 마이크 상태 동기화」** 스위치(기본 꺼짐)를 추가해 VRChat 음소거 상태와 무관하게 자기 번역을 사용할 수 있습니다.
- **다크 글래스 VR 플로팅 HUD (SteamVR 대시보드 제거)**: SteamVR 대시보드 탭을 제거하고 모든 설정을 VR 오버레이 내부 설정 화면으로 통합했습니다. 상단 바의 **자기 / 상대 / 스크린샷** 버튼을 확대해 직접 클릭 전환할 수 있으며, 오작동 방지 잠금 버튼과 접기 복원 버튼의 대형 자석 히트박스를 추가했습니다.
- **VR 공간 스크린샷 번역 강화**: 클라우드 비전 OCR / 로컬 RapidOCR 듀얼 모드, D3D11 ROI 크롭, 최대 3개 결과 고정, 번역 블록에 컨트롤러 레이저를 가리키면 잘림 없이 **「원문」과「번역」을 동시에 표시**하는 독립 툴팁 오버레이, 뷰파인더 중앙 정렬 및 스틱 드리프트 방지를 지원합니다.
- **VR 플로팅 키보드 전면 개편**: VR 오버레이와 동일한 다크 글래스 스타일을 적용하고 오타 방지를 위해 키 폭을 넓혔습니다(`1560×680`, 기본 `0.68 m`). 제스처는 **그립 + 트리거 앞뒤 밀고 당기기 = 제자리 확대/축소**, **그립 + 스틱 상하 = 거리 조절**로 개선되었습니다.
- **컴팩트 데스크톱 UI & 영역 지정 스크린샷 번역**: 스크롤 시 고정되는 상단 바와 간결한 홈 화면·4탭 설정으로 재구성했으며, 실행 시 데스크톱 통합 오버레이와 VR 오버레이를 자동 실행합니다(`--manual` 사용으로 SteamVR 자동 실행 안 함). 단축키 **`Alt+Shift+Q`** 로 멀티 모니터/혼합 DPI 환경에서도 전체 화면 드래그 번역 및 원문·번역 동시 호버 툴팁을 사용할 수 있습니다.

## 다운로드 및 빠른 시작

1. [Releases](https://github.com/passionlip2020/GanlanTranslate/releases/latest)에서 `GanlanTranslate-v2.0.0-fork-win64.zip`을 다운로드하고 압축을 풉니다.
2. `GanlanTranslate.exe`를 실행합니다(Windows SmartScreen 경고가 뜨면 「추가 정보」 → 「실행」 선택).
3. 「모델 및 API」에서 클라우드 API Key(Alibaba DashScope / OpenAI 호환 등)를 입력하거나 로컬 ASR/번역/OCR 모델을 선택합니다.
4. VRChat 메뉴 → `Options` → `OSC` → `Enable`을 켠 뒤 바로 사용하세요.

- 시스템 요구 사항: Windows 10 / 11 (64-bit), VR 오버레이 사용 시 SteamVR 필요.
- 내장 용어집(`terminology/ja.csv`) 및 기본 핫워드는 원본 그대로 포함되어 있습니다.
