<div align="center">

# 간란 번역 · Ganlan Translate (Lip 커뮤니티 포크)

**VRChat을 위한 실시간 음성 및 공간 스크린샷 번역기**

> 이 저장소는 [ganlanqwq/GanlanTranslate](https://github.com/ganlanqwq/GanlanTranslate)(MIT 라이선스)를 기반으로 한 2차 개발 포크이며, 원작자의 저작권 표시·특별 감사·내장 용어집을 그대로 유지합니다.
> 이 포크의 버그 제보나 기능 건의는 원작자가 아닌 **[passionlip2020/GanlanTranslate](https://github.com/passionlip2020/GanlanTranslate/issues)** 에 등록해 주세요.

[简体中文](README.md) · [English](README.en.md) · [日本語](README.ja.md) · **한국어**

[포크 최신 버전 다운로드](https://github.com/passionlip2020/GanlanTranslate/releases/latest) · [원본 프로젝트](https://github.com/ganlanqwq/GanlanTranslate) · [MIT 라이선스](LICENSE.md)

<img src="images/screenshot-v2.png" alt="간란 번역 v2 메인 화면" width="860">

</div>

## v2 포크 3대 핵심 신기능

### 1. VR 내 공간 스크린샷 번역 (VR Spatial Screenshot Translation)
- **손만 들면 뷰파인더 표시 & 제자리 번역**: SteamVR에서 한 손을 머리 옆에 약 0.2초 올리면 중앙 정렬된 다크 글래스 뷰파인더가 나타납니다(그립으로 크기·거리 조절, 그립+스틱으로 위치 미세 조정, 설정에서 원클릭 중앙 초기화). 트리거를 가볍게 누르면 게임 내 원문 위치 위에 번역문이 바로 오버레이되며, 최대 3개까지 동시에 고정할 수 있습니다.
- **클라우드 비전 OCR / 로컬 RapidOCR 듀얼 모드 + D3D11 ROI 크롭**: 고정밀 클라우드 OCR 또는 무료 오프라인 RapidOCR을 자유롭게 선택하고 D3D11 GPU 크롭으로 빠르게 처리합니다.
- **가리키면「원문 + 번역」동시 표시 (VRChat AFK 없음)**: 번역 블록에 컨트롤러 레이저를 가리키면 잘림 없이 **원문과 번역을 함께 보여주는** 독립 툴팁이 표시됩니다(`VROverlayInputMethod_None` 완전 패시브 구조로 AFK 미발생). 트리거 더블탭으로 닫습니다.

### 2. VR 내 플로팅 가상 키보드 입력 (VR Floating Virtual Keyboard)
- **3개 국어 입력기 + 레이저 & 직접 터치 타이핑**: VRChat 전용 제로 AFK 다크 글래스 가상 키보드로, 원거리 레이저 클릭과 근거리 직접 찌르기(포크) 타이핑을 모두 지원합니다. **중국어(자동 보정·개인 사전 병음), 일본어(가나/한자 변환), 영어 및 기호 페이지**를 내장했습니다.
- **넓어진 키캡으로 오타 방지 & 커서 편집**: 레이아웃을 `1560×680`(키 간격 `10px`, 기본 폭 `0.68 m`)으로 넓혀 오타를 줄였으며, 미리보기 바 터치 커서 이동, 좌우 커서 키, 음성 받아쓰기(Dictation) 및 원탭 전송을 지원합니다.
- **직관적인 공간 제스처**: **그립(Grip)** 으로 잡은 상태에서 **트리거를 누른 채 앞뒤로 밀고 당기면 제자리 확대/축소**, **스틱을 위아래로 움직이면 키보드 거리 조절**이 가능합니다.

### 3. 자기 번역 전송 전 확인 & AI 음성·초안 교정 (Self-Translation Confirm & AI Correction)
- **전송 전 확인으로 오역·오발송 방지**: 「전송 전 확인」 모드를 켜면 음성 인식 결과와 번역 초안(역번역 포함)이 대기 영역에 잠시 머물며, 확인 후 원탭으로 VRChat 채팅박스에 전송할 수 있습니다.
- **음성 구두 교정 & 시각적 Diff 하이라이트**: 전체를 다시 말할 필요 없이 “X를 Y로 바꿔줘”처럼 말로 수정 지시를 내리면 AI가 초안을 정확히 고치고 변경된 부분을 Diff 하이라이트로 보여줍니다.
- **가상 키보드 수정·받아쓰기·원클릭 실행 취소(Undo)**: 대기 중인 초안은 언제든 VR 키보드로 직접 수정하거나 음성 받아쓰기로 이어 쓰고, 원클릭 **실행 취소(Undo)** 또는 지우기가 가능합니다.

### 기타 v2 UX 및 아키텍처 개선
- **초고속 순수 스위치(기본 켜짐) + VRC 마이크 동기화 스위치(기본 꺼짐)**: 끄는 즉시 오디오 캡처와 원격 세션 종료(대기 과금 없음); VRChat 음소거 상태와 무관하게 자기 번역 사용 가능.
- **다크 글래스 VR 오버레이(SteamVR 대시보드 제거)**: 모든 설정을 VR 오버레이 내부로 통합하고, 상단 바 「자기 / 상대 / 스크린샷」 확대·직접 클릭 전환 + 오작동 방지 잠금 버튼 + 접기 복원 대형 자석 히트박스 적용.
- **컴팩트 데스크톱 UI & 영역 지정 스크린샷 번역**: 스크롤 고정 상단 바, 실행 시 데스크톱 통합+VR 오버레이 자동 실행(`--manual`, SteamVR 자동 실행 안 함), 단축키 **`Alt+Shift+Q`** 로 멀티 모니터/혼합 DPI 전체 화면 드래그 번역 및 원문·번역 동시 호버 툴팁 지원.

## 다운로드 및 빠른 시작

1. [Releases](https://github.com/passionlip2020/GanlanTranslate/releases/latest)에서 `GanlanTranslate-v2.0.0-fork-win64.zip`을 다운로드하고 압축을 풉니다.
2. `GanlanTranslate.exe`를 실행합니다(Windows SmartScreen 경고가 뜨면 「추가 정보」 → 「실행」 선택).
3. 「모델 및 API」에서 클라우드 API Key(Alibaba DashScope / OpenAI 호환 등)를 입력하거나 로컬 ASR/번역/OCR 모델을 선택합니다.
4. VRChat 메뉴 → `Options` → `OSC` → `Enable`을 켠 뒤 바로 사용하세요.

- 시스템 요구 사항: Windows 10 / 11 (64-bit), VR 오버레이 사용 시 SteamVR 필요.
- 내장 용어집(`terminology/ja.csv`) 및 기본 핫워드는 원본 그대로 포함되어 있습니다.
