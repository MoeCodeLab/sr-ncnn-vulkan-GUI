# SR GUI

<p align="center">
  <a href="README.md">简体中文</a> |
  <a href="README.en.md">English</a> |
  <a href="README.ja.md">日本語</a> |
  <strong>한국어</strong>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg" alt="Python >= 3.10">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/UI-PySide6%20(Qt%206)-41CD52.svg" alt="PySide6">
</p>

[sr-vulkan](https://github.com/MoeCodeLab/sr-ncnn-vulkan)(ncnn + Vulkan)과 PySide6(Qt 6)로 제작된 크로스 플랫폼(Windows / macOS / Linux) 오프라인 초해상도(Super-Resolution) 데스크톱 애플리케이션입니다. 이미지 및 동영상 일괄 업스케일링, 전후 비교, 동영상 재생, 모델 관리 기능을 제공합니다.

## 주요 기능

- **이미지 일괄 초해상도**: 파일·폴더 드래그 앤 드롭, 작업 대기열 제어(일시 정지 / 재개 / 취소 / 실패 항목 재시도), 동시 처리 수 및 파일 충돌 정책 설정을 지원합니다. 애니메이션 이미지를 포함한 다양한 포맷(PNG, JPG/JPEG, WebP, AVIF, GIF, APNG, JPEG XL, TIFF, BMP, HEIC/HEIF, PSD 등)을 처리할 수 있습니다.
- **동영상 초해상도**: FFmpeg 파이프라인 기반의 동영상 일괄 업스케일링으로 진행률 및 예상 남은 시간(ETA) 표시, 일시 정지/이어하기, VFR 감지 및 확인, 오디오·자막 트랙 처리를 지원합니다.
- **전후 비교 및 동영상 재생**: 분할 슬라이더와 동기화된 확대·이동이 가능한 비교 캔버스, 단일 이미지 빠른 미리보기 실행, 애니메이션 이미지 동기화 재생을 제공합니다. 동영상 플레이어 페이지에서는 두 동영상의 동기화 비교와 `libmpv` 기반 하드웨어 가속 단일 동영상 재생(미설정 시 FFmpeg 파이프라인으로 자동 폴백)을 지원합니다.
- **모델 관리 및 온디맨드 다운로드**: `waifu2x`, `realcugan`, `realsr`, `realesrgan` 엔진을 지원합니다. 앱 내에서 원격 모델 매니페스트를 동기화하고 개별 모델을 바로 다운로드할 수 있으며, 사용자 정의 `.param` / `.bin` 모델의 등록과 편집도 가능합니다.
- **데스크톱 사용성**: 시스템 연동 / 라이트 / 다크 테마, 12개 UI 언어(시스템 언어 자동 감지 및 아랍어 RTL 레이아웃 포함), 환경 상태 진단, 네트워크 프록시 설정을 지원합니다.

## 빠른 시작

### 사전 빌드된 릴리스 다운로드

[GitHub Releases](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI/releases)에서 사용 중인 플랫폼에 맞는 패키지를 다운로드하세요.

| 플랫폼 | 배포 형식 |
| :--- | :--- |
| Windows (x64) | `.7z` 포터블 압축 파일 |
| macOS (Apple Silicon + Intel) | Universal2 `.dmg` 이미지 |
| Linux (x64, glibc 2.39+) | `.AppImage` |
| Ubuntu (amd64) | `.deb` 패키지 |

### 외부 의존성 안내 (미포함)

배포 패키지 용량을 줄이고 오픈소스 라이선스를 준수하기 위해 모델 가중치, FFmpeg, libmpv는 애플리케이션에 **포함되어 있지 않습니다**.

- **모델 가중치**: 앱 내 **모델 관리** 페이지에서 매니페스트를 동기화해 원하는 모델을 바로 다운로드하거나, [MoeCodeLab/sr-ncnn-vulkan-models](https://github.com/MoeCodeLab/sr-ncnn-vulkan-models)에서 직접 받은 뒤 **설정**에서 모델 경로(`models_dir`)를 지정하세요.
- **FFmpeg / FFprobe (선택 사항)**: 동영상 초해상도 및 FFmpeg 기반 동영상 미리보기·비교에만 필요합니다(이미지 초해상도 및 이미지 비교는 FFmpeg 없이 동작합니다). [ffmpeg.org](https://ffmpeg.org)에서 다운로드한 뒤 **설정**의 `ffmpeg_dir`에 지정하거나 시스템 `PATH`에 추가하세요.
- **libmpv (선택 사항)**: 단일 동영상의 하드웨어 가속 고프레임 재생에 사용됩니다. [mpv Releases](https://github.com/mpv-player/mpv/releases) 또는 시스템 패키지 관리자를 통해 설치하고 **설정**에서 `libmpv_path`를 지정하세요(미설정 시 FFmpeg 재생으로 자동 폴백됩니다).

## 개발 환경 설정

요구 사항: **Python >= 3.10** 및 Vulkan 지원 GPU 드라이버.

```bash
# 저장소 클론
git clone https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI.git
cd sr-ncnn-vulkan-GUI

# 프로젝트 및 개발용 의존성 설치
pip install -e ".[dev]"

# 애플리케이션 실행
sr-gui
# 또는
python -m sr_gui
```

## 테스트 및 코드 검사

```bash
# 테스트 스위트 실행
pytest -v tests/

# 린트 및 포맷 검사
ruff check src tests scripts
ruff format --check src tests scripts

# 정적 타입 검사
mypy src/sr_gui
```

## 패키징 빌드

```bash
python scripts/build_package.py
```

패키징 스크립트는 Qt 번역 파일을 컴파일하고, 모델 가중치와 FFmpeg 바이너리를 제외한 PyInstaller `--onedir --windowed` 번들을 생성합니다.

## 라이선스 및 서드파티 고지

- 본 프로젝트는 **BSD 3-Clause License**를 따릅니다. 자세한 내용은 [LICENSE](LICENSE)를 참고하세요.
- 동적 링크 또는 사용되는 서드파티 오픈소스 구성 요소(PySide6 / Qt 6, sr-vulkan-plugin-heif / libheif, sr-vulkan 등)의 라이선스 고지는 [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md)에서 확인할 수 있습니다.
