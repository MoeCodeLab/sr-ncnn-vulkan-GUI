# SR GUI

<p align="center">
  <a href="README.md">简体中文</a> |
  <a href="README.en.md">English</a> |
  <strong>日本語</strong> |
  <a href="README.ko.md">한국어</a>
</p>

<p align="center">
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-BSD%203--Clause-blue.svg" alt="License: BSD 3-Clause"></a>
  <img src="https://img.shields.io/badge/Python-%3E%3D3.10-3776AB.svg" alt="Python >= 3.10">
  <img src="https://img.shields.io/badge/Platform-Windows%20%7C%20macOS%20%7C%20Linux-lightgrey.svg" alt="Platform">
  <img src="https://img.shields.io/badge/UI-PySide6%20(Qt%206)-41CD52.svg" alt="PySide6">
</p>

[sr-vulkan](https://github.com/MoeCodeLab/sr-ncnn-vulkan)（ncnn + Vulkan）と PySide6（Qt 6）で構築された、クロスプラットフォーム（Windows / macOS / Linux）対応のオフライン超解像デスクトップアプリです。画像・動画のバッチ超解像、処理前後の比較、動画再生、モデル管理を一体化しています。

## 主な機能

- **画像バッチ超解像**：ファイルやフォルダのドラッグ＆ドロップ投入、キュー操作（一時停止・再開・キャンセル・失敗項目の再試行）、並列数や出力競合ポリシーの設定に対応。アニメーション画像を含む幅広いフォーマット（PNG、JPG/JPEG、WebP、AVIF、GIF、APNG、JPEG XL、TIFF、BMP、HEIC/HEIF、PSD など）をサポート。
- **動画超解像**：FFmpeg パイプラインによるバッチ動画超解像。進捗・残り時間（ETA）表示、一時停止・レジューム、VFR 検出・確認、音声・字幕ストリーム処理に対応。
- **処理前後の比較＆動画再生**：分割スライダーおよび同期ズーム・パンを備えた比較キャンバス、単一画像のクイック試走、アニメーション画像の同期再生に対応。動画プレイヤーページでは 2 動画の同期比較のほか、`libmpv` によるハードウェアアクセラレーション再生（未設定時は FFmpeg へ自動フォールバック）をサポート。
- **モデル管理＆オンデマンドダウンロード**：`waifu2x`、`realcugan`、`realsr`、`realesrgan` エンジンに対応。アプリ内からマニフェスト同期とモデル単体ダウンロードが行えるほか、カスタム `.param` / `.bin` モデルの登録・編集にも対応。
- **快適なデスクトップ体験**：システム連動 / ライト / ダークテーマ、12 言語 UI（システム言語自動判定およびアラビア語 RTL レイアウト対応）、環境ヘルスチェック、ネットワークプロキシ設定を搭載。

## クイックスタート

### ビルド済みバイナリのダウンロード

[GitHub Releases](https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI/releases) からお使いのプラットフォーム向けパッケージをダウンロードしてください。

| プラットフォーム | 配布形式 |
| :--- | :--- |
| Windows (x64) | `.7z` ポータブルアーカイブ |
| macOS (Apple Silicon + Intel) | Universal2 `.dmg` イメージ |
| Linux (x64, glibc 2.39+) | `.AppImage` |
| Ubuntu (amd64) | `.deb` パッケージ |

### 外部依存関係（同梱されていません）

配布サイズを小さく保ち、ライセンス要件を満たすため、本アプリにはモデルウェイト・FFmpeg・libmpv は**同梱されていません**。

- **モデルウェイト**：アプリ内の **モデル管理** ページからマニフェストを同期して直接ダウンロードするか、[MoeCodeLab/sr-ncnn-vulkan-models](https://github.com/MoeCodeLab/sr-ncnn-vulkan-models) から手動で入手し、**設定** でモデルディレクトリ（`models_dir`）を指定してください。
- **FFmpeg / FFprobe（任意）**：動画超解像および FFmpeg ベースの動画プレビュー・比較でのみ必要です（画像超解像・画像比較には不要）。[ffmpeg.org](https://ffmpeg.org) から入手し、**設定** で `ffmpeg_dir` を指定するか、`ffmpeg` / `ffprobe` を `PATH` に追加してください。
- **libmpv（任意）**：単一動画の高フレームレート・ハードウェアアクセラレーション再生を有効にします。[mpv Releases](https://github.com/mpv-player/mpv/releases) やシステムのパッケージマネージャから導入し、**設定** で `libmpv_path` を指定してください（未設定時は FFmpeg 再生に自動フォールバックします）。

## 開発環境のセットアップ

動作要件：**Python >= 3.10** および Vulkan 対応 GPU ドライバ。

```bash
# リポジトリをクローン
git clone https://github.com/MoeCodeLab/sr-ncnn-vulkan-GUI.git
cd sr-ncnn-vulkan-GUI

# 開発用依存関係を含めてインストール
pip install -e ".[dev]"

# アプリを起動
sr-gui
# または
python -m sr_gui
```

## テスト・コードチェック

```bash
# テストを実行
pytest -v tests/

# Lint およびフォーマットチェック
ruff check src tests scripts
ruff format --check src tests scripts

# 型チェック
mypy src/sr_gui
```

## パッケージビルド

```bash
python scripts/build_package.py
```

このスクリプトは Qt 翻訳ファイルをコンパイルし、モデルウェイトおよび FFmpeg バイナリを除外した PyInstaller の `--onedir --windowed` バンドルを生成します。

## ライセンスとサードパーティ表記

- 本プロジェクトは **BSD 3-Clause License** の下で公開されています。詳細は [LICENSE](LICENSE) をご覧ください。
- 動的リンクまたは利用しているサードパーティ製オープンソースコンポーネント（PySide6 / Qt 6、sr-vulkan-plugin-heif / libheif、sr-vulkan など）のライセンス情報は [THIRD_PARTY_LICENSES.md](THIRD_PARTY_LICENSES.md) を参照してください。
