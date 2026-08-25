# CoViewing System for macOS

Webカメラの表情をEmoNetで推定し、Happy時に同梱のLive2D ViewerをローカルAPI（`127.0.0.1:47831`）で操作します。映像・顔画像は保存しません。

## セットアップ

Apple Silicon用のPython 3.10以上で、このフォルダ直下から実行します。

```bash
python3 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch numpy opencv-python face-alignment
python -m pip install -e .
```

`config.json`がない配布先では、`cp config.example.json config.json`で作成します。

初回はFinderで`Live2D Viewer.app`を一度開き、必要なら「プライバシーとセキュリティ」から起動を許可してください。カメラの許可は、このプログラムを起動するTerminalまたはIDEに与えます。

## 確認と起動

```bash
python -c 'import json, pathlib; c=json.load(open("config.json")); assert pathlib.Path(c["viewer"]["client"]).is_file(); assert pathlib.Path(c["viewer"]["executable"]).is_file(); print("Configured paths: OK")'
python -m coviewing --config config.json --simulate --simulate-seconds 20
python -m coviewing --config config.json --check
python -m coviewing --config config.json
```

別のカメラを試す場合は`--camera-index 1`を指定します。MPSは依存ライブラリを実機で確認してから、`config.json`の`emonet.device`を`"mps"`に変更してください。

## 配布時の確認

同梱ViewerはApple Silicon（arm64）です。現在のバンドルはad-hoc署名のため、公証済みのViewerに置き換え、配布前に署名・公証およびLive2D/Cubismの再配布条件を確認してください。Gatekeeperを恒久的に無効化しないでください。
