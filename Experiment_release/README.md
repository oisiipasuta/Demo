# Experiment

macOS 12.3以降用の録画プログラムです。Xcode Command Line Toolsは不要です。

`run.command` をダブルクリックして起動し、表示された画面で次の順に入力します。

```text
START 001
STOP
QUIT
```

`START 001` の記録は、このフォルダ内の `rec/001/` に `camera.mov`、`screen.mov`、`sync.json` として保存されます。

初回のみ、macOSの画面収録・カメラ権限を許可してください。Apple SiliconとIntel Macの両方に対応しています。

この配布物は未署名です。macOSに起動を止められた場合は、`run.command` をcontrolキーを押しながらクリックして「開く」を選ぶか、「システム設定」→「プライバシーとセキュリティ」から開いてください。
