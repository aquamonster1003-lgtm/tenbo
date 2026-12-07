# 牌認識モデルの置き方

このフォルダに次の2つを置くと、アプリの「カメラで読み取る」が使えるようになります。

- `model.onnx` … YOLO形式の牌検出モデル（ONNX）
- `model.json` … 設定ファイル（同梱のひな形を、モデルに合わせて編集）

## model.json の項目

| 項目 | 意味 |
|---|---|
| file | モデルのファイル名（既定 model.onnx） |
| size | モデルの入力サイズ（学習時の imgsz と同じ。例 640） |
| conf | 認識の最低信頼度（0〜1。誤認識が多ければ上げる） |
| iou | 重複除去のしきい値（既定 0.5） |
| format | "v8"（YOLOv8/v11系）または "v5" |
| labels | **モデルのクラス名を、学習時の順番どおりに並べた配列** |
| map | （任意）特殊なクラス名を牌番号に直接対応させる |

labels の名前は、次の書き方を自動で解釈します。
`1m` `5mr`（赤5） `0p`（赤5） `1z`〜`7z`（東南西北白發中） `E` `S` `W` `N` `haku` `hatsu` `chun` `1-pin` `9-sou` `東` `中` など。
解釈できない名前は無視されます。

## モデルの作り方（Google Colab・無料）

1. Roboflow Universe で麻雀牌の検出データセットを選び、「YOLOv8」形式でダウンロードします
2. Colab（GPU）で次を実行します。

```
!pip install ultralytics
from ultralytics import YOLO
m = YOLO("yolov8n.pt")
m.train(data="/content/dataset/data.yaml", epochs=100, imgsz=640)
m.export(format="onnx", imgsz=640, opset=12, simplify=True)
```

3. 出力された `best.onnx` を `model.onnx` にして、このフォルダに置きます
4. データセットの `data.yaml` の `names` の順番を、`model.json` の labels に写します
5. `sw.js` の先頭の `tenbo-v11` を `tenbo-v12` のように変えて、すべてアップロードします

## 注意

- 初回のカメラ使用時に、認識用のライブラリ（約11MB）とモデルを読み込みます。以降はオフラインで動きます
- 映像は保存されません。メモリ上で処理して捨てます
