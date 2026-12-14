# 共通 Cityscapes 評価（追加ファイルのみ）

既存の評価・推論・モデル・設定ファイルを編集せず、DFM と discrimination を同じ評価実装で比較する追加コマンドです。共通コードは DFM/evaluation に置きます。コード複製は将来の定義のずれを招くため採用せず、discrimination の Python 環境からもこのディレクトリを参照します。チェックアウトを移す場合は `DFM_EVALUATION_ROOT` で DFM の場所を指定できます。依存追加は不要です（NumPy/PyTorch と各プロジェクトの既存依存のみ）。

## 実行

DFM のルートで、既存 checkpoint と対応する設定を指定します。

```bash
.venv/bin/python scripts/benchmark_segmentation.py \
  configs/cityscapes/original/_base_/cityscapes_256x512_800ep.yaml \
  /absolute/path/to/dfm_checkpoint.pt \
  --nfe 1 5 10 15 --precision bf16 --boundary-width-px 2 \
  --warmup 20 --repetitions 100 --output-dir evaluation_results
```

設定の `dataset.image_size` は既定では 256×512 である必要があります。他の固定解像度は対応設定と `--height H --width W` を同時に指定してください。元解像度での評価はこの比較用コマンドでは受け付けません。既存設定の split / random_subset_size / random_subset_seed / max_batches / num_samples / aggregation / CFG を尊重し、出力にも記録します。論文の全 val 比較では subset と max_batches を設定しないでください。`--nfe` は時間ステップ数です。CFG 有効時は各ステップに conditional/unconditional の2回の endpoint 呼び出しがあります。アンサンブルも実際の設定回数だけ実行します。

共有コマンドを discrimination の環境から直接実行できます。

```bash
cd /rda5/users/igarashi_25/discrimination
.venv/bin/python /rda5/users/igarashi_25/DFM/scripts/benchmark_discrimination.py \
  configs/upernet_swin_s.py /absolute/path/to/baseline_checkpoint.pth \
  --project-root "$PWD" --precision bf16 --boundary-width-px 2 \
  --warmup 20 --repetitions 100 --output-dir evaluation_results
```

discrimination/scripts に追加したランチャーを使う場合も同じ引数です。

```bash
.venv/bin/python scripts/benchmark_segmentation.py \
  configs/upernet_swin_s.py /absolute/path/to/baseline_checkpoint.pth \
  --precision bf16 --boundary-width-px 2
```

`configs/deeplabv3plus_r101.py`、`pspnet_r101.py`、`segformer_mit_b5.py`、`ocrnet_hrnet_w48.py`、`mask2former_swin_s.py` も各モデルに対応する checkpoint とともに指定します。モデル固有の処理は MMSeg の登録済みモデルと `test_step` に任せ、独自の forward で置き換えません。

境界幅の感度分析は `--boundary-width-px 1`、`2`、`3`、`5` で別々に実行してください。この指定を省くと `round(0.02 * hypot(H,W))`、最低1画素（256×512では11画素）です。BF1 の既定許容距離は `--boundary-tolerance-px 2` です。

既定精度は共通の fp32 です。比較用のバックエンド設定も両コマンドで統一し、既定では TF32 / cuDNN benchmark / deterministic algorithms は無効です。`--allow-tf32`、`--cudnn-benchmark`、`--deterministic` で明示的に変更でき、既存設定ファイルのruntime値よりこれらの共通CLI条件を優先します。既存評価の精度設定を暗黙に切り替えないよう、新コマンドでは `--precision bf16` または `fp16` を明示できます。同一 GPU・同一解像度・同一精度・同一境界設定・同一データ split で比較してください。各プロジェクトの既存 transform とラベル変換をそのまま使います。DFM の void は19、discrimination は255で、ともに評価対象を0..18へ統一します。

## 定義

- 領域: データセット全体の19×20 confusion matrix（行=GT、最終列=void/範囲外予測）。GT void は除外。有効 GT に対する void/範囲外予測は FN として残します。IoU=TP/(TP+FP+FN)、Pixel Accuracy=TP合計/有効GT数。mIoU は19クラス固定平均、union=0 の IoU は0。JSON/CSVの比率は0〜1、metrics.txtでは読みやすい百分率で表示します。
- Boundary IoU: クラスごとの内部帯 `mask & ~erode(mask,d)`。3×3正方形カーネルをd回適用する Chebyshev 距離の侵食で、画像外は背景です。各クラスの intersection / union を全画像で合計してから割り、19クラス平均を取ります。
- Boundary F1: 1画素侵食による内部輪郭を抽出。整数画素間の **Euclidean 距離 <= tolerance** の相手輪郭があれば一致とし、円盤による膨張で実装します。一対一対応ではありません。prediction の一致数/総数とGTの一致数/総数を全画像で集計して Precision/Recall を計算し、その調和平均をクラス別に求めます。出力の boundary_precision/recall はクラス別値の19クラス平均で、平均Precision/Recallから平均F1を再計算しません。
- 境界の空集合: 双方空なら IoU/F1/Precision/Recall=1。片側空なら0。全19クラスで必ず平均し、NaNは出しません。欠損クラスの多い subset では境界平均が高くなるため、クラス別値と生の6種類の集計数も保存します。全void画像は領域の分母に寄与せず、境界は空集合です。
- void: GT に基づく valid mask を使い、予測値で評価範囲を狭めません。voidから Chebyshev 距離d以内の画素を Boundary IoU の両マスクから除外します。BF1 は距離 `1+ceil(tolerance)` 以内を両輪郭から除外します。画像外は除外領域にせず、実際の画像端として扱います。voidの境界が侵食やマッチングに混入しない保守的な仕様です。void内の予測を変えても結果は変わりません。void領域の形自体を変えると評価可能な領域は変わります。

[Boundary IoU 原論文](https://arxiv.org/abs/2103.16562)のインスタンス・パノプティック評価に対し、ここではセマンティックのクラスマスク・全データセット集計・19クラス平均へ拡張しています。void近傍の保守的な除外と空集合規則も追加した評価仕様です。原論文の Boundary AP/PQ と同一指標ではありません。

## 既存評価との相違と整合性

DFM `src/metrics.py` は19を含む20状態の confusion matrix を使い、GT void を除外しつつ予測voidを保持します。既定 `nanmean=false` は新しい固定19クラス平均と一致します。`nanmean=true` の場合は欠損クラスを除外するため、新出力の `miou_present_classes` に対応します。既存処理は範囲外予測を捨てますが、新処理はFNにします。DFM の通常の argmax 出力は0..19なのでこの差は生じません。

discrimination `src/metrics.py` は19×19 matrix、欠損クラスを除く nanmean、百分率表記です。予測が0..18の通常の推論では新Pixel Accuracyと一致し、mIoUは新 `miou_present_classes` の100倍です。予測void/範囲外は既存処理では評価から捨てられます。新処理ではFNとして残すため、異常な予測では旧指標との数値差が出ます。比較用に `legacy_discrimination_miou` と `legacy_discrimination_pixel_accuracy` も計算します。

両コマンドは**同一の予測結果を既存のメトリクスクラスにも渡し**、上記の定義で期待される一致を1e-6の許容差で確認します。既存の推論結果を補正する処理は追加しません。精度やseedの設定が違う過去実行との数値一致を保証するものではありません。

## 計算効率

- FLOPs: `torch.profiler.profile(with_flops=True, record_shapes=True)` で推論 callable 全体を1回実行。multiply-add は2 FLOPs。MACsの値をFLOPsとして報告しません。バッチ1、forwardのみ。演算別測定値・FLOPs未付与イベントの呼び出し数（子イベントが計測済みの親イベントも含む）・PyTorch版を保存します。
- **登録済み演算の部分計測**を `flops_measured` に保存し、完全な総FLOPsと呼びません。乱数生成、要素演算、resize、argmax、独自CUDA演算などは未対応の場合があります。`flops_estimated=null` とし、不明な値を推定で埋めません。プロファイラ自体が使えない場合も null と理由を記録します。モデル間の未計測演算の違いを確認せず、この値だけを総FLOPsとして論文比較しないでください。
- DFM: 画像条件付きprior/初期分布、x0のサンプリング、画像encoder、全flowステップ、最終resize/argmax（アンサンブル時は集計も）を含む production 関数をそのまま呼びます。sourceはサンプルごとに1回。現行の非CFG経路は各stepで `forward_logits` → `encode_image`、CFG経路は条件付き画像特徴をループ前に1回作り再利用します。計測側はキャッシュの追加・ステップ数による単純乗算をしません。NFEごとに実際の経路を測定し、測定値の増加を標準出力で確認します。
- discrimination: `model.test_step` でデータ前処理（画像はGPU配置済み）、backbone、decoder、MMSegの最終後処理とマスク生成を含めます。学習用auxiliary headは推論で呼ばれません。各設定のモデル別に実行してください。
- Latency: eval + inference_mode、指定autocast、既定20回warmup/100回測定。GPU上の同じ入力1画像を反復し、各反復の前後でCUDA同期したwall timeを測ります。ホスト側の推論処理時間も含め、データ読み込み・CPU→GPU入力転送・精度評価は除外。mean/median/population std/p95（NumPy既定線形補間）をmsで保存。
- Memory: warmup後、単独の1回の推論直前に同期してpeakをリセット。入力・モデルが常駐するallocated、推論中peak allocated、差分、peak reservedをMiBで保存。出力マスクを保持した時点までを含み、モデル初期化やデータロードのpeakは含めません。
- Parameters: 各Parameterオブジェクトのidで重複排除し、total/trainableを報告。DFMはsourceとendpointの両方。discriminationは読み込んだ全モデル（学習用auxiliary headがあればそれも含む）。parameter_scope にこの範囲を明記します。

GPU名、PyTorch/CUDA版、精度、TF32、cuDNN、測定回数などを保存します。CPU実行 `--device cpu` ではFLOPsのみ測定可能で、GPU Latency/Memoryは null と理由を記録します。GPU値の代わりにCPU値を出すことはしません。

## 保存と検証

`evaluation_results/<UTC日時>_<model/steps>_<UUID>/` に以下を新規作成します。既存の出力は上書きしません。DFMはNFEごとに別ディレクトリです。

- `metrics.txt`: 8指標だけの表。精度は%表記、FLOPsはGFLOPs/image（部分計測はpartialと明記）、Latencyはmean/median/std/p95をms、GPU Memoryはpeak/before/additional peakをMiB、Parametersはtotal/trainableの個数で表示します。未計測値はN/Aです。
- `experiment_config.json`: モデル構造（UNetなど）、source/dataset/augmentation設定、checkpoint、解像度、seed、NFE、境界設定、GPU・精度・ライブラリ版・warmup/repetitions・計測方式と制約を保存します。
- `metrics.json`: 従来形式の詳細結果を保持します。生の数値、クラス別指標、演算別FLOPs、未計測演算、設定情報を含み、既存の解析コードで引き続き読み込めます。
- `per_class_metrics.csv`: クラス別の領域・境界指標。

```bash
# DFM環境: 数値仕様、旧指標との整合性、production推論経路、FLOPsなど
.venv/bin/python -m pytest -q tests/test_common_evaluation.py tests/test_metrics.py
# discrimination環境: 既存metricとMMSeg推論APIのCPU統合チェック
/rda5/users/igarashi_25/discrimination/.venv/bin/python tests/check_discrimination_benchmark.py
```

実行時点の環境・結果・未検証項目は VALIDATION.md を参照してください。
