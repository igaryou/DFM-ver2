# 実装・検証報告

実施日: 2026-11-22（日本時間）。既存のコード・設定は編集せず、以下のファイルだけを新規追加しました。作業開始時から両リポジトリに存在したユーザーの変更はそのままです。

## 追加ファイル

DFM:

- `evaluation/__init__.py`
- `evaluation/segmentation_metrics.py` — GT voidを除外する19×20 confusion matrix、FN保持、固定19クラスmIoU、Pixel Accuracy、旧定義の参照値。
- `evaluation/boundary_metrics.py` — クラス別 Boundary IoU / Euclidean tolerance の Boundary F1、void近傍除外、全データセット集計。
- `evaluation/efficiency_metrics.py` — 実推論callableの部分FLOPs、CUDA同期Latency、peak memory、重複排除parameters。
- `evaluation/benchmark.py` — 共通CLI、バックエンド条件、精度集計、JSON/TXT/CSVの非上書き保存。
- `scripts/benchmark_segmentation.py` — DFMの既存モデルfactory/checkpoint loader/推論へのアダプタ。
- `scripts/benchmark_discrimination.py` — discriminationの設定・モデル登録・既存transform・MMSeg test_stepへのアダプタ。
- `evaluation/launchers/benchmark_segmentation_discrimination.py` — discriminationに配置したランチャーの原本。
- `tests/test_common_evaluation.py` — 共通数値仕様、DFM推論・checkpoint・CLI統合テスト。
- `tests/check_discrimination_benchmark.py` — discrimination環境用の独立CPU統合チェック。
- `evaluation/README.md` — 全指標の定義、void/空集合規則、旧仕様との差、計測範囲、実行コマンド。
- `evaluation/VALIDATION.md` — 本報告。

discrimination:

- `/rda5/users/igarashi_25/discrimination/scripts/benchmark_segmentation.py` — 共有アダプタへのランチャー。`DFM_EVALUATION_ROOT` で共有コードの場所を指定可能。

## 指標と計測範囲

全精度指標は0〜1表記。領域mIoUは0..18の固定19クラス平均、union=0は0。Boundary IoUはクラス別の内部境界帯のintersection/unionを全画像で累積。Boundary F1は予測/GT輪郭の対応数・総数を累積して各クラスのPrecision/Recall/F1を計算し、19クラス平均。両境界空は1、片側空は0。定義の詳細と原論文との差は README の「定義」に記載。

DFMはpriorの生成・x0サンプリング・画像encoder・全flow steps・最終resize/argmaxを含む既存production推論を呼びます。アンサンブルとCFGも既存設定通りです。非CFG経路の各stepでの画像encode、CFG経路の特徴再利用は既存コードの実行に任せるため、独自キャッシュ・二重加算はありません。

discriminationはGPU配置済み入力から `model.test_step` のdata preprocessor / backbone / decoder / 最終postprocessまで。学習用auxiliary headはforward対象外ですが、全モデルのparameter数には含み、その範囲を明示します。全モデルが同じAPIを利用でき、各設定を指定する構成です。

GT voidによる共通valid領域を使用します。Boundary IoUはvoidから境界幅d以内、BF1はvoidから1+ceil(tolerance)以内の領域を双方から除外します。画像端は実際の境界として保持。これによりvoid接触面から生じる人工輪郭を評価対象から外します。

FLOPsは両環境とも `torch.profiler` の対応演算の部分計測です。FMA=2 FLOPs。未計測イベントも保存し、完全な総FLOPs・MACs・推定値と混同しないよう出力を区別します。Latencyは同期wall time、memoryはwarmup後の1推論区間、parametersはオブジェクトidで重複排除します。

## 実施した検証

DFM環境: Python 3.12 / PyTorch 2.11.0+cu130、CUDA利用不可。

```bash
OMP_NUM_THREADS=1 .venv/bin/python -m pytest -q \
  tests/test_common_evaluation.py tests/test_metrics.py \
  tests/test_inference_void.py tests/test_quarter_state_smoke.py
```

**33 passed / 1 skipped**。スキップはCUDA Latency/Memoryのテストです。

確認内容:

- 全19クラス完全一致のBoundary IoU/BF1=1、異なる3解像度。
- 境界を5画素ずらした際の低下、許容距離を増やした際の回復。
- Euclidean距離が正方形の許容範囲と異なること。
- void内の予測変更で不変、void接触面が輪郭に混入しないこと。
- 空/片側空境界の規則、NaN回避、対角2%の幅が256×512では11画素になること。
- 画像単位平均ではなくストリーム累積であること、手計算confusion matrixとの一致。
- 既存DFMメトリクスとのmIoU/Pixel Accuracy一致。
- 共有parameterの二重計数防止、trainableとtotalの区別。
- Linear(3→2)の6MACsが12FLOPsになること、同一条件でFLOPsが再現すること。
- CPU実行でGPU測定値を生成しないこと、ベンチマークによるtorch RNGの保持。
- JSON/TXT/CSV生成、同じ保存先での再実行が既存結果を上書きしないこと。
- production sample_prior / sample_segmentationを用いたNFE=1,5,10,15の計測。source呼び出しが1回、endpoint呼び出しがNFE回、FLOPsが増加すること。固定seedでアダプタと既存推論の予測が完全一致すること。
- 実際のDFMモデルfactoryで小さなRRDB/UNet endpointとUNet sourceを生成。人工Cityscapesデータと一時checkpointを使い、新CLIをNFE=1,5で実行。strict state読み込み、旧指標の一致、FLOPs増加、全レポート生成を確認。
- 既存のvoid推論テスト、quarter-state forward/backward/optimizer/checkpoint smokeを実行して成功。

PyTorch profilerにはイベント収集cycleに関する警告が1件出ますが、1回forwardの計測結果は正常です。

discrimination環境: Python 3.10 / PyTorch 2.1.2+cu121 / MMSeg 1.2.2、CUDA利用不可。

```bash
OMP_NUM_THREADS=1 MPLCONFIGDIR=/tmp/dfm-benchmark-mpl \
  /rda5/users/igarashi_25/discrimination/.venv/bin/python \
  tests/check_discrimination_benchmark.py
```

**PASS**。

- 実際の既存 `CityscapesDetailedMetric` と共通指標のnanmean/百分率換算を検証。
- 実際のMMSeg EncoderDecoder（ResNet18+FCN）のtest_stepでFLOPsが正かつ反復で安定すること。
- 人工Cityscapes 2画像のraw ID/labelTrainIdsを生成し、既存DFMCityscapesTransform/SetFixedEvaluationMetadata/PackSegInputsで評価。
- 一時checkpointをstrictに再読み込みし、新CLIの全経路を実行。旧指標との一致、2画像処理、JSON/TXT/CSV生成、CPUではGPU値がnullであること。
- プロジェクト固有のBF16Safeモデルモジュールのimportも成功。

初期検証で PyTorch 2.1 の FlopCounterMode が inference_mode 中のconv2dを計数しないことを確認したため、最終実装は両環境共通のtorch.profilerへ統一済みです。

## 残された問題・未検証事項

- CUDAを利用できないため、実GPUのLatency、peak memory、bf16/fp16挙動、同一GPUでの論文用比較は未実施です。値は作成していません。CUDAテストは利用可能環境で実行できます。
- 指定されたUPerNet / DeepLabV3+ / PSPNet / SegFormer / OCRNet / Mask2Formerの学習済みcheckpointを使った全validation splitの実測は未実施です。CPUの人工データ・小さな実モデルでの統合検証です。
- 原論文のBoundary AP/PQそのものではなく、クラス別セマンティック評価への拡張です。void haloと空集合の規則を併記してください。
- FLOPsプロファイラは全演算に対応しません。torch.profilerが計数しないattention/独自kernelなどがあるモデルでは特に、演算別内訳と未計測イベントを確認してください。完全な総FLOPs比較には別途未対応演算の定義・実装が必要です。
- PyTorchのバージョンが両プロジェクトで異なります。共通の計測ライブラリと方式を使っていますが、バージョンによる対応演算の違いも結果に記録されるため、論文用比較時には確認が必要です。
- 既存mIoUの欠損クラス規則と百分率、範囲外予測の扱いには差があります。既存値を変更せず新しい共通値と参照値を併記しました。全19クラスが存在し通常の範囲内予測なら、旧値との違いは百分率表記だけです。

実行コマンドは README に両プロジェクト分を記載しています。実際のcheckpointに対応する設定を指定してください。結果は新しいUUID付きディレクトリにのみ保存します。

## 2026-11-24 保存形式の更新

既存の `evaluation/benchmark.py` の保存処理を変更しました。`metrics.txt` は指定された8指標だけの表とし、モデル構造・実験条件は `experiment_config.json` に分離します。TXTの精度指標は%、FLOPsはGFLOPs/image、Latencyはms、MemoryはMiB、Parametersは個数で表示します。FLOPsの部分計測はpartial、未計測値はN/Aと表示します。詳細な `metrics.json` とクラス別CSVの既存形式は保持します。

新形式の数値・単位変換、設定分離、未計測表示、既存JSON精度・非上書き保存を含む共通テストは **20 passed / 1 skipped（CUDA不可）**。discrimination環境のCPU統合チェックも **PASS**。両プロジェクトに同じ保存処理が適用されます。実行コマンドの変更は不要です。既存の保存済み結果は変更せず、次回実行で作成するレポートから適用します。
