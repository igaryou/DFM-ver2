# Cityscapes 256×512 軽量化アブレーション

共通設定 `_base_align01.yaml` は、`cityscapes_256x512_800ep_rrdb_ver2.yaml` を直接継承します。元の800エポックの学習レシピとAlign損失の重み0.1を使用します。

| 実験 | ベースラインからのモデル差分 |
|---|---|
| 1 | `source.segformer_decoder: standard`。既存のTransformers SegformerDecodeHeadを使い、B1の4段を256chずつに射影して64×128で融合。BatchNorm、ReLU、Dropout、20ch分類層を経て256×512に補間。B1の事前学習とfreeze設定を継承。 |
| 2 | `source.backbone: unet`、`source.unet_variant: lightweight`、`source.lightweight_unet.base_channels: 32`、`source.pretrained: false`。RGBから32/64/128/256chの4段を処理し、加算スキップで128/64/32chへ復元。各段1 ResBlock、GroupNorm、SiLU、stride 2 Conv、補間＋1×1 Convを使用。Attention・時刻入力なし。 |
| 3 | `model.image_encoder.base_channels: 64`。既存RRDBはGrowth32、3 RRDB × 3 RDB、全解像度を維持。既存の出力Convの後に64→128の1×1射影を追加し、DFM本体へ128chを渡す。 |

Exp.2の段数と段ごとの幅は `source.lightweight_unet.channel_mults` で指定します。ResBlock数は `encoder_res_blocks`（浅い順、ボトルネックを含む）と `decoder_res_blocks`（深い順）で指定します。整数は全段に共通、リストは段ごとの指定です。基本幅を省略した旧configは `source.decoder_channels` を使います。

Exp.1のDecoderのLinear/Conv部分は理論上4.899 GFLOPs。Exp.3はRRDBブロック本体が565.325 GFLOPs、入力・出力・残差側のConvと追加射影まで含めた画像Encoderが587.253 GFLOPs。1 MAC = 2 FLOPsで、バイアス、補間、活性化、正規化、要素加算は除外した計算値です。

全構成で20chの初期分布を既存のGaussian source APIから返します。事前分布・サンプリング・損失・DFM本体・NFE・評価指標は共通です。

**Exp.1〜3はすべて、SourceとDFM本体をエポック1からJoint trainingします。** 旧実験のエポック400のcheckpointには、すでに学習済みのSourceとDFM本体の両方が含まれます。3構成では `checkpoint.resume`、`checkpoint.init_from`、`checkpoint.weights_from`、`source.checkpoint` をすべて `null` にして開始します。Exp.1とExp.3のB1は汎用の事前学習済みEncoderで初期化し、Exp.2のSource U-Netはランダム初期化します。

Sourceは最初の400エポックもDFM損失を通じて学習します。追加のAlign損失は従来どおり表示エポック401〜800で有効です。計測済みベースラインはエポック400から再開したrunなので、アーキテクチャの影響を比較する対照には同じ初期化条件で学習したベースラインが適しています。

## 実行コマンド

以下の設定選択ブロックで `EXP=1`、`2`、`3` を選び、同じシェルで各コマンドを実行します。`--no-sync` は既存のuv環境を使用する指定です。

```bash
cd /home/igarashi_25/DFM
EXP=1

case "$EXP" in
  1) VARIANT=source_segformer_b1_standard_decoder ;;
  2) VARIANT=source_unet_base32 ;;
  3) VARIANT=image_encoder_rrdb_c64_g32_b3 ;;
esac

CONFIG="/home/igarashi_25/DFM/configs/cityscapes/original/ablation/cityscapes_256x512_${VARIANT}.yaml"
RESULT_DIR="/home/igarashi_25/DFM/results/cityscapes/original/ablation/exp${EXP}_${VARIANT}"
```

Exp.1〜3の本実験は、このJoint trainingコマンドでエポック1から実行します。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/train_joint.py \
  --config "$CONFIG" --set runtime.device=cuda:0
```

Source単独の事前学習を試す場合は、Exp.1〜3の本実験とは別の実験として実行します。以下は既存のStage 1を使う20エポックの例で、別ディレクトリに出力し、Align監督を初回から適用します。

```bash
PRETRAIN_DIR="${RESULT_DIR}_source_pretrain"

CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/train.py \
  --config "$CONFIG" --set runtime.device=cuda:0 \
  --set experiment.stage=diagonal_pretrain \
  --set experiment.name="exp${EXP}_source_pretrain" \
  --set experiment.output_dir="$PRETRAIN_DIR" \
  --set wandb.name="cityscapes-exp${EXP}-source-pretrain" \
  --set training.train_endpoint=false \
  --set training.epochs=20 --set training.max_optimizer_steps=14880 \
  --set 'training.validation_epochs=[20]' --set training.checkpoint_interval_epochs=20 \
  --set loss.primary.weight=0 --set loss.consistency.enabled=false \
  --set evaluation.source_only=true \
  --set source.supervision.active_epochs.start=0 --set source.supervision.active_epochs.end=20
```

事前学習済みSourceで開始する場合は、別のJoint runとして同じアーキテクチャのSource重みだけを読み込みます。

```bash
RESULT_DIR="${RESULT_DIR}_from_source_pretrain"
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python src/train_joint.py \
  --config "$CONFIG" --set runtime.device=cuda:0 \
  --set experiment.name="exp${EXP}_joint_from_source_pretrain" \
  --set experiment.output_dir="$RESULT_DIR" \
  --set wandb.name="cityscapes-exp${EXP}-joint-from-source-pretrain" \
  --set source.checkpoint="${PRETRAIN_DIR}/epoch_0020.pt"
```

評価。従来の8指標をCityscapes valで測定します。通常推論条件はNFE=1、bf16、batch size=1です。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python scripts/benchmark_segmentation.py \
  "${RESULT_DIR}/config_resolved.yaml" "${RESULT_DIR}/best.pt" \
  --device cuda:0 --precision bf16 --nfe 1 \
  --boundary-width-px 2 --boundary-tolerance-px 2 \
  --warmup 30 --repetitions 470 --output-dir "${RESULT_DIR}/evaluation_results"
```

詳細プロファイリング。RRDBの追加射影は `model.image_encoder.output_projection`、新しいSource U-Netは `source.network` 配下に出力されます。ベースラインの重複排除後FLOPsとの比較には同じ詳細プロファイラーの `overall.gflops_per_image` を使用します。

```bash
CUDA_VISIBLE_DEVICES=0 uv run --no-sync python profile_model.py \
  "${RESULT_DIR}/config_resolved.yaml" "${RESULT_DIR}/best.pt" \
  --device cuda:0 --precision bf16 --nfe 1 --batch-size 1 \
  --warmup 30 --repetitions 470 --output-dir "${RESULT_DIR}/profiling_results" \
  --chrome-trace --figures
```
