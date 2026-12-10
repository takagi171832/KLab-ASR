# KLab-ASR

日本語音声認識モデル **[KLab-ASR v1.0](https://huggingface.co/TUT-SLP-lab/KLab-ASR-v1.0)**（FastConformer-CTC, 約 0.6B パラメータ）を、GPU で高速に動かすためのリポジトリです。

- 素の NeMo（`transcribe()`, bf16, バッチ 512）の **約 3.2 倍** の速さで動きます（RTX 6000 Ada で RTFx 1,441 → 4,679）。
- 書き起こしは素の NeMo と同じです。高速化で精度は変わりません。
- asr-ja-bench v1.1（5 コーパス）の CER strict は **6.07%** です。比較した日本語オープンモデルの中で最も低く、**速度と精度のパレートフロンティア上**にあります。

*English: fast batched GPU inference for KLab-ASR v1.0, a Japanese FastConformer-CTC ASR model. 3.2× faster than stock NeMo with identical transcripts; on the accuracy–speed Pareto frontier of open Japanese ASR models (asr-ja-bench v1.1 CER strict 6.07%, RTFx 4,679 on one RTX 6000 Ada).*

![精度と速度](results/pareto_gpu.png)

## 使い方

```bash
git clone https://github.com/takagi171832/KLab-ASR.git
cd KLab-ASR
uv sync
```

CUDA 12.x の GPU が必要です（PyTorch は cu126 版を入れます）。入力は 1 発話あたり 60 秒程度までです。長い音声は区間に分割してから渡してください。

```python
from klab_asr import KLabASR

asr = KLabASR.from_pretrained()  # TUT-SLP-lab/KLab-ASR-v1.0 を bf16 で読み込む
print(asr.transcribe(["a.wav", "b.flac"]))  # パス、または 16 kHz の float32 配列
```

```bash
uv run klab-asr a.wav b.flac                       # 1 行 1 ファイル: パス<TAB>テキスト
uv run klab-asr --compile *.wav                    # 大量に処理するとき（初回のコンパイルに約 1 分）
```

`batch_seconds`（既定 200）は、1 回の GPU 計算に詰めるパディング込みの音声秒数です。GPU のメモリが少ない場合は下げてください。

## 速度と精度

| モデル | RTFx 素の実行 | RTFx 同じ最適化 | CER strict % | パレート |
|---|---:|---:|---:|:---:|
| **KLab-ASR v1.0** | 1,441 | **4,679** | **6.07** | ✓ |
| Granite-Speech 5.0 470m TurboCTC | 1,963 | 4,682 | 7.23 | ✓ |
| Parakeet TDT-CTC 0.6B ja | 1,370 | 3,266 | 7.23 | |
| Haas-ja-v1.0 | 1,349 | 3,067 | 6.12 | |
| Qwen3-ASR 1.7B | 176 | – | 7.59 | |
| Whisper large-v3 | 91 | – | 7.22 | |

ほかの比較モデルも含めた表は [results/pareto_gpu.md](results/pareto_gpu.md)、上位モデルを拡大した図は [results/pareto_gpu_zoom.png](results/pareto_gpu_zoom.png) にあります。

- KLab-ASR v1.0 は、Haas-ja-v1.0 と Parakeet より **速く、しかも精度も高い**モデルです。
- Granite TurboCTC とは速さがほぼ同じ（差 0.1% 未満）で、CER は 1.16 ポイント低いです。
- 速さで並ぶ上位 3 モデル（Haas / Parakeet / Granite）には、同じ最適化をかけて測り直しました（[`benchmarks/competitors_gpu_optimized.py`](benchmarks/competitors_gpu_optimized.py)）。各モデルとも最も速かった設定の値です。自己回帰モデル（Whisper / Qwen など）は素の実行の値です。

### 測定条件

| 項目 | 内容 |
|---|---|
| ハードウェア | NVIDIA RTX 6000 Ada (48 GB) 1 枚、ドライバ 550（CUDA 12.4）、bf16 |
| 速度 | asr-ja-bench v1.1 の JSUT + JVNV + FLEURS（7,025 発話、12.47 時間）。[Haas-ja-v1.0](https://huggingface.co/third-intelligence/Haas-ja-v1.0) のモデルカードと同じ手順です。音声は事前にメモリへ読み込み、ベンチのファイル順に 512 件ずつ渡します。RTFx = 音声秒 / 経過秒です（モデルのロード時間を除き、ウォームアップ後に計測）。最適化版は 3 回測った中央値です |
| 精度 | asr-ja-bench v1.1 の 5 コーパス（FLEURS / JSUT / JVNV / TEDxJP-10K / SpeechBSD）の時間加重 CER strict（[jacer](https://github.com/third-intelligence/jacer) v1.2）。KLab-ASR は TUT-SLP-lab による評価値、それ以外は Haas-ja-v1.0 モデルカードの公表値です（[`benchmarks/published_cer_5set.json`](benchmarks/published_cer_5set.json)） |

このドライバ（CUDA 12.4）では、NeMo の TDT デコーダの CUDA Graphs（条件分岐ノード、CUDA 12.6 以上が必要）が無効です。そのため Haas と Parakeet は、新しいドライバではもう少し速くなる可能性があります。

## 何を最適化したか

どれも出力を変えない最適化です（JSUT 5.88 / JVNV 6.18 / FLEURS 3.25 / SpeechBSD 4.43 で、素の NeMo と同じ CER）。

1. **長さソートによる動的サブバッチ化**（効果の大半）。素の手順では 512 件を最長の発話に合わせてパディングするので、計算の約 6 割がパディングに使われていました。発話を長さ順に並べ、パディング込みで約 200 秒以下のバッチに分けます。
2. **NeMo の `transcribe()` を通さない**。データローダや一時ファイルの処理を省き、自前の log-mel（NeMo との誤差は約 2e-5）→ エンコーダ → CTC argmax までを GPU 上で行います。ホストに戻すのは整数のトークン ID だけです。
3. **重みを bf16 に一括で変換**し、PyTorch の SDPA attention を使います。
4. **Conformer ブロックごとの `torch.compile`**（`--compile`）。要素ごとの演算をまとめて、カーネルの起動回数を減らします。

試したが効果がなかったもの: CUDA Graphs（計算律速のため +0〜5%）、fp16（bf16 より遅い）、バッチ予算 60 秒以下（カーネル起動のオーバーヘッドが支配的になる）。

## ベンチマークの再現

[asr-ja-bench](https://huggingface.co/datasets/third-intelligence/asr-ja-bench) の `rebuild.py` でベンチを作り、`data/asr-ja-bench-v1.1` に置きます（`ASR_JA_BENCH` で場所を指定することもできます）。

```bash
uv run klab-asr-bench --engine nemo --batch-size 512                   # 素の NeMo
uv run klab-asr-bench --engine klab --batch-seconds 200 --compile      # 本リポジトリ
uv run python benchmarks/plot_pareto.py                                # 図と表
```

比較モデルは、[Haas-ASR](https://github.com/third-intelligence/Haas-ASR) を `uv sync` した環境で測りました（NeMo 2.7, transformers）。

```bash
/path/to/Haas-ASR/.venv/bin/python benchmarks/competitors_gpu_optimized.py \
    --backend nemo --model third-intelligence/Haas-ja-v1.0 --batch-seconds 400
```

結果の JSON は `results/` にあります。`throughput/` が KLab-ASR、`competitors_stock/` が比較モデルの素の実行、`competitors_optimized/` が同じ最適化をかけた比較モデルです。

## 開発

```bash
uv run ruff format . && uv run ruff check .
```

## ライセンス

コードもモデルの重みも [CC BY-NC 4.0](LICENSE) です（非商用の研究目的に限ります）。
