# QLoRA実現可能性の確認 v1

2026年12月7日に行った環境・データの棚卸しと、合成入力を用いた短いGPU技術確認。CMHGによる追加学習や適応効果の評価とは区別する。

## GPU確認の固定条件

- Qwen/Qwen3-14B、revision `40c069824f4251a91eefaf281ebe4c544efd3e18`。ローカルキャッシュのみを使用。
- Python 3.12.10、PyTorch 2.14.0+cu130、transformers 5.17.0、accelerate 1.15.0、bitsandbytes 0.50.2、PEFT 0.22.0。
- NF4、計算bfloat16、double quantizationなし、SDPA、単一GPU、`use_cache=false`。
- LoRAは全linear層、rank=8、alpha=16、dropout=0、biasなし。学習可能パラメータは32,112,640で、LoRA以外の学習可能パラメータがあれば停止する。
- seed=42、batch=1、AdamW、学習率0.0001。gradient checkpointingを使い、reentrantは無効。
- token IDの範囲 `[16, 128)` から合成系列を作り、128 token・512 tokenで各1回、順にforward・backward・更新を確認する。同じアダプタを続けて使う。ラベルは入力と同じ系列で、実際の記事・見出しは使用しない。
- 有限で非ゼロの勾配と、optimizer更新によるアダプタパラメータの変化を検査する。基盤モデルやアダプタの保存・公開はしない。

PEFTは `.cache/qlora_gate_deps/` へ `--no-deps` で隔離した。既存 `.venv` のパッケージは更新していない。現在の環境では隔離先の読込にサンドボックスの制約があり、取得とGPU確認は昇格実行した。

```powershell
.\.venv\Scripts\python.exe -m pip install --no-deps --target .cache/qlora_gate_deps peft==0.22.0
.\.venv\Scripts\python.exe -u tools/probe_cmhg_qlora_gpu.py
```

既存の技術記録があれば再実行を拒否する。同じ場所へ結果を上書きするために既存記録を削除しない。別条件で試す場合は別ID・コード・保存先にする。

## データ確認の範囲

`tools/audit_cmhg_qlora_readiness.py` は固定revisionの9 CSVのハッシュと本評価の固定ファイルを照合する。全注釈済み高・低スコア行を保護対象とし、IDのほか、NFC正規化・空白統一した本文と見出し、全量側で同一本文から判明するURLで全量CSVとの重なりを数える。

独立した重なりの件数と、欠損→ID→本文→見出し→観測URL→候補内の本文重複の順に除く場合の件数を分けて保存する。各理由は重なり得るので独立件数を単純に合計しない。全量と注釈済みでID体系は対応しないため、ID衝突を除く場合も保守的な補助条件にとどまる。

```powershell
.\.venv\Scripts\python.exe -u tools/audit_cmhg_qlora_readiness.py
```

この処理は学習集合を作らず、近重複やtoken上限も認定しない。完全一致フィルタ後の件数を学習可能件数と呼ばない。再点検は新しい監査IDで記録する。

## 確認結果と判断

短い合成系列の2回の更新は完了した。512 tokenでPyTorchの最大割当量は約14.45 GiBだった。この数値はallocator上の計数であり、Windowsの実際の常駐VRAMを直接測った値ではない。予約量も物理VRAMと同じ意味では扱わない。8192 tokenでの学習、実データの学習時間、安定収束、適応効果は未確認。

最新の数値と実施方針は [実現可能性の確認結果](../../results/cmhg_qlora_feasibility_v1.md) を参照する。技術確認成功だけで本学習を開始せず、分割・長さ・保存復元・前後比較の条件を先に固定する。
