# QLoRA実用長・保存復元ゲート v1

2026年12月7日。固定データv2の学習側から6件を使う技術確認。短い更新とcheckpointの再読込を検査するもので、適応品質の評価や本学習ではない。検証90件と本評価は使わない。

## 固定条件

- 各言語で系列が最長の例と教師が最長の例を各1件、計6件。系列長・教師長だけで選び、モデル出力では選ばない。
- Qwen3-14Bの既存固定revision、NF4、計算bfloat16、double quantizationなし、SDPA。
- PEFTの学習準備で非量子化パラメータをfloat32へ上げ、rank8・alpha16・dropout0.05のLoRAを全linear層に追加する。LoRA以外は更新しない。
- microbatch1、6件で勾配蓄積し1回更新。この窓を2回行い、optimizerの状態がある段階でも資源を確認する。合計12回のforward/backward、2回のoptimizer更新であり、12件の独立した記事ではない。
- AdamW、学習率0.0001、betas=(0.9,0.999)、eps=1e-8、weight decay=0、grad norm上限1。seed42、gradient checkpointing、reentrant無効。
- 教師・EOSだけの平均cross entropyを計算し、各例のlossを6で割って蓄積する。本文等のloss対象外位置には語彙logitsを作らない。

CPU上の小さいQwen3で、通常の全位置masked causal lossとこの計算のloss値および全パラメータの勾配を照合するテストを先に通す。先頭教師・EOSの予測位置、無効なラベル、mask内の空隙と右paddingも確認する。

## 実行

```powershell
.\.venv\Scripts\python.exe tools/test_cmhg_qlora_runtime.py
.\.venv\Scripts\python.exe tools/probe_cmhg_qlora_resource.py --phase preflight
.\.venv\Scripts\python.exe -u tools/probe_cmhg_qlora_resource.py --phase probe
.\.venv\Scripts\python.exe -u tools/probe_cmhg_qlora_resource.py --phase reload
```

`preflight` はデータv2の固定ファイル・ID列・独立検証結果と、今回の規則・コードを照合し、6例を固定する。`probe` と `reload` は必ず別プロセスで実行する。既存の実行記録は上書きしない。隔離済みPEFTを使うため、この環境ではGPUフェーズの起動に昇格実行が必要だった。

## 保存と復元の検査

技術確認用adapter、optimizer/RNG、数値比較用の限定logitsを `outputs/cmhg_qlora_resource_gate_v1/` に保存し、Git対象外とする。基盤モデルの重みを複製しない。技術確認用adapterを本学習の初期値や最終成果物へ流用しない。

再読込では元の基盤モデルを新しいプロセスで読み、同じfloat32学習準備を適用する。adapterの全テンソルとoptimizer状態は完全一致、CPU/CUDAのRNGは復元を確認する。各例の教師予測の最初8位置とEOS予測位置について全語彙のlogitsを比較し、atol=rtol=1e-5以内を条件とする。記事全体の品質や全位置の完全一致の認定ではない。

これは学習状態の再読込経路の確認である。最終の適応前後評価では両条件を同じ推論経路にそろえる。今回のfloat32学習準備経路を、元の直接条件のbfloat16推論と無条件に同一視しない。

実行済みの資源量・保存復元結果は[確認結果](../../results/cmhg_qlora_resource_gate_v1.md)を参照する。
