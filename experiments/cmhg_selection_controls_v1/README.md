# 本文・候補順の選択課題対照 v1

2026年12月2日に、直接条件の結果を確認した後の追加診断として固定した。既存のbo・mn・ug各500記事と同じ4候補を使い、本文の有無と候補の循環順序への依存性を調べる。新規の対照出力を得る前に `protocol.json` と `freeze.json` を保存した。独立した事前登録済み検証とは呼ばない。

## 条件

| 本文 | 左循環シフト | 出力 |
| --- | --- | --- |
| あり | 0（元の順序） | 来歴と条件を照合した本評価の1500出力を再利用 |
| あり | 1・2・3 | 各記事で3出力を新規取得 |
| なし | 0・1・2・3 | 各記事で4出力を新規取得 |

各記事の正解候補は4位置を1回ずつ占める。候補のID・見出し・役割を保ったまま左循環させ、表示番号を1〜4に付け直し、正解候補IDから正解番号を再計算する。本文なし条件は既存の指示・見出し候補・見出し順を保ち、本文欄だけを空文字列にする。本文の代わりに別の説明文や答えを挿入しない。

Qwen3-14Bのモデル・tokenizer revision、4bit NF4、greedy、thinking無効、seed=42、8-token上限は直接条件と同じである。既存出力を再利用する際は、予測SHA-256、固定集合、候補ID・順序・見出し、回答判定、モデルrevision・seed等を検証する。読込後のgeneration configも元runの記録と一致しなければ停止する。

新規出力10500件と既存1500件で計12000条件セルになる。元記事は1500件のままであり、繰り返しを独立した12000記事と数えない。

## 推定・報告

主な比較は、各記事で4順序の正解率を平均し、本文あり平均から本文なし平均を引いた対応差である。言語別に500記事を単位として2000回bootstrap（seed=42）し、平均と95%区間を報告する。言語別の記述的な区間であり、多重比較全体を補正した検定結果とは扱わない。

同じ記事集合での正解位置別正解率、4順序で選んだ候補IDが一致する割合、4順序すべてで正解した割合、無効回答数も集計する。参照見出しの部分文字列を本文に含む／含まない記事も分ける。全件と全8セルがそろうまで最終集計を行わない。

4循環は24順列を網羅せず、純粋な絶対位置効果だけを操作するものでもない。本文なしは不完全な入力でもあるため、結果は本文入力への依存性と循環順序への感度として解釈し、意味理解の証明としない。候補共有に由来する記事間の関係や、表面一致を使った選択も残る。

## 実行・再開

リポジトリのルートから実行する。重みの新規ダウンロードは行わない。

```powershell
.\.venv\Scripts\python.exe tools/test_cmhg_selection_controls.py
.\.venv\Scripts\python.exe tools/run_cmhg_selection_controls.py --preflight-only
.\.venv\Scripts\python.exe -u tools/run_cmhg_selection_controls.py
```

同一コード・固定条件のまま再実行すると、記録済み条件セルを飛ばして再開する。条件・コードハッシュ変更、異なる候補順、候補IDと回答の対応不整合、重複、不完全な末尾行は停止する。ファイルロックで同じrunへの二重起動を防ぐ。

`outputs/cmhg_selection_controls_v1/` にrun manifest、予測JSONL、進捗、ログを保存する。記録は既存の `.gitignore` でGit対象外。完了後の集計JSONだけを `results/cmhg_selection_controls_v1_summary.json` にも保存する。

```powershell
Get-Content outputs/cmhg_selection_controls_v1/progress.json
Get-Content outputs/cmhg_selection_controls_v1/stdout.log -Tail 5
Get-Content outputs/cmhg_selection_controls_v1/stderr.log -Tail 5
```

`completed_new_predictions` は新規10500出力の保存件数。`completed_article_blocks` は7出力をすべて取得した記事数で、元の1500記事を分母とする。`completion.json` は全出力と集計の完了を示す。進捗ファイルだけで現在のプロセス稼働を保証しない。

## 確認記録

2026年12月3日14:14（日本時間）に全10500新規出力と1500再利用出力の集計を完了した。予測SHA-256、公開／run内集計の一致と、復旧前の9008出力のバイト列保持を確認した。[結果表](../../results/cmhg_selection_controls_v1_results.md)と[回答番号の補助集計](../../results/cmhg_selection_controls_v1_response_labels.json)を参照。下記は開始時・復旧時の履歴である。

2026年12月2日：7件の整合性テストが通過し、10500入力の事前検査が通過。最大プロンプト長は本文あり8523 token、本文なし1847 token。既存の直接条件と同じ `.venv`・GPU環境で実行を開始し、両条件の出力保存を確認した。途中の出力を最終結果と扱わない。

## 2026年12月3日の中断・復旧

同日01:40頃（日本時間）、予測9008件を同期保存した後、`progress.tmp` から `progress.json` への差し替えがWindowsの `PermissionError [WinError 5]` で停止した。進捗表示は9007件のままだったが、予測JSONLには9008件が保存されていた。元ログはそのまま保持する。

推論・分析の固定コードは変更せず、次の復旧用ランチャーを追加した。保存済み全行の重複・候補IDと番号の対応、固定条件とコードハッシュを確認し、既存のランナーをそのまま呼び出す。対策は実行ディレクトリの `progress.tmp` → `progress.json` の差し替えに限り、PermissionErrorを最大8回再試行する。それでもロック中なら表示更新だけを次回へ延期する。予測・設定・他パスの保存エラーは抑制しない。

```powershell
.\.venv\Scripts\python.exe tools/test_cmhg_controls_recovery.py
.\.venv\Scripts\python.exe -u tools/resume_cmhg_selection_controls.py
```

4件の復旧テストと既存の7件の対照テストが通過した。復旧前の予測ファイルのバイト数・SHA-256、元の固定コードハッシュ、ランチャー自身のハッシュは `recovery_*.json` に記録する。完走時には元の予測バイト列が接頭部分として保持されたかも記録する。復旧用ログは `stdout.resume_20261203.log`、`stderr.resume_20261203.log` で、元ログを上書きしない。表示が更新できない場合も保存済み件数は予測JSONLとログから確認する。
