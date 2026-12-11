# 中国語を介する開発用の動作確認 v1

対象は本評価と分離したbo・mn・ug各10記事、計30記事。**開発用の実現可能性確認であり、本評価のモデル品質比較ではない。**

固定条件は `protocol.json`、選出ID・原文ハッシュ・チャンクハッシュは `cohort.json`、準備コード・ソース・設定のハッシュと固定時刻は `freeze.json` を参照。[設計・選定根拠と限界](../../docs/翻訳媒介実験.md)に判断を記録した。

```powershell
.\.venv\Scripts\python.exe tools/test_cmhg_pivot.py
.\.venv\Scripts\python.exe tools/run_cmhg_pivot_gate.py --preflight-only
.\.venv\Scripts\python.exe -u tools/run_cmhg_pivot_gate.py
```

コマンドはリポジトリのルートから実行する。通常実行も全件のソース・設定照合を行い、同じ条件・コードであれば記録済みチャンクと下流出力を飛ばして再開する。ファイルロックで二重実行を拒否し、別設定・重複・不完全な末尾行は停止する。モデルは既存のローカルキャッシュだけを使用する。

各記事を中国語へ翻訳した後、原文・中国語訳・入力token予算を合わせた原文先頭部分の3条件で選択・生成を実行する。翻訳器へ見出し・選択肢を渡さない。見出し生成は両入力で元言語と文字体系を同じ指示で明示する。

59チャンクの翻訳と最大180出力の下流動作確認を行う。技術的な翻訳失敗はそのまま記録し、その記事の下流6出力をすべてスキップする。記事の差し替えや成功例だけの集計はしない。

出力はすべてGit対象外の `outputs/cmhg_pivot_gate_v1/` に保存する。

- `run_manifest.json`：実行条件、コードハッシュ、環境、プロンプト
- `events.jsonl`：各翻訳チャンク、下流生成・選択、記事完了・失敗記録
- `progress.json`：保存済みチャンク数、下流出力数、完了記事数。プロセスの稼働自体を保証するファイルではない
- `gate_summary.json`：全30記事の動作確認が終了してから生成する集計
- `completion.json`：動作確認の完了時刻とイベントログのSHA-256
- `stdout.log`、`stderr.log`：バックグラウンド実行のログ

```powershell
Get-Content outputs/cmhg_pivot_gate_v1/progress.json
Get-Content outputs/cmhg_pivot_gate_v1/stdout.log -Tail 5
Get-Content outputs/cmhg_pivot_gate_v1/stderr.log -Tail 5
```

動作確認が完了しても、意味的な翻訳品質は自動認定しない。集計の `ready_for_main` はfalseとし、原文根拠、技術的な失敗、欠落・短縮、実行時間を点検して本比較の可否を判断する。必要な変更は別のconfig_idで行い、既存の固定設定・出力を上書きしない。
