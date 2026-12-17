# 実験設定

2026年12月16日時点で[適応前後評価](cmhg_qlora_eval_v1/README.md)は両条件とも完了した。保存済みの各3,000応答を維持し、[参照の入れ替え・数字列・記号出力・掲載先の追加分析](cmhg_reference_checks_v1/README.md)を行った。[結果と限界](../results/cmhg_reference_checks_v1.md)に各分析の分母と解釈をまとめた。

以下は2026年12月8日以前の履歴。12月8日の状況：[本学習の完了記録](../results/cmhg_qlora_train_v1_completion.md)を検証し、検証90例だけで選択したepoch1・150更新のadapterを採用した。00:14に[適応前後評価v1](cmhg_qlora_eval_v1/README.md)を起動し、読込確認→適応前3000件→適応後3000件→集計を順次実行する。人手の内容評価は研究範囲外。以下の過去時点の「次に実装」「本学習未実施」は履歴である。

モデルrevision、tokenizer、プロンプト、生成パラメータ、候補作成規則、seedを設定ファイルとして保存します。設定を変更したら新しい設定IDを付け、過去のrunを上書きしません。

2026年12月1日の本評価は [cmhg_main_v1/README.md](cmhg_main_v1/README.md) を参照。各言語500件を開発集合と分離して固定し、条件・候補ID・監査・SHA-256を保存した。従来の各言語200件は開発実験にも使用済みの候補であり、本評価集合とは別である。

直接条件の本評価は2026年12月2日に完了。[cmhg_pivot_gate_v1/README.md](cmhg_pivot_gate_v1/README.md) は次段階の翻訳媒介の開発用動作確認で、各言語10件を使う。本比較とは区別する。

翻訳ゲート30記事は同日に完了し、この設定の本比較への拡大は保留した。次は [cmhg_selection_controls_v1/README.md](cmhg_selection_controls_v1/README.md) で同じ本評価記事の本文あり・なし×候補の4循環を検証する。既存1500出力を再利用し、新規10500出力を取得する。

2026年12月7日の [cmhg_qlora_feasibility_v1/README.md](cmhg_qlora_feasibility_v1/README.md) は全量CSVの完全一致棚卸しと合成入力による短い技術確認であり、実データ適応や品質比較ではない。準備は継続するが、学習・検証集合と資源・保存復元の条件を整えるまで本学習は開始しない。

同日の [cmhg_qlora_data_v2/README.md](cmhg_qlora_data_v2/README.md) で、各言語学習300件・検証30件を1024 token以内・切り詰めなしに固定し、指定尺度の近重複と原CSV・token列等を独立再検証した。v1は監査用プール不足で停止し履歴として保持する。データ集合は固定済みだが、実用長のGPU資源・adapter保存復元・学習設定の固定は次段階である。

その後、[cmhg_qlora_resource_gate_v1](cmhg_qlora_resource_gate_v1/README.md) の6例・12 microstep・2更新と別プロセスの保存復元確認が通過した。[cmhg_qlora_train_v1](cmhg_qlora_train_v1/README.md) のrunner・中断再開はCPUの5テストを経てコード・順序を固定し、12月7日22:20に本学習を起動した。[開始記録](../results/cmhg_qlora_train_v1_start.md)は進行中の確認であり、学習完了や品質改善を示さない。[cmhg_qlora_eval_v1](cmhg_qlora_eval_v1/README.md) は学習と並行してCPU上で準備し、7テストと3000入力検査後にコード・promptを固定した。適応前後のGPU評価は学習完了後の工程である。
## 12月9日に追加した補助評価

- [CINO-BERTScore](cmhg_cino_bertscore_v1/README.md)：既存直接生成1500件の採点と固定対照を実施。得点の高さを事実正確性と解釈しない。
- [Codexの事実対応評価](cmhg_ai_faithfulness_v1/README.md)：固定代表例12件の全文を読んだ根拠付きのAI判定を完了。人手評価は実施不可のままとする。
