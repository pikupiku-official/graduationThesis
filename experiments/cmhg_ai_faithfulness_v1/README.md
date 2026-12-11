# Codexによる本文への事実対応評価

2026年12月9日、本人から「事実の正しさ」をCodexに任せる明示指示を受け、従来の文字列点検から、根拠付きのAI判定へ対象を広げた。人・専門読者による評価は実施不可のままとし、その実施待ち工程は置かない。

評価者はこのチャットのCodexであり、正確な基盤モデルのsnapshotは取得できない。判定の対象は「生成の主張が与えられた本文に支持されるか」であり、本文自身が実世界で真実かを外部取材等で確かめる評価ではない。参照・既存指標を以前に見た事後分析で、盲検ではない。

既存の固定代表例12件の全文と生成文を読み、主体・行為・対象・数値・時点を必要に応じて分けて判定した。支持、矛盾、根拠不足、保留、検証可能な主張なしを区別する。見出しの形式や省略・中心性は別欄に記録し、低いchrF、高いCINO、数字列の不一致だけを判定理由にしない。

[プロトコル](protocol.json)と[元資料・12件の固定](freeze.json)を先に保存し、最初の3例をpilotとして保持した。その後、残り9例の全文を読んで同じ手順で記録した。ラベルはCodexが文章を読んで作成したものであり、exporterが文字列一致だけから生成したものではない。exporterは引用の位置とSHAを検証する。

```powershell
.venv\Scripts\python.exe tools/export_cmhg_ai_faithfulness_pilot.py
.venv\Scripts\python.exe tools/export_cmhg_ai_faithfulness_review.py
```

実行済み：12/12件。公開する[結果と解釈](../../results/cmhg_ai_faithfulness_v1_review.md)、[判定JSON](../../results/cmhg_ai_faithfulness_v1_review.json)には主張・理由・原文位置・SHAを保存した。正確な引用と全文はGit対象外の `outputs/cmhg_ai_faithfulness_v1/review_v1.json` と元資料にある。初回3例のpilotは変更していない。

この12件はchrFの高低と選択正誤から選んだ診断事例である。AIラベルの件数は記載できるが、母集団の内容正解率や人の専門読者による正解ラベルにはしない。別のAIや同じAIの再判定を独立した人手検証として扱わない。
