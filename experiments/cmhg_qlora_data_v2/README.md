# QLoRA学習・検証データ v2

2026年12月7日。CMHGの実データ適応に先立ち、学習用・checkpoint選択用の検証集合を分離するデータ準備である。学習の実行条件や適応品質を確定したものではない。

## 固定した選出規則

- 元データとtokenizerのrevisionは直接条件の本評価と同じ。生CSV9ファイルのハッシュを確認する。
- 各言語で学習300件・検証30件。3言語で900件・90件。件数はローカルの小規模補助実験の準備用で、効果検出力の保証に基づくものではない。
- seedは20261207。NFC正規化・空白統一した本文ハッシュの固定順位でshortlistを各言語最大6000件に絞る。原文の最初の適格行を同一本文の代表とする。
- 教師見出しが本文に直接含まれるものを、空白統一後と空白除去後の両方で除外する。欠損・既知の注釈記事ID・全注釈済みとの本文／見出し一致・URL不明・曖昧な重複IDも除外する。
- 正規化本文は80〜4096コードポイント、本文64 token以上、教師見出し8〜384 token。指示文・chat template・教師・EOS全体が1024 token以内。原文・教師を切り詰めない。元の直接生成と同じsystem/user指示とthinking無効のtemplateを使う。
- 各言語600件の適格な監査用プールを先に決める。全注釈済み高・低スコア9000行、全言語のプールを合わせ、本文完全一致・見出し一致・観測された別名URL・空白除去後の文字5-gram集合Jaccard 0.8以上で連結する。
- 全注釈済み・記録済み開発露出を保護する。保護成分を除き、全言語を通じて1成分1記事だけを選ぶ。選出後、別の固定ハッシュ順位で検証30件／言語を割り当てる。同一成分を学習と検証へ分けない。
- 不足時は停止する。対象件数・seed・長さ・poolを黙って変えず、新しいconfig_idで記録する。

[v1](../cmhg_qlora_data_v1/README.md)は監査用プール800件に対してmnが673件で停止した。v2ではプールを600件へ変更した。学習300・検証30、shortlist6000、seed、長さ、除外規則は維持した。データ件数を見た実務上の変更であり、適応結果を見た条件変更ではない。

## 保存物と使い方

`protocol.json` は規則、`cohort.json` は選出行のID・原CSVの行番号・本文等のハッシュ・成分・split・token長、`audit.json` は除外や近重複の監査、`freeze.json` はファイル・コード・処理済みデータのハッシュを保存する。行番号 `row_index` はヘッダを除く0始まり。rawと記した本文・見出しハッシュは、原CSVの文字列の前後空白を除いたものに対するSHA-256である。

本文・教師そのものをGit対象の場所へ複製しない。モデルに渡すID列とlabelsは `data/processed/cmhg_qlora_data_v2/train.jsonl` と `validation.jsonl` に保存し、既存のGit除外規則に従う。labelsは指示と本文のprompt部分を `-100` とし、教師とEOSだけを学習対象にする。

```powershell
.\.venv\Scripts\python.exe tools/test_cmhg_qlora_data.py
.\.venv\Scripts\python.exe -u tools/prepare_cmhg_qlora_data.py --experiment experiments/cmhg_qlora_data_v2
.\.venv\Scripts\python.exe -u tools/verify_cmhg_qlora_data.py --experiment experiments/cmhg_qlora_data_v2
```

準備処理は固定済みの集合を上書きしない。固定後はverifyだけを実行する。verifyは元CSV・別名URL・token列・教師とEOS・loss maskを照合し、選出記事同士および全保護本文とのJaccardを、準備時のprefix joinとは別のサイズ条件付き総当たりで再確認する。

## 範囲と残る開始条件

短い完全な記事を選ぶため、本評価500件やCMHG全体と同じ長さ分布を代表しない。近重複の保証は指定した文字列尺度と全保護本文＋固定プール内に限られ、未選出の全量行を経由する成分、意味的な同一事件、未観測の注釈URLまでは網羅しない。全量側の見出し品質・本文対応も独立評価していない。

1024 tokenでの14B学習を保証したものではない。実用長での資源確認、adapter保存・再読込、学習設定とcheckpoint選択規則の固定を別に行ってから本学習を開始する。本評価の記事・選択肢・出力は保持する。

実行済みの件数と確認結果は [準備結果](../../results/cmhg_qlora_data_v2_preparation.md) を参照する。
