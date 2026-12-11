# QLoRAデータ準備 v1（未成立）

2026年12月7日の準備で、固定した1024-token上限等を満たすモンゴル語の候補が、shortlist6000件中673件となり、予定した監査用プール800件に届かなかった。コードは規則どおり停止した。近重複グラフの作成・学習／検証集合の固定・CMHGによる適応は行っていない。

元の `protocol.json` と[失敗記録](../../results/cmhg_qlora_data_v1_preparation_failure.json)を保持した。実行時の新規コードはGit対象外の `outputs/cmhg_qlora_data_v1/` に退避した。対象件数と長さ・seed等を維持し、監査用プールだけ600件へ変更した [v2](../cmhg_qlora_data_v2/README.md) へ引き継ぐ。モデル出力に基づく選び直しではない。
