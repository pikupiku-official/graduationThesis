# QLoRA本学習v1の完了記録

本学習は2026年12月7日23:56（日本時間）に終了した。学習900例×2 epoch、microbatch1・勾配蓄積6で、1800 microbatch・300 optimizer更新を完了した。[集約JSON](cmhg_qlora_train_v1_completion.json)は保存記録と固定した例順序を照合した結果である。見出し生成・選択の適応前後評価は別工程であり、この完了記録を品質改善の結果とはしない。

## 固定条件

Qwen/Qwen3-14Bのrevision `40c069824f4251a91eefaf281ebe4c544efd3e18`、RTX 5060 Ti 16GB、NF4・計算bfloat16・double quantizationなし、SDPA、学習準備で非量子化parameterをfloat32にした。LoRAはall-linear・rank8・alpha16・dropout0.05、AdamWは学習率0.0001一定・weight decay0、勾配norm上限1、seed42。教師とEOS込み1024 token以内・切り詰めなしの固定データを用い、元の基盤と新しいadapterから開始した。

条件・依存版・loss・検証規則は[設計と再開手順](../experiments/cmhg_qlora_train_v1/README.md)と[設計protocol](../experiments/cmhg_qlora_train_v1/protocol.json)に従い、変更していない。

## 検証とcheckpoint選択

各epoch境界で検証90例（各言語30例）をeval modeで処理した。下表は例ごとの教師/EOS平均NLLを言語内で平均し、その3言語macro平均を取った値であり、小さい方を選ぶ。

| epoch | bo | mn | ug | 言語macro平均 |
| --- | ---: | ---: | ---: | ---: |
| 0：参照 | 1.011153 | 1.110704 | 1.489645 | 1.203834 |
| 1 | 0.640351 | 0.739727 | 0.743809 | **0.707962** |
| 2 | 0.649320 | 0.721972 | 0.779694 | 0.716996 |

事前の規則どおり、適応後のepoch1・2だけからmacro平均が最小のepoch1を選択した。採用先は `outputs/cmhg_qlora_train_v1/checkpoints/update_00150/adapter/`。epoch0は参照で、候補には含めていない。本評価の生成・選択結果をcheckpoint選択に使っていない。NLLの低下を意味的正確性や生成品質の改善に読み替えない。

## 完了時の照合

- 最終状態は300更新・2 epoch・次の例位置0で、検証epoch0・1・2の各90例がそろっている。
- 全1800 microbatchが固定順序に一致した。各言語600回、すなわち学習300例を各2回処理した。
- 完成済みcheckpointは0〜300更新の10更新刻みで31個。commitの連鎖、最終状態と採用checkpointの保存物ハッシュを検証した。失敗記録は0件。
- 固定した学習コード・設計・データの来歴と選択規則を再検証した。重み・optimizer/RNG・詳細ログはGit対象外の `outputs/cmhg_qlora_train_v1/` に保持している。

集約JSONには完了記録と採用commit、実装freezeのSHA-256を記録した。開始時の[スナップショット](cmhg_qlora_train_v1_start.md)は当時の記録として保持する。

次は[適応前後の本評価](../experiments/cmhg_qlora_eval_v1/README.md)で、同じ推論経路の適応前・適応後を取得する。人・専門読者による内容評価は研究範囲外であり、意味的正確性は未検証として残す。
