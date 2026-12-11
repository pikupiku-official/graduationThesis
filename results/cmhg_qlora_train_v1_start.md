# QLoRA本学習v1の実装・開始記録

2026年12月7日22:20（日本時間）に、固定済みの本学習をローカルRTX 5060 Ti 16GBで起動した。学習900例・検証90例、2 epoch・最大300 optimizer更新である。これは開始時の確認記録であり、学習完了や適応品質の改善を示す結果ではない。

## 実装と事前確認

- [固定設計](../experiments/cmhg_qlora_train_v1/protocol.json)と[設計freeze](../experiments/cmhg_qlora_train_v1/freeze.json)は変更しない。[実装freeze](../experiments/cmhg_qlora_train_v1/implementation_freeze.json)でコード7ファイル、テスト証跡、各epochの例順序を結び付けた。
- [runner](../tools/run_cmhg_qlora_train.py)と[共通学習ループ](../tools/cmhg_qlora_training.py)を実装した。生成課題の教師/EOS lossだけを学習し、microbatch1・蓄積6、各更新に各言語2例、AdamWの学習率0.0001一定、seed42で実行する。
- [CPUテスト](../tools/test_cmhg_qlora_training.py)は5件通過した。[証跡JSON](cmhg_qlora_training_tests_v1.json)にソースのハッシュを記録した。dropoutを含む小型モデルで、epoch途中の中断後にモデル・optimizerを再作成し、保存物から再開しても、連続実行と全更新履歴・重み・optimizer・最終RNGが完全一致した。
- 他のテストは言語均等の例順序、未完成保存の除外・破損検出、別設定・不正な次位置の拒否、epoch0の候補除外・悪化時と同値時の選択を確認する。これはCPU上の実装確認であり、GPU全学習や異なる環境のbit単位再現を保証しない。
- preflightでデータfreeze・独立再検証・資源ゲート・実装証跡を照合した。学習900例と検証90例のNFC正規化本文の重複はなく、元の14B固定基盤から新しいadapterを初期化した。技術ゲートのadapterは使っていない。
- 既存の本評価・選択対照の予測3ファイルのハッシュは集計記録と一致した。関連する固定コード・設定32件のハッシュも照合した。

## 実行条件と保存

基盤はQwen/Qwen3-14B、revision `40c069824f4251a91eefaf281ebe4c544efd3e18`。NF4、double quantizationなし、計算bfloat16、SDPA、学習準備の非量子化パラメータはfloat32、全linear層rank8・alpha16・dropout0.05である。入力は教師/EOS込み1024 token以内、切り詰めなし。Python 3.12.10、torch 2.14.0+cu130、transformers 5.17.0、accelerate 1.15.0、bitsandbytes 0.50.2、隔離PEFT 0.22.0を使う。

実行コマンドは次のとおり。起動は非表示のバックグラウンドプロセスで行った。再実行時は最新の完成済みcheckpointから再開し、実行中はロックで二重起動を拒否する。

```powershell
.\.venv\Scripts\python.exe -u tools/run_cmhg_qlora_train.py
```

学習前の検証終了時、10更新ごと、各epochの検証終了時に保存する。adapter・optimizer・CPU/CUDA/Python RNG・次の例位置・履歴を一時ディレクトリへ保存し、ファイルハッシュ付きcommitを作ってから完成名へ変更する。未完成保存と失敗記録を保持し、最後の完成済み保存から未保存更新を再実行する。OOMや非有限値で長さ・batch・精度を自動変更しない。

詳細はGit対象外の `outputs/cmhg_qlora_train_v1/` にある。`run_manifest.json` は実行条件、`checkpoints/update_XXXXX/commit.json` は完成済み保存の根拠、`progress.json` は表示用である。重み・optimizer・ログ・隔離依存パッケージはGit除外を確認した。既存の `.venv` パッケージを変更していない。

## 起動後の確認

22:27:22（日本時間）のスナップショットで、学習前の検証90例と10／300 optimizer更新の保存を確認した。完成済みcheckpointは `update_00000` と `update_00010`。後者の保存物5ファイルのハッシュを照合し、更新履歴のloss・勾配normが有限であることと、60 microbatch（各言語20例）が固定順序の先頭に一致することを確認した。[機械可読スナップショット](cmhg_qlora_train_v1_start.json)を保存した。学習はバックグラウンドで継続中であり、この記録は進捗の自動更新を行わない。

検証はepoch0・1・2で全90例を処理する。epoch1・2だけから言語macro平均・例単位教師/EOS NLLが最小のcheckpointを選び、同値なら早いepochとする。epoch0は参照であり候補にしない。学習完了時は `completion.json` に選択した保存先を残す。

## 残る作業

全300更新・各epoch検証・選択結果と保存物の整合を確認する。次に、両条件を同じbfloat16固定NF4推論経路にそろえた生成・選択の適応前後評価runnerと集約を実装する。既存の直接出力は保持し、条件一致を照合できなければ適応前も新規取得する。学習や検証NLLの変化だけで、見出し生成・選択の品質改善を断定しない。
