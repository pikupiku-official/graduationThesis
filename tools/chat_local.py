"""Interactive local chat using the recorded Qwen3-14B revision; no chat logs."""

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if (ROOT / ".cache/huggingface/hub/models--Qwen--Qwen3-14B").exists():
    os.environ.setdefault("HF_HOME", str(ROOT / ".cache" / "huggingface"))


def main():
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer, BitsAndBytesConfig

    if not torch.cuda.is_available():
        raise SystemExit("CUDA GPUが見つかりません。.venvのPythonで起動してください。")
    model_id = "Qwen/Qwen3-14B"
    revision = "40c069824f4251a91eefaf281ebe4c544efd3e18"
    print(f"{model_id} を読み込み中（初回は時間がかかります）…", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(model_id, revision=revision, local_files_only=True)
    model = AutoModelForCausalLM.from_pretrained(
        model_id,
        revision=revision,
        local_files_only=True,
        device_map="auto",
        dtype=torch.bfloat16,
        quantization_config=BitsAndBytesConfig(
            load_in_4bit=True,
            bnb_4bit_quant_type="nf4",
            bnb_4bit_compute_dtype=torch.bfloat16,
        ),
        low_cpu_mem_usage=True,
    )
    model.eval()
    system = {"role": "system", "content": "あなたは親切なアシスタントです。ユーザーの言語で自然に会話してください。"}
    messages = [system]
    print("準備完了。1行入力してEnter。 /clear: 会話リセット /exit: 終了")
    while True:
        try:
            prompt = input("\nあなた> ").strip()
        except (EOFError, KeyboardInterrupt):
            print("\n終了します。")
            break
        if prompt == "/exit":
            break
        if prompt == "/clear":
            messages = [system]
            print("会話をリセットしました。")
            continue
        if not prompt:
            continue
        candidate = messages + [{"role": "user", "content": prompt}]
        inputs = tokenizer.apply_chat_template(
            candidate, tokenize=True, add_generation_prompt=True,
            enable_thinking=False, return_tensors="pt", return_dict=True,
        ).to(model.device)
        if inputs["input_ids"].shape[-1] > 4096:
            print("会話が長くなりました。 /clear でリセットするか、入力を短くしてください。")
            continue
        print("Qwen> （生成中…）", flush=True)
        try:
            with torch.inference_mode():
                output = model.generate(
                    **inputs, max_new_tokens=512, do_sample=True,
                    temperature=0.7, top_p=0.8, top_k=20,
                    pad_token_id=tokenizer.eos_token_id,
                )
        except KeyboardInterrupt:
            print("\n生成を中断して終了します。")
            break
        reply = tokenizer.decode(output[0, inputs["input_ids"].shape[-1]:], skip_special_tokens=True).strip()
        print(reply)
        messages = candidate + [{"role": "assistant", "content": reply}]


if __name__ == "__main__":
    main()
