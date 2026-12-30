"""python train.py --smoke            5 full-length steps on filler text: does it fit?
python train.py --name v1          real run on data/train.jsonl -> adapters/v1"""
import argparse, json, random
from unsloth import FastLanguageModel          # import before trl
from unsloth.chat_templates import train_on_responses_only
import torch
from datasets import Dataset
from trl import SFTConfig, SFTTrainer

p = argparse.ArgumentParser()
p.add_argument("--smoke", action="store_true")
p.add_argument("--name", default="v1")
p.add_argument("--len", type=int, default=1024)
p.add_argument("--epochs", type=float, default=2)
p.add_argument("--lr", type=float, default=1e-4)
p.add_argument("--model", default="unsloth/Meta-Llama-3.1-8B-Instruct-bnb-4bit")
a = p.parse_args()

model, tok = FastLanguageModel.from_pretrained(
    a.model, max_seq_length=a.len, load_in_4bit=True)
model = FastLanguageModel.get_peft_model(
    model, r=16, lora_alpha=16, lora_dropout=0, random_state=42,
    target_modules=["q_proj", "k_proj", "v_proj", "o_proj",
                    "gate_proj", "up_proj", "down_proj"],
    use_gradient_checkpointing="unsloth")       # trades speed for VRAM

if a.smoke:
    rows = [[{"role": "user", "content": "hi"},
             {"role": "assistant", "content": "word " * a.len * 2}]] * 40
else:
    with open("data/train.jsonl", encoding="utf-8") as f:
        rows = [json.loads(line)["messages"] for line in f if line.strip()]

texts = [tok.apply_chat_template(m, tokenize=False) for m in rows]
if not a.smoke:                                 # never train on a cut-off answer
    fits = [t for t in texts
            if len(tok(t, add_special_tokens=False)["input_ids"]) <= a.len]
    print(f"{len(fits)} of {len(texts)} examples fit in {a.len} tokens")
    texts = fits
    if len(texts) < 20:
        raise SystemExit("Too few examples to train on.")
random.Random(42).shuffle(texts)
held = 0 if a.smoke else max(2, len(texts) // 10)
make = lambda t: Dataset.from_dict({"text": t})

trainer = SFTTrainer(
    model=model, processing_class=tok,
    train_dataset=make(texts[held:]), eval_dataset=make(texts[:held]) if held else None,
    args=SFTConfig(
        output_dir="checkpoints", dataset_text_field="text", max_length=a.len,
        per_device_train_batch_size=1, per_device_eval_batch_size=1,
        gradient_accumulation_steps=4, learning_rate=a.lr,
        num_train_epochs=a.epochs, max_steps=5 if a.smoke else -1,
        eval_strategy="epoch" if held else "no", prediction_loss_only=True,
        optim="adamw_8bit", bf16=True, logging_steps=1 if a.smoke else 5,
        save_strategy="no", report_to="none", seed=42,
        dataset_num_proc=1))                    # Windows: no worker processes
trainer = train_on_responses_only(              # learn only the answer you approved
    trainer, last_response_only=True,
    instruction_part="<|start_header_id|>user<|end_header_id|>\n\n",
    response_part="<|start_header_id|>assistant<|end_header_id|>\n\n")
trainer.train()

print(f"peak VRAM: {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB at {a.len} tokens")
if not a.smoke:
    model.save_pretrained(f"adapters/{a.name}")
    tok.save_pretrained(f"adapters/{a.name}")
    print(f"saved adapters/{a.name}")
