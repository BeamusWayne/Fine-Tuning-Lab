from transformers import (
    AutoModelForCausalLM,
    AutoTokenizer,
    TrainingArguments,
    DataCollatorForLanguageModeling
)
from peft import LoraConfig, get_peft_model
from datasets import load_dataset
import torch
import json

# ---------------------- 配置 ----------------------
model_name = "./Qwen2.5-0.5B-Instruct"
dataset_path = "./train_data.json"
output_dir = "./lora-finetuned"

# 加载分词器 & 模型
tokenizer = AutoTokenizer.from_pretrained(model_name)
tokenizer.pad_token = tokenizer.eos_token

model = AutoModelForCausalLM.from_pretrained(
    model_name,
    dtype=torch.float32,
    device_map="cpu"
)

# LoRA
lora_config = LoraConfig(
    r=8,
    lora_alpha=32,
    target_modules=["q_proj", "v_proj"],
    lora_dropout=0.05,
    bias="none",
    task_type="CAUSAL_LM"
)
model = get_peft_model(model, lora_config)
model.print_trainable_parameters()

# ---------------------- 数据处理 ----------------------
def format_data(example):
    messages = example["conversation"]
    text = tokenizer.apply_chat_template(
        messages,
        tokenize=False,
        add_generation_prompt=False
    )

    tokenized = tokenizer(
        text,
        truncation=True,
        max_length=256,
        padding="max_length"
    )
    tokenized["labels"] = tokenized["input_ids"].copy()
    return tokenized

dataset = load_dataset("json", data_files=dataset_path)
dataset = dataset.map(format_data)
dataset = dataset["train"]

# ---------------------- 训练参数 ----------------------
training_args = TrainingArguments(
    output_dir=output_dir,
    per_device_train_batch_size=1,
    learning_rate=2e-4,
    num_train_epochs=5,
    logging_steps=5,
    save_strategy="epoch",
    fp16=False,
    use_cpu=True,
    report_to="none"
)

# ---------------------- 普通 Trainer（不使用 SFTTrainer） ----------------------
from transformers import Trainer

trainer = Trainer(
    model=model,
    args=training_args,
    train_dataset=dataset,
    data_collator=DataCollatorForLanguageModeling(tokenizer=tokenizer, mlm=False),
)

trainer.train()

model.save_pretrained(output_dir)
tokenizer.save_pretrained(output_dir)
print("✅ 微调完成！")