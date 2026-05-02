from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

base_model = "./Qwen2.5-0.5B-Instruct"
lora_model = "./lora-finetuned"

tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    dtype="float32",
    device_map="cpu"
)
model = PeftModel.from_pretrained(model, lora_model)

# 固定提问
prompt = "你好！你是谁？"

inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to("cpu")

# 超稳定生成参数（彻底不随机、不跑偏）
outputs = model.generate(
    **inputs,
    max_new_tokens=30,
    temperature=0.1,    # 几乎不随机
    top_p=0.3,          # 保守
    do_sample=False     # 固定输出
)

print(tokenizer.decode(outputs[0], skip_special_tokens=True))