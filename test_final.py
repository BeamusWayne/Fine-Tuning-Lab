from transformers import AutoModelForCausalLM, AutoTokenizer
from peft import PeftModel

# 路径
base_model = "./Qwen2.5-0.5B-Instruct"
lora_model = "./lora-finetuned"

# 加载
tokenizer = AutoTokenizer.from_pretrained(base_model)
model = AutoModelForCausalLM.from_pretrained(
    base_model,
    dtype="float32",
    device_map="cpu"
)
model = PeftModel.from_pretrained(model, lora_model)

# ===================== 核心修复 =====================
prompt = "你好！你是谁？"

# 最稳定的输入方式（彻底避开格式错误）
inputs = tokenizer(
    prompt,
    return_tensors="pt"
).to("cpu")

# 生成
outputs = model.generate(
    **inputs,
    max_new_tokens=100,
    temperature=0.6
)

# 输出结果
print(tokenizer.decode(outputs[0], skip_special_tokens=True))