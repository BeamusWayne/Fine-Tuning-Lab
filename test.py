from transformers import AutoModelForCausalLM, AutoTokenizer

# 模型路径（你现在的结构完全正确）
model_name = "./Qwen2.5-0.5B-Instruct"

# 加载分词器
tokenizer = AutoTokenizer.from_pretrained(model_name)

# 加载模型 —— 强制用 CPU，避开 Mac MPS 报错
model = AutoModelForCausalLM.from_pretrained(
    model_name, torch_dtype="float32", device_map="cpu"  # 强制CPU，彻底解决报错
)

# 输入
prompt = "你好！你是谁？"
inputs = tokenizer(prompt, return_tensors="pt")

# 生成
outputs = model.generate(**inputs, max_new_tokens=200, temperature=0.7, top_p=0.8)

# 输出
print(tokenizer.decode(outputs[0], skip_special_tokens=True))
