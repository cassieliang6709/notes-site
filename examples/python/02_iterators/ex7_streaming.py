NEXT = {"我们": "用", "用": "生成器", "生成器": "逐", "逐": "token", "token": "输出"}

def fake_model(tokens):
    # 用查表代替一次真实的前向计算，只为演示解码循环的形状
    return NEXT.get(tokens[-1], "<eos>")

def generate(prompt, max_new_tokens=10):
    tokens = [prompt]
    for _ in range(max_new_tokens):
        tok = fake_model(tokens)   # 每一步都依赖前面已生成的序列
        if tok == "<eos>":
            return
        tokens.append(tok)
        yield tok                  # 算出一个就交出一个，调用方不用等整句

print("我们", end="", flush=True)
for tok in generate("我们"):
    print(" |", tok, end="", flush=True)
print()
