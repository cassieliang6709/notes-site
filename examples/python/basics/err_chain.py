def load(cfg):
    try:
        return cfg["rate"]
    except KeyError:
        # 处理异常时又出错，Python 会把两个异常都打印出来，原始的在上面
        raise ValueError("config 缺少 rate")

load({})
