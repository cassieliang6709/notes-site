import torch
from torch.utils.data import Dataset, DataLoader

class Squares(Dataset):
    def __len__(self):
        return 6
    def __getitem__(self, i):
        print(f"    读取样本 {i}")   # 打印出来才看得到何时真正读数据
        return torch.tensor([i, i * i])

loader = DataLoader(Squares(), batch_size=2, shuffle=False, num_workers=0)
print("建好 DataLoader，还没读任何样本")
it = iter(loader)
print("iter() 之后，还是没读")
print("第 1 个 batch:", next(it).tolist())
print("第 2 个 batch:", next(it).tolist())
for batch in it:           # 接着同一个迭代器往下走，只剩最后一批
    print("剩下的 batch:", batch.tolist())
