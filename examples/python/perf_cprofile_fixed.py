"""把 unique_users 里的 list 换成 set 之后再测一次。"""
import time

from perf_cprofile import load_records, unique_users


def unique_users_set(records):
    seen = set()  # 哈希查找平均 O(1)，整体从 O(n·k) 变成 O(n)
    out = []
    for r in records:
        u = r["user"]
        if u not in seen:
            seen.add(u)
            out.append(u)
    return out


records = load_records(50_000)
for fn in (unique_users, unique_users_set):
    t0 = time.perf_counter()
    res = fn(records)
    print(f"{fn.__name__:<18} {time.perf_counter() - t0:7.4f} s   结果数 {len(res)}")
