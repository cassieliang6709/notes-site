"""给 py-spy 当靶子的长时间运行程序：故意让 slow_part 占大部分时间。"""
import time


def slow_part():
    total = 0
    for i in range(3_000_000):
        total += i % 7
    return total


def fast_part():
    return sum(range(300_000))


def main(seconds=8):
    end = time.time() + seconds
    while time.time() < end:
        slow_part()
        fast_part()


if __name__ == "__main__":
    main()
