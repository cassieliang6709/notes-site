import sys, traceback

def c(): return 1 / 0
def b(): return c()
def a(): return b()

try:
    a()
except ZeroDivisionError:
    tb = sys.exc_info()[2]
    # 异常每往外穿过一层函数，就在 traceback 链表上多挂一个节点，打印时从外到内
    while tb is not None:
        print("frame:", tb.tb_frame.f_code.co_name, "line", tb.tb_lineno)
        tb = tb.tb_next
