// v2：作者把参数改成 long。调用方源码 add(2, 3) 一个字都不用改就能重新编译，
// 但 mangled 名字变了，旧的可执行文件就找不到原来的符号
long add(long a, long b) { return a + b; }
