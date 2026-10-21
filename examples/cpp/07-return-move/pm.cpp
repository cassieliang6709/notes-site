#include <string>
#include <utility>
std::string f() { std::string s = "x"; return std::move(s); }
int main() { return f().size(); }
