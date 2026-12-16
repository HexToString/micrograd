#!/usr/bin/env python3
"""对两个文件排序后比较差异"""

import sys


def main():
    if len(sys.argv) == 3:
        file_a, file_b = sys.argv[1], sys.argv[2]
    elif len(sys.argv) == 1:
        file_a, file_b = "aaa.txt", "bbb.txt"
    else:
        print("用法: python3 compare_diff.py [<文件A> <文件B>]")
        sys.exit(1)

    with open(file_a) as f:
        lines_a = sorted(line.rstrip("\n") for line in f)
    with open(file_b) as f:
        lines_b = sorted(line.rstrip("\n") for line in f)

    set_a = set(lines_a)
    set_b = set(lines_b)

    only_in_a = []
    only_in_b = []
    changed = []

    # 找 a 有 b 没有 & 可能变化的行
    for line in sorted(set_a - set_b):
        # 尝试找前缀匹配的行（uuid 主体相同但后缀不同）
        prefix = line.rsplit("_", 2)[0] if "_" in line else line
        matches_in_b = [l for l in set_b - set_a if l.startswith(prefix)]
        if matches_in_b:
            for m in matches_in_b:
                changed.append((line, m))
        else:
            only_in_a.append(line)

    # 找 b 有 a 没有且未被归为 changed 的行
    changed_b = {m for _, m in changed}
    for line in sorted(set_b - set_a):
        if line not in changed_b:
            only_in_b.append(line)

    print(f"{'='*60}")
    print(f"aaa.txt 行数: {len(lines_a)}")
    print(f"bbb.txt 行数: {len(lines_b)}")
    print(f"{'='*60}\n")

    if only_in_a:
        count = len(only_in_a)
        print(f"--- aaa.txt 独有 ({count} 行) ---")
        for line in only_in_a[:10]:
            print(f"  < {line}")
        if count > 10:
            print(f"  ... 还有 {count - 10} 行未显示")

    if only_in_b:
        count = len(only_in_b)
        print(f"\n--- bbb.txt 独有 ({count} 行) ---")
        for line in only_in_b[:10]:
            print(f"  > {line}")
        if count > 10:
            print(f"  ... 还有 {count - 10} 行未显示")

    if changed:
        count = len(changed)
        print(f"\n--- 疑似替换变化 ({count} 处) ---")
        for old, new in changed[:10]:
            print(f"  - {old}")
            print(f"  + {new}")
        if count > 10:
            print(f"  ... 还有 {count - 10} 处未显示")

    if not only_in_a and not only_in_b and not changed:
        print("两个文件内容完全相同（排序后）。")


if __name__ == "__main__":
    main()