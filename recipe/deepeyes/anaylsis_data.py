

# for i in range(20):
#     data_path = f"{i}.jsonl"
#     with open(data_path, 'r') as f:
#         cnt = 0
#         for line in f:
#             data = json.loads(line)
#             score = data['score']
#             if score > 0.8:
#                 cnt += 1
#         print(cnt)
                
import json
import collections

# 定义分数区间（桶）
# [-1.0, -0.8, -0.6, -0.4, -0.2, 0.0, 0.2, 0.4, 0.6, 0.8, 1.0]
bins = [i/5 for i in range(-5, 6)]

def get_bin_label(score):
    if score >= 1.0: return "0.8 ~ 1.0"
    if score <= -1.0: return "-1.0 ~ -0.8"
    for i in range(len(bins)-1):
        if bins[i] <= score < bins[i+1]:
            return f"{bins[i]:.1f} ~ {bins[i+1]:.1f}"
    return "Others"

print(f"{'File':<10} | {'Score Range':<15} | {'Count':<10} | {'Percentage'}")
print("-" * 55)

for i in range(20):
    data_path = f"{i}.jsonl"
    try:
        with open(data_path, 'r') as f:
            stats = collections.Counter()
            total_lines = 0
            for line in f:
                data = json.loads(line)
                score = data['score']
                label = get_bin_label(score)
                stats[label] += 1
                total_lines += 1
            
            # 排序打印，从高分到低分
            sorted_labels = [f"{bins[j]:.1f} ~ {bins[j+1]:.1f}" for j in range(len(bins)-2, -1, -1)]
            
            print(f"--- File: {data_path} (Total: {total_lines}) ---")
            for label in sorted_labels:
                count = stats[label]
                percent = (count / total_lines * 100) if total_lines > 0 else 0
                # 只有当该区间有数据时才打印，或者全部打印以观察对比
                print(f"{label:>15} : {count:<10} ({percent:>5.1f}%)")
            print("\n")
            
    except FileNotFoundError:
        continue