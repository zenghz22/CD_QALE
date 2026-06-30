import subprocess
import time
import os
import json
import threading
import psutil
import matplotlib.pyplot as plt

# ---- 实验核心配置 ----
VIDEO_PATH = "/home/zenghanzhang/STC/data/mlvu_zhz/1_plotQA/4.mp4"
NUM_RUNS = 5  # 每组实验重复跑5次取平均值

# ---- Matplotlib 中文显示兼容配置 ----
plt.rcParams['font.sans-serif'] = ['SimHei', 'Microsoft YaHei', 'SimSun', 'DejaVu Sans', 'Arial']
plt.rcParams['axes.unicode_minus'] = False

class PeakMemoryTracker:
    """高精度异步内存峰值钩取器"""
    def __init__(self, pid):
        self.pid = pid
        self.peak_rss = 0
        self.is_running = True
        self.thread = threading.Thread(target=self._profile)
        self.thread.start()

    def _profile(self):
        try:
            process = psutil.Process(self.pid)
            while self.is_running:
                try:
                    mem = process.memory_info().rss
                    # 循环累加可能衍生出来的 ffmpeg 子进程内存
                    for child in process.children(recursive=True):
                        mem += child.memory_info().rss
                    if mem > self.peak_rss:
                        self.peak_rss = mem
                except (psutil.NoSuchProcess, psutil.AccessDenied):
                    break
                time.sleep(0.005)  # 5ms 极高频采样，精准捕捉闪汛峰值
        except psutil.NoSuchProcess:
            pass

    def stop(self):
        self.is_running = False
        self.thread.join()
        return round(self.peak_rss / (1024 * 1024), 2)  # 转换为 MB


def run_benchmark_group(cmd, group_name):
    """运行单组实验，完美剥离并记录物理时间和内存峰值"""
    total_time_ms = 0
    peak_mem_list = []
    
    print(f"[进行中] 正在测试 {group_name}...")
    
    for i in range(NUM_RUNS):
        t_start = time.perf_counter()
        
        # 启动进程
        process = subprocess.Popen(cmd, shell=True, stdout=subprocess.DEVNULL, stderr=subprocess.PIPE, text=True)
        
        # 实时挂载内存追踪钩子
        tracker = PeakMemoryTracker(process.pid)
        
        # 等待进程结束
        process.communicate()
        t_end = time.perf_counter()
        
        # 卸载钩子并收集数据
        mem_peak = tracker.stop()
        latency_ms = (t_end - t_start) * 1000
        
        total_time_ms += latency_ms
        peak_mem_list.append(mem_peak)
        
    return {
        "latency_ms": round(total_time_ms / NUM_RUNS, 2),
        "memory_mb": round(max(peak_mem_list), 2)  # 取多次运行中的最大物理物理突发作为论文上限
    }


def generate_plots(results):
    """根据实验真实产生的数据，自动绘制并保存学术图表"""
    #categories = ['组A: CPU全量解码', '组B: GPU硬件解码', '组C: 纯编码流解析\n(我们的方案代理)']
    categories = ['A:CPU Full Decode', 'B:GPU Hardware Decode', 'C:Compressed Domain\n(Our Proxy)']
    colors = ['#E74C3C', '#E67E22', '#2ECC71']
    
    data_latency = [results["Group_A_CPU"]["latency_ms"], results["Group_B_GPU"]["latency_ms"], results["Group_C_Ours"]["latency_ms"]]
    data_memory = [results["Group_A_CPU"]["memory_mb"], results["Group_B_GPU"]["memory_mb"], results["Group_C_Ours"]["memory_mb"]]
    
    # -------------------------------------------------------------------------
    # 图 1：耗时对比柱状图
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    bars = ax.bar(categories, data_latency, color=colors, width=0.5, edgecolor='#2C3E50', linewidth=1.2)
    ax.set_ylabel('Average Execution Time (ms)', fontsize=11, fontweight='bold')
    ax.set_title('Frontend Video Processing Latency Comparison (Lower is Better)', fontsize=12, fontweight='bold', pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    # 在柱状图上方标注具体数值
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f} ms',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),  # 3点纵向偏移
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
    
    plt.tight_layout()
    plt.savefig('experiment_latency_contrast.png', bbox_inches='tight')
    plt.close()

    # -------------------------------------------------------------------------
    # 图 2：内存开销对比示意图
    # -------------------------------------------------------------------------
    fig, ax = plt.subplots(figsize=(7, 5), dpi=300)
    bars = ax.bar(categories, data_memory, color=colors, width=0.5, edgecolor='#2C3E50', linewidth=1.2)
    ax.set_ylabel('Peak Physical Memory Residency (MB / RSS)', fontsize=11, fontweight='bold')
    ax.set_title('System Buffer Memory Footprint Comparison (Lower is Better)', fontsize=12, fontweight='bold', pad=15)
    ax.grid(axis='y', linestyle='--', alpha=0.5)
    
    for bar in bars:
        height = bar.get_height()
        ax.annotate(f'{height:.1f} MB',
                    xy=(bar.get_x() + bar.get_width() / 2, height),
                    xytext=(0, 3),
                    textcoords="offset points",
                    ha='center', va='bottom', fontsize=10, fontweight='bold')
                    
    plt.tight_layout()
    plt.savefig('experiment_memory_contrast.png', bbox_inches='tight')
    plt.close()
    
    print("\n📊 [通知] 两张高清学术图表已成功绘制并保存至当前目录：")
    print("   - 耗时对比图: experiment_latency_contrast.png")
    print("   - 内存对比图: experiment_memory_contrast.png")


def main():
    if not os.path.exists(VIDEO_PATH):
        print(f"❌ 错误: 找不到目标视频，请确认路径: {VIDEO_PATH}")
        return

    print("=========================================================")
    print("        端侧流式视频处理架构：轻量化动机定量验证实验       ")
    print("=========================================================")
    print(f"测试视频: {VIDEO_PATH}")
    print(f"采样策略: 每组连续执行 {NUM_RUNS} 次开销取平均与峰值\n")

    raw_results = {}

    # 1. CPU 解码组命令
    cmd_cpu = f"ffmpeg -i {VIDEO_PATH} -f rawvideo -y /dev/null"
    raw_results["Group_A_CPU"] = run_benchmark_group(cmd_cpu, "组A (CPU全量像素解码)")

    # 2. GPU 解码组命令
    cmd_gpu = f"ffmpeg -hwaccel cuda -hwaccel_output_format cuda -i {VIDEO_PATH} -f rawvideo -y /dev/null"
    raw_results["Group_B_GPU"] = run_benchmark_group(cmd_gpu, "组B (GPU硬件加速解码)")

    # 3. 我们的压缩域解析组命令
    cmd_ours = f"ffmpeg -i {VIDEO_PATH} -c copy -f null -"
    raw_results["Group_C_Ours"] = run_benchmark_group(cmd_ours, "组C (我们的方案代理：纯编码流解析)")

    # 打印终端易读文本表格
    print("\n======================= 原始实验数据 =======================")
    print(f"{'评测实验组别':<22}{'平均延迟 (Latency)':<22}{'系统物理内存峰值 (Peak RSS)'}")
    print("-" * 75)
    print(f"{'组A: CPU全量解码':<20}{raw_results['Group_A_CPU']['latency_ms']:>12} ms{'':<10}{raw_results['Group_A_CPU']['memory_mb']:>14} MB")
    print(f"{'组B: GPU硬件解码':<20}{raw_results['Group_B_GPU']['latency_ms']:>12} ms{'':<10}{raw_results['Group_B_GPU']['memory_mb']:>14} MB")
    print(f"{'组C: 我们的纯编码流解析':<16}{raw_results['Group_C_Ours']['latency_ms']:>12} ms{'':<10}{raw_results['Group_C_Ours']['memory_mb']:>14} MB")
    print("-" * 75)

    # 自动化触发图表绘制
    generate_plots(raw_results)

if __name__ == "__main__":
    main()