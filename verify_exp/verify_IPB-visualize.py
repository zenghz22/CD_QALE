import av
import cv2
import numpy as np
import os

def extract_and_save_mvs(video_path, output_path, max_frames=150):
    """
    解析输入视频的运动矢量，将其绘制在画面上，并截断保存为新视频（适用于服务器环境）
    :param video_path: 输入视频路径
    :param output_path: 输出带 MVs 的视频路径
    :param max_frames: 截断帧数，仅处理前 N 帧
    """
    if not os.path.exists(video_path):
        print(f"错误: 找不到输入视频文件 {video_path}")
        return

    # 1. 打开视频容器
    container = av.open(video_path)
    video_stream = container.streams.video[0]

    # 命令底层 FFmpeg 导出运动矢量
    video_stream.codec_context.options['flags2'] = '+export_mvs'

    # 2. 动态获取原视频参数，配置离线视频写入器
    width = video_stream.width
    height = video_stream.height
    fps = float(video_stream.average_rate) if video_stream.average_rate else 30.0
    
    print(f"成功打开视频: {video_path}")
    print(f"视频分辨率: {width}x{height}, 帧率: {fps:.2f} fps")
    print(f"拦截设置: 仅处理前 {max_frames} 帧，结果将导出至 -> {output_path}")

    # 使用 MP4V 编码器（服务器兼容性最好）
    fourcc = cv2.VideoWriter_fourcc(*'mp4v')
    video_writer = cv2.VideoWriter(output_path, fourcc, fps, (width, height))

    frame_count = 0
    
    # 3. 逐帧流式解码处理
    for frame in container.decode(video_stream):
        frame_count += 1
        
        # 满足截断条件，提前退出
        if frame_count > max_frames:
            print(f"\n[提示] 已达到设定的前 {max_frames} 帧限制，正在收尾保存...")
            break
            
        # 转换当前帧为 OpenCV BGR 格式
        img = frame.to_ndarray(format='bgr24')
        
        # 4. 提取压缩域运动矢量 (MVs)
        mvs = None
        for sd in frame.side_data:
            if sd.type.name == 'MOTION_VECTORS':
                mvs = sd
                break

        # 5. 如果是 P/B 帧且有 MV，绘制绿色运动箭头
        if mvs is not None:
            mv_array = mvs.to_ndarray()
            for mv in mv_array:
                start_point = (int(mv['src_x']), int(mv['src_y']))
                end_point = (int(mv['dst_x']), int(mv['dst_y']))
                
                # 计算位移幅值，过滤噪音
                dx = mv['dst_x'] - mv['src_x']
                dy = mv['dst_y'] - mv['src_y']
                motion_magnitude = np.sqrt(dx**2 + dy**2)
                
                if motion_magnitude > 3:
                    cv2.arrowedLine(img, start_point, end_point, color=(0, 255, 0), thickness=1, tipLength=0.3)
            
            # 左上角打上标记
            cv2.putText(img, f"Frame {frame_count}: Inter Frame (P/B) with MVs", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 0), 2)
        else:
            # I 帧标记
            cv2.putText(img, f"Frame {frame_count}: Intra Frame (I-Frame)", (20, 40), 
                        cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 255), 2)

        # 6. 将渲染好的图片写入输出视频流中（不进行屏幕显示）
        video_writer.write(img)
        
        # 打印简要进度（避免刷屏）
        if frame_count % 10 == 0:
            print(f"进度: 已处理 {frame_count}/{max_frames} 帧...", end='\r')

    # 7. 释放所有资源
    video_writer.release()
    container.close()
    print(f"\n处理成功！请检查新视频文件: {os.path.abspath(output_path)}")

if __name__ == "__main__":
    # 配置参数
    INPUT_VIDEO = "/home/zenghanzhang/STC/data/mlvu_zhz/1_plotQA/4.mp4"         # 替换为你服务器上的原视频路径
    OUTPUT_VIDEO = "output_mvs.mp4"   # 导出的可视化视频路径
    N_FRAMES = 1200                   # 仅演示前 N 帧（例如 4 秒钟左右的视频）

    extract_and_save_mvs(INPUT_VIDEO, OUTPUT_VIDEO, max_frames=N_FRAMES)