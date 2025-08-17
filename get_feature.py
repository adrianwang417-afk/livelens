import os
import subprocess
import csv
import re
import numpy as np
import pandas as pd
import librosa
import cv2
import tensorflow as tf
import tensorflow_hub as hub
from pydub import AudioSegment
from deepface import DeepFace
from tqdm import tqdm
from skimage import measure
import json


class VideoMultimodalAnalyzer:
    def __init__(self):
        # 初始化MoveNet模型
        self.model = hub.load('https://tfhub.dev/google/movenet/singlepose/lightning/4')
        self.movenet = self.model.signatures['serving_default']

        # 定义关键点和连接
        self.KEYPOINTS_DICT = {
            0: 'nose', 1: 'left_eye', 2: 'right_eye', 3: 'left_ear', 4: 'right_ear',
            5: 'left_shoulder', 6: 'right_shoulder', 7: 'left_elbow', 8: 'right_elbow',
            9: 'left_wrist', 10: 'right_wrist', 11: 'left_hip', 12: 'right_hip',
            13: 'left_knee', 14: 'right_knee', 15: 'left_ankle', 16: 'right_ankle'
        }

        self.EDGES = {
            (0, 1): 'm', (0, 2): 'm', (1, 3): 'm', (2, 4): 'm', (0, 5): 'm', (0, 6): 'm',
            (5, 7): 'm', (7, 9): 'm', (6, 8): 'm', (8, 10): 'm', (5, 6): 'y', (5, 11): 'm',
            (6, 12): 'm', (11, 12): 'y', (11, 13): 'm', (13, 15): 'm', (12, 14): 'm', (14, 16): 'm'
        }

        # 音频分析参数
        self.sr = 44100  # 采样率
        self.hop_length = 512  # 帧移
        self.frame_length = 2048  # 帧长
        self.window = 'hann'  # 窗函数

    def angle_between_vectors(self, a, b, c):
        """计算三个关键点之间的角度"""
        a = np.array(a)
        b = np.array(b)
        c = np.array(c)
        ab = b - a
        bc = c - b
        dot_product = np.dot(ab, bc)
        norm_ab = np.linalg.norm(ab)
        norm_bc = np.linalg.norm(bc)
        cos_theta = dot_product / (norm_ab * norm_bc)
        cos_theta = np.clip(cos_theta, -1, 1)
        theta = np.arccos(cos_theta)
        return np.degrees(theta)

    def calculate_sharpness(self, frame):
        """计算图像清晰度（使用Laplacian方差）"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        laplacian = cv2.Laplacian(gray, cv2.CV_64F)
        return laplacian.var()

    def calculate_color_saturation(self, frame):
        """计算色彩饱和度"""
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        saturation = hsv[:, :, 1]
        return np.mean(saturation)

    def calculate_brightness(self, frame):
        """计算亮度"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.mean(gray)

    def calculate_contrast(self, frame):
        """计算对比度（标准差）"""
        gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
        return np.std(gray)

    def extract_video_quality_features(self, video_path, target_fps=5):
        """提取视频质量特征：帧率、清晰度、色彩饱和度等"""
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 计算采样间隔
        frame_interval = max(1, int(original_fps / target_fps))
        print(
            f"Extracting video quality features - Original FPS: {original_fps}, Sampling every {frame_interval} frames")

        quality_data = []
        frame_count = 0

        with tqdm(total=total_frames // frame_interval, desc="Processing video quality") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % frame_interval != 0:
                    continue

                try:
                    # 计算各种质量指标
                    sharpness = self.calculate_sharpness(frame)
                    saturation = self.calculate_color_saturation(frame)
                    brightness = self.calculate_brightness(frame)
                    contrast = self.calculate_contrast(frame)

                    # 计算时间戳
                    timestamp = frame_count / original_fps

                    quality_data.append({
                        'time': timestamp,
                        'actual_fps': original_fps,
                        'sharpness': sharpness,
                        'color_saturation': saturation,
                        'brightness': brightness,
                        'contrast': contrast,
                        'frame_width': frame.shape[1],
                        'frame_height': frame.shape[0]
                    })
                except Exception as e:
                    print(f"Error processing quality for frame {frame_count}: {e}")

                pbar.update(1)

        cap.release()
        return pd.DataFrame(quality_data)

    def extract_audio_features(self, audio_path):
        """提取音频特征：音高、语调、音域"""
        try:
            # 加载音频文件
            y, sr = librosa.load(audio_path, sr=self.sr)

            # 计算时间点 - 使用最长的特征作为基准长度
            n_frames = len(y) // self.hop_length + 1
            times = librosa.times_like(np.zeros(n_frames), sr=sr, hop_length=self.hop_length)

            # 提取基频（音高）
            f0, voiced_flag, voiced_probs = librosa.pyin(
                y, fmin=librosa.note_to_hz('C2'), fmax=librosa.note_to_hz('C7'),
                sr=sr, hop_length=self.hop_length, frame_length=self.frame_length)

            # 提取频谱质心（语调）
            spectral_centroid = librosa.feature.spectral_centroid(
                y=y, sr=sr, hop_length=self.hop_length, n_fft=self.frame_length)

            # 提取频谱带宽（音域）
            spectral_bandwidth = librosa.feature.spectral_bandwidth(
                y=y, sr=sr, hop_length=self.hop_length, n_fft=self.frame_length)

            # 提取音量（RMS能量）
            rms_energy = librosa.feature.rms(
                y=y, hop_length=self.hop_length, frame_length=self.frame_length)

            # 确保所有特征长度一致
            min_length = min(len(times),
                             len(f0) if f0 is not None else float('inf'),
                             len(spectral_centroid[0]),
                             len(spectral_bandwidth[0]),
                             len(rms_energy[0]))

            # 截取所有特征到相同长度
            times = times[:min_length]
            if f0 is not None:
                f0 = f0[:min_length]
                voiced_flag = voiced_flag[:min_length]
                voiced_probs = voiced_probs[:min_length]
            spectral_centroid = spectral_centroid[0][:min_length]
            spectral_bandwidth = spectral_bandwidth[0][:min_length]
            rms_energy = rms_energy[0][:min_length]

            # 创建特征DataFrame
            features = pd.DataFrame({
                'time': times,
                'pitch': f0 if f0 is not None else np.nan,
                'voiced': voiced_flag if voiced_flag is not None else False,
                'voiced_prob': voiced_probs if voiced_probs is not None else np.nan,
                'spectral_centroid': spectral_centroid,
                'spectral_bandwidth': spectral_bandwidth,
                'audio_rms_energy': rms_energy
            })

            return features

        except Exception as e:
            print(f"Error extracting audio features: {e}")
            return pd.DataFrame()

    def extract_emotion_features(self, video_path, target_fps=5):
        """提取表情特征，按目标FPS采样"""
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 计算采样间隔以达到目标FPS
        frame_interval = max(1, int(original_fps / target_fps))
        print(f"Original FPS: {original_fps}, Sampling every {frame_interval} frames for target {target_fps} FPS")

        emotion_data = []
        frame_count = 0

        with tqdm(total=total_frames // frame_interval, desc="Processing emotions") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % frame_interval != 0:
                    continue

                try:
                    # 分析表情
                    result = DeepFace.analyze(frame, actions=["emotion"], enforce_detection=False, silent=True)
                    dominant_emotion = result[0]['dominant_emotion']
                    emotion_scores = result[0]['emotion']

                    # 计算时间戳
                    timestamp = frame_count / original_fps

                    emotion_data.append({
                        'time': timestamp,
                        'dominant_emotion': dominant_emotion,
                        **emotion_scores
                    })
                except Exception as e:
                    print(f"Error processing frame {frame_count}: {e}")

                pbar.update(1)

        cap.release()
        return pd.DataFrame(emotion_data)

    def extract_pose_features(self, video_path, target_fps=5):
        """提取姿势特征，按目标FPS采样"""
        cap = cv2.VideoCapture(video_path)
        original_fps = cap.get(cv2.CAP_PROP_FPS)
        total_frames = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

        # 计算采样间隔以达到目标FPS
        frame_interval = max(1, int(original_fps / target_fps))
        print(f"Original FPS: {original_fps}, Sampling every {frame_interval} frames for target {target_fps} FPS")

        pose_data = []
        frame_count = 0

        with tqdm(total=total_frames // frame_interval, desc="Processing poses") as pbar:
            while True:
                ret, frame = cap.read()
                if not ret:
                    break

                frame_count += 1
                if frame_count % frame_interval != 0:
                    continue

                try:
                    # 预处理帧
                    input_image = cv2.resize(frame, (192, 192))
                    input_image = cv2.cvtColor(input_image, cv2.COLOR_BGR2RGB)
                    input_image = tf.cast(input_image, dtype=tf.int32)
                    input_image = tf.expand_dims(input_image, axis=0)

                    # 运行MoveNet模型
                    results = self.movenet(input_image)
                    keypoints = results['output_0'].numpy()[0][0]

                    # 计算关键角度
                    angle1 = self.angle_between_vectors(keypoints[5], keypoints[7], keypoints[9])  # 左臂角度
                    angle2 = self.angle_between_vectors(keypoints[6], keypoints[8], keypoints[10])  # 右臂角度
                    angle3 = self.angle_between_vectors(keypoints[11], keypoints[13], keypoints[15])  # 左腿角度
                    angle4 = self.angle_between_vectors(keypoints[12], keypoints[14], keypoints[16])  # 右腿角度

                    # 计算动作幅度指标
                    motion_intensity = np.mean([
                        angle1, angle2, angle3, angle4
                    ])

                    # 计算时间戳
                    timestamp = frame_count / original_fps

                    pose_data.append({
                        'time': timestamp,
                        'left_arm_angle': angle1,
                        'right_arm_angle': angle2,
                        'left_leg_angle': angle3,
                        'right_leg_angle': angle4,
                        'motion_intensity': motion_intensity
                    })
                except Exception as e:
                    print(f"Error processing frame {frame_count}: {e}")

                pbar.update(1)

        cap.release()
        return pd.DataFrame(pose_data)

    def split_video_to_segments(self, input_path, output_folder, segment_seconds=30):
        """将视频分割为指定秒数的片段（修改为30秒）"""
        os.makedirs(output_folder, exist_ok=True)

        # 获取视频时长
        cmd = ['ffprobe', '-v', 'error', '-show_entries',
               'format=duration', '-of', 'default=noprint_wrappers=1:nokey=1', input_path]
        try:
            result = subprocess.run(cmd, capture_output=True, text=True, check=True)
            duration = float(result.stdout.strip())
        except (subprocess.CalledProcessError, ValueError) as e:
            print(f"Error getting video duration: {e}")
            return [input_path]

        print(f"Video duration: {duration:.2f} seconds")

        # 如果视频不超过指定秒数，直接返回原路径
        if duration <= segment_seconds:
            return [input_path]

        # 生成分段视频
        segments = []
        base_name = os.path.splitext(os.path.basename(input_path))[0]
        segment_count = int(duration // segment_seconds) + (1 if duration % segment_seconds > 0 else 0)

        print(f"Splitting video into {segment_count} segments of {segment_seconds} seconds each")

        for i in range(segment_count):
            start_time = i * segment_seconds
            segment_duration = min(segment_seconds, duration - start_time)

            if segment_duration <= 0:
                break

            output_path = os.path.join(output_folder, f"{base_name}_segment_{i + 1:03d}.mp4")

            cmd = [
                'ffmpeg',
                '-i', input_path,
                '-ss', str(start_time),
                '-t', str(segment_duration),
                '-c:v', 'libx264',  # 使用x264编码确保兼容性
                '-c:a', 'aac',  # 使用aac音频编码
                '-y',
                output_path
            ]

            try:
                subprocess.run(cmd, check=True, capture_output=True)
                segments.append(output_path)
                print(f"Created segment {i + 1}/{segment_count}: {output_path}")
            except subprocess.CalledProcessError as e:
                print(f"Error creating segment {i + 1}: {e}")
                continue

        return segments

    def analyze_single_segment(self, video_path, segment_index, target_fps=5):
        """分析单个视频片段"""
        print(f"\n=== Analyzing Segment {segment_index} ===")

        try:
            # 1. 转换音频格式
            print("Converting to WAV...")
            audio_path = self.convert_video_to_wav(video_path, "temp_audio")
            if not audio_path or not os.path.exists(audio_path):
                print("Audio conversion failed")
                return None

            # 2. 提取所有特征
            print("Extracting audio features...")
            audio_features = self.extract_audio_features(audio_path)

            print("Extracting video quality features...")
            quality_features = self.extract_video_quality_features(video_path, target_fps)

            print("Extracting emotion features...")
            emotion_features = self.extract_emotion_features(video_path, target_fps)

            print("Extracting pose features...")
            pose_features = self.extract_pose_features(video_path, target_fps)

            # 3. 合并特征
            print("Merging features...")
            return self.merge_segment_features(
                audio_features, quality_features, emotion_features, pose_features, target_fps
            )

        except Exception as e:
            print(f"Error analyzing segment: {e}")
            return None
        finally:
            # 清理临时文件
            if 'audio_path' in locals() and audio_path and os.path.exists(audio_path):
                os.remove(audio_path)

    def merge_segment_features(self, audio_features, quality_features, emotion_features, pose_features, target_fps):
        """合并单个片段的所有特征"""
        if any(df.empty for df in [audio_features, quality_features, emotion_features, pose_features]):
            print("Some features are empty, skipping segment")
            return None

        # 设置时间对齐精度
        round_precision = 1 if target_fps >= 5 else 2

        # 为所有特征添加rounded时间戳
        for df in [audio_features, quality_features, emotion_features, pose_features]:
            df['time_rounded'] = df['time'].round(round_precision)

        # 逐步合并所有特征
        merged = audio_features.copy()

        # 合并质量特征
        merged = pd.merge(merged, quality_features, on='time_rounded', how='outer', suffixes=('', '_quality'))

        # 合并情感特征
        merged = pd.merge(merged, emotion_features, on='time_rounded', how='outer', suffixes=('', '_emotion'))

        # 合并姿势特征
        merged = pd.merge(merged, pose_features, on='time_rounded', how='outer', suffixes=('', '_pose'))

        # 处理重复的time列
        time_cols = [col for col in merged.columns if col.startswith('time') and col != 'time_rounded']
        if len(time_cols) > 1:
            # 使用第一个非空的time值
            merged['time'] = merged[time_cols].bfill(axis=1).iloc[:, 0]
            # 删除多余的time列
            merged = merged.drop(columns=[col for col in time_cols if col != 'time'])

        # 按时间排序并填充缺失值
        merged.sort_values('time_rounded', inplace=True)
        merged.ffill(inplace=True)
        merged.bfill(inplace=True)
        merged.reset_index(drop=True, inplace=True)

        return merged

    def process_video_segments(self, video_path, output_csv, target_fps=5, segment_seconds=30):
        """处理视频片段并合并结果（主要入口函数）"""
        temp_folder = "temp_segments"
        all_segment_features = []
        time_offset = 0.0

        try:
            # 1. 分割视频
            print(f"Splitting video into {segment_seconds}-second segments...")
            segments = self.split_video_to_segments(video_path, temp_folder, segment_seconds)

            if not segments:
                print("No segments created")
                return False

            print(f"Created {len(segments)} segments")

            # 2. 分析每个片段
            for i, segment_path in enumerate(segments):
                print(f"\nProcessing segment {i + 1}/{len(segments)}")

                segment_features = self.analyze_single_segment(segment_path, i + 1, target_fps)

                if segment_features is not None and not segment_features.empty:
                    # 添加片段信息和时间偏移
                    segment_features['segment_index'] = i + 1
                    segment_features['time_original'] = segment_features['time'].copy()
                    segment_features['time'] += time_offset
                    segment_features['time_rounded'] += time_offset

                    all_segment_features.append(segment_features)
                    print(f"Segment {i + 1} processed successfully: {len(segment_features)} frames")
                else:
                    print(f"Segment {i + 1} processing failed")

                # 更新时间偏移
                time_offset += segment_seconds

            # 3. 合并所有片段
            if all_segment_features:
                print(f"\nMerging {len(all_segment_features)} segments...")
                final_features = pd.concat(all_segment_features, ignore_index=True)

                # 最终排序和清理
                final_features.sort_values('time', inplace=True)
                final_features.reset_index(drop=True, inplace=True)

                # 保存结果
                final_features.to_csv(output_csv, index=False)

                # 打印统计信息
                print(f"\n=== Analysis Complete ===")
                print(f"Total segments processed: {len(all_segment_features)}")
                print(f"Total frames analyzed: {len(final_features)}")
                print(f"Total duration: {final_features['time'].max():.2f} seconds")
                print(f"Results saved to: {output_csv}")

                # 打印特征列信息
                print(f"\nFeatures extracted: {list(final_features.columns)}")

                return True
            else:
                print("No valid segments processed")
                return False

        finally:
            # 清理临时文件
            if os.path.exists(temp_folder):
                try:
                    for f in os.listdir(temp_folder):
                        file_path = os.path.join(temp_folder, f)
                        if os.path.exists(file_path):
                            os.remove(file_path)
                    os.rmdir(temp_folder)
                    print("Cleaned up temporary files")
                except Exception as e:
                    print(f"Warning: Could not clean up temporary files: {e}")

    def convert_video_to_wav(self, input_path, output_folder):
        """将视频转换为WAV音频"""
        os.makedirs(output_folder, exist_ok=True)
        file_name = os.path.splitext(os.path.basename(input_path))[0]
        output_path = os.path.join(output_folder, f"{file_name}.wav")

        try:
            cmd = [
                'ffmpeg',
                '-i', input_path,
                '-vn',  # 不包含视频
                '-acodec', 'pcm_s16le',
                '-ar', str(self.sr),
                '-ac', '2',
                '-y',
                output_path
            ]
            subprocess.run(cmd, check=True, capture_output=True)
            return output_path
        except subprocess.CalledProcessError as e:
            print(f"Error converting video to WAV: {e}")
            return None


if __name__ == "__main__":
    analyzer = VideoMultimodalAnalyzer()

    # 输入视频路径和输出CSV路径
    input_video = "C:/Users/whr19/Downloads/video/77389628226-新款上新-2025-06-05 17_19_29.flv"
    output_csv = "enhanced_video_features.csv"

    # 分析视频 - 使用新的流程（30秒片段）
    success = analyzer.process_video_segments(
        input_video,
        output_csv,
        target_fps=2,  # 目标采样帧率
        segment_seconds=30  # 30秒片段
    )

    if success:
        print(f" Analysis completed successfully!")
        print(f"Results saved to: {output_csv}")

        # 加载并显示结果摘要
        try:
            df = pd.read_csv(output_csv)
            print(f"Summary Statistics:")
            print(f"Total duration: {df['time'].max():.2f} seconds ({df['time'].max() / 60:.2f} minutes)")
            print(f"Total data points: {len(df)}")
            print(f"Segments processed: {df['segment_index'].max() if 'segment_index' in df.columns else 'N/A'}")
            print(f"Average FPS analyzed: {len(df) / df['time'].max():.2f}")

            # 显示特征统计
            numeric_cols = df.select_dtypes(include=[np.number]).columns
            print(f"   Numeric features: {len(numeric_cols)}")

        except Exception as e:
            print(f"Could not load results for summary: {e}")
    else:
        print(" Analysis failed.")