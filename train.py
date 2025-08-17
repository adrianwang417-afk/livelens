import torch
import torch.nn as nn
import torch.nn.functional as F
import torch.optim as optim
from torch.utils.data import Dataset, DataLoader
import pandas as pd
import numpy as np
import json
import re
from sklearn.preprocessing import StandardScaler, RobustScaler
from sklearn.model_selection import train_test_split
import matplotlib.pyplot as plt
from tqdm import tqdm
import os
from scipy import stats
import librosa
import cv2
from collections import defaultdict


class HighlightDetector:
    """基于规则检测直播中的高光片段"""

    def __init__(self,
                 speed_threshold=1.5,  # 语速加快倍数阈值
                 motion_threshold=2.0,  # 动作幅度增加倍数阈值
                 emotion_threshold=1.8,  # 情感变化倍数阈值
                 sales_keywords_weight=3.0,  # 销售关键词权重
                 window_size=5):  # 滑动窗口大小(片段数)

        self.speed_threshold = speed_threshold
        self.motion_threshold = motion_threshold
        self.emotion_threshold = emotion_threshold
        self.sales_keywords_weight = sales_keywords_weight
        self.window_size = window_size

        # 销售关键词列表
        self.sales_keywords = [
            '限时', '优惠', '折扣', '便宜', '划算', '超值', '秒杀', '抢购',
            '买一送一', '包邮', '免费', '赠品', '礼品', '特价', '清仓',
            '最后', '仅限', '只有', '马上', '立即', '赶紧', '快速',
            '不要错过', '机会难得', '错过后悔', '买到赚到'
        ]

    def detect_speech_speed_change(self, features_df):
        """检测语速的变化情况"""
        if 'spectral_centroid' not in features_df.columns:
            return np.zeros(len(features_df))

        # 使用频谱质心和RMS能量的变化率近似语速
        spectral_change = features_df['spectral_centroid'].rolling(
            window=self.window_size, center=True
        ).std().fillna(0)

        if 'audio_rms_energy' in features_df.columns:
            energy_change = features_df['audio_rms_energy'].rolling(
                window=self.window_size, center=True
            ).std().fillna(0)
            speech_activity = spectral_change * 0.7 + energy_change * 0.3
        else:
            speech_activity = spectral_change

        # 标准化并检测异常高值
        baseline = speech_activity.rolling(window=20, center=True).median().fillna(speech_activity.median())
        speed_ratio = speech_activity / (baseline + 1e-8)

        return (speed_ratio > self.speed_threshold).astype(float)

    def detect_motion_change(self, features_df):
        """检测动作幅度变化"""
        motion_cols = [col for col in features_df.columns if 'angle' in col or 'motion_intensity' in col]

        if not motion_cols:
            return np.zeros(len(features_df))

        # 计算动作变化幅度
        motion_changes = []
        for col in motion_cols:
            if col in features_df.columns:
                # 计算滑动窗口内的标准差
                motion_std = features_df[col].rolling(
                    window=self.window_size, center=True
                ).std().fillna(0)
                motion_changes.append(motion_std)

        if not motion_changes:
            return np.zeros(len(features_df))

        total_motion_change = np.mean(motion_changes, axis=0)

        baseline = pd.Series(total_motion_change).rolling(window=20, center=True).median().fillna(
            pd.Series(total_motion_change).median()
        )
        motion_ratio = total_motion_change / (baseline + 1e-8)

        return (motion_ratio > self.motion_threshold).astype(float)

    def detect_emotion_change(self, features_df):
        """检测情感变化"""
        emotion_cols = ['happy', 'angry', 'surprise', 'fear', 'sad', 'disgust', 'neutral']
        available_emotion_cols = [col for col in emotion_cols if col in features_df.columns]

        if not available_emotion_cols:
            return np.zeros(len(features_df))

        # 计算情感强度变化
        emotion_intensity_changes = []

        for col in available_emotion_cols:
            # 计算情感强度的变化率
            emotion_change = features_df[col].rolling(
                window=self.window_size, center=True
            ).std().fillna(0)

            # 对正面情感(happy, surprise)给更高权重
            if col in ['happy', 'surprise']:
                emotion_change *= 1.5

            emotion_intensity_changes.append(emotion_change)

        # 综合情感变化指标
        total_emotion_change = np.mean(emotion_intensity_changes, axis=0)

        # 计算相对变化
        baseline = pd.Series(total_emotion_change).rolling(window=20, center=True).median().fillna(
            pd.Series(total_emotion_change).median()
        )
        emotion_ratio = total_emotion_change / (baseline + 1e-8)

        return (emotion_ratio > self.emotion_threshold).astype(float)

    def detect_sales_keywords(self, text_content=None, features_df=None):
        """检测销售关键词"""
        if text_content is None:
            # 如果没有文本，可以基于音频特征推断
            # 这里使用音频能量峰值作为替代指标
            if 'audio_rms_energy' in features_df.columns:
                energy = features_df['audio_rms_energy']
                energy_peaks = energy > (energy.rolling(window=10).mean() + 1.5 * energy.rolling(window=10).std())
                return energy_peaks.astype(float) * 0.5  # 降低权重因为不是直接文本检测
            else:
                return np.zeros(len(features_df))

        # 如果有文本内容
        keyword_scores = []
        for text in text_content:
            score = sum(1 for keyword in self.sales_keywords if keyword in text)
            keyword_scores.append(score)

        return np.array(keyword_scores) * self.sales_keywords_weight

    def detect_highlights(self, features_df, text_content=None):
        """综合检测高光时刻"""
        print("Detecting highlights...")

        # 各项指标检测
        speed_changes = self.detect_speech_speed_change(features_df)
        motion_changes = self.detect_motion_change(features_df)
        emotion_changes = self.detect_emotion_change(features_df)
        sales_keywords = self.detect_sales_keywords(text_content, features_df)

        print(f"Speed changes detected: {np.sum(speed_changes)} segments")
        print(f"Motion changes detected: {np.sum(motion_changes)} segments")
        print(f"Emotion changes detected: {np.sum(emotion_changes)} segments")
        print(f"Sales keywords detected: {np.sum(sales_keywords > 0)} segments")

        # 综合各个因素看他是不是高光
        highlight_scores = (
                speed_changes * 0.25 +
                motion_changes * 0.25 +
                emotion_changes * 0.25 +
                (sales_keywords > 0) * 0.25
        )


        length = len(features_df)
        position_weights = np.ones(length)

        # 开头10%权重增加
        start_boost = int(length * 0.1)
        position_weights[:start_boost] *= 1.3

        # 结尾20%权重显著增加
        end_boost = int(length * 0.2)
        position_weights[-end_boost:] *= 1.8

        highlight_scores *= position_weights
        highlight_threshold = np.percentile(highlight_scores, 85)  # 取前15%作为高光
        is_highlight = highlight_scores > highlight_threshold

        print(
            f"Total highlight segments: {np.sum(is_highlight)} / {length} ({100 * np.sum(is_highlight) / length:.1f}%)")

        return is_highlight, highlight_scores


class LiveStreamingDataset(Dataset):
    """直播数据集"""

    def __init__(self, json_file, target_dim=512, max_segments=200):
        self.target_dim = target_dim
        self.max_segments = max_segments

        # 加载JSON数据
        with open(json_file, 'r', encoding='utf-8') as f:
            self.data = json.load(f)

        print(f"Loaded {len(self.data)} videos from {json_file}")

        # 初始化组件
        self.highlight_detector = HighlightDetector()
        self.scaler = StandardScaler()
        self.feature_columns = None

        # 预处理所有视频
        self.processed_data = []
        self._preprocess_all_videos()

    def _preprocess_all_videos(self):
        """预处理视频数据"""
        print("Preprocessing all videos...")

        all_features = []  # 用于拟合scaler

        for i, item in enumerate(tqdm(self.data, desc="Processing videos")):
            try:
                video_path = item['video_path']
                sales = item['sales']

                # 这里假设特征已经提取并保存为CSV
                csv_path = video_path.replace('.flv', '_features.csv').replace('.mp4', '_features.csv')

                if not os.path.exists(csv_path):
                    print(f"Warning: Feature file not found: {csv_path}")
                    continue

                # 加载特征
                features_df = pd.read_csv(csv_path)

                if self.feature_columns is None:
                    # 第一次确定特征列
                    numeric_cols = features_df.select_dtypes(include=[np.number]).columns.tolist()
                    exclude_cols = ['time', 'time_rounded', 'time_original', 'segment_index']
                    self.feature_columns = [col for col in numeric_cols if col not in exclude_cols]
                    print(f"Using {len(self.feature_columns)} features: {self.feature_columns}")

                # 填充缺失值
                for col in self.feature_columns:
                    if col in features_df.columns:
                        features_df[col] = features_df[col].fillna(features_df[col].median())

                # 收集特征用于标准化
                feature_matrix = features_df[self.feature_columns].values
                all_features.append(feature_matrix)

                self.processed_data.append({
                    'features_df': features_df,
                    'sales': sales,
                    'video_id': i
                })

            except Exception as e:
                print(f"Error processing video {i}: {e}")
                continue

        # 拟合标准化器
        if all_features:
            combined_features = np.vstack(all_features)
            self.scaler.fit(combined_features)
            print(f"Fitted scaler on {combined_features.shape[0]} samples with {combined_features.shape[1]} features")

    def _extract_video_representation(self, features_df):
        """提取单个视频的表示向量"""
        feature_matrix = features_df[self.feature_columns].fillna(0).values
        normalized_features = self.scaler.transform(feature_matrix)

        # 检测高光时刻
        is_highlight, highlight_scores = self.highlight_detector.detect_highlights(features_df)

        highlight_features = normalized_features[is_highlight]
        normal_features = normalized_features[~is_highlight]

        if len(highlight_features) > 0:
            # 如果高光片段太多，选择得分最高的前20%
            if len(highlight_features) > self.max_segments // 2:
                highlight_indices = np.where(is_highlight)[0]
                top_scores_idx = np.argsort(highlight_scores[highlight_indices])[-self.max_segments // 2:]
                highlight_features = highlight_features[top_scores_idx]


            if len(highlight_features) <= 50:
                highlight_repr = highlight_features  # 保留所有高光片段
            else:
                from sklearn.cluster import KMeans
                kmeans = KMeans(n_clusters=50, random_state=42)
                cluster_labels = kmeans.fit_predict(highlight_features)
                highlight_repr = []
                for i in range(50):
                    cluster_mask = cluster_labels == i
                    if np.sum(cluster_mask) > 0:
                        cluster_center = kmeans.cluster_centers_[i]
                        cluster_features = highlight_features[cluster_mask]
                        distances = np.linalg.norm(cluster_features - cluster_center, axis=1)
                        closest_idx = np.argmin(distances)
                        highlight_repr.append(cluster_features[closest_idx])
                highlight_repr = np.array(highlight_repr)
        else:
            highlight_repr = np.array([]).reshape(0, len(self.feature_columns))

        if len(normal_features) > 0:
            pool_size = 10
            pooled_normal = []
            for i in range(0, len(normal_features), pool_size):
                pool_group = normal_features[i:i + pool_size]
                pooled_normal.append(np.mean(pool_group, axis=0))
            normal_repr = np.array(pooled_normal)
        else:
            normal_repr = np.array([]).reshape(0, len(self.feature_columns))

        # 合并高光和普通特征
        if len(highlight_repr) > 0 and len(normal_repr) > 0:
            combined_features = np.vstack([highlight_repr, normal_repr])
        elif len(highlight_repr) > 0:
            combined_features = highlight_repr
        elif len(normal_repr) > 0:
            combined_features = normal_repr
        else:
            combined_features = np.mean(normalized_features, axis=0, keepdims=True)
        if len(combined_features) > self.max_segments:
            combined_features = combined_features[:self.max_segments]

        flattened = combined_features.flatten()

        if len(flattened) > self.target_dim:
            indices = np.linspace(0, len(flattened) - 1, self.target_dim)
            video_repr = np.interp(indices, np.arange(len(flattened)), flattened)
        elif len(flattened) < self.target_dim:
            video_repr = np.zeros(self.target_dim)
            video_repr[:len(flattened)] = flattened
        else:
            video_repr = flattened

        return video_repr, len(highlight_features), len(normal_features)

    def __len__(self):
        return len(self.processed_data)

    def __getitem__(self, idx):
        item = self.processed_data[idx]

        # 提取视频表示
        video_repr, n_highlights, n_normal = self._extract_video_representation(item['features_df'])

        return {
            'video_representation': torch.FloatTensor(video_repr),
            'sales': torch.FloatTensor([item['sales']]),
            'n_highlights': n_highlights,
            'n_normal': n_normal,
            'video_id': item['video_id']
        }


class SalesPredictionModel(nn.Module):
    """销量预测模型"""

    def __init__(self, input_dim=512, hidden_dims=[256, 128, 64], dropout=0.3):
        super(SalesPredictionModel, self).__init__()

        layers = []
        prev_dim = input_dim

        for hidden_dim in hidden_dims:
            layers.extend([
                nn.Linear(prev_dim, hidden_dim),
                nn.BatchNorm1d(hidden_dim),
                nn.ReLU(),
                nn.Dropout(dropout)
            ])
            prev_dim = hidden_dim

        # 最终输出层
        layers.append(nn.Linear(prev_dim, 1))

        self.network = nn.Sequential(*layers)

        # 初始化权重
        self.apply(self._init_weights)

    def _init_weights(self, module):
        if isinstance(module, nn.Linear):
            torch.nn.init.xavier_uniform_(module.weight)
            if module.bias is not None:
                torch.nn.init.zeros_(module.bias)

    def forward(self, x):
        return self.network(x)


class SalesPredictor:
    """销量预测器主类"""

    def __init__(self, model, device='cuda' if torch.cuda.is_available() else 'cpu'):
        self.model = model.to(device)
        self.device = device
        self.history = {'train_loss': [], 'val_loss': [], 'train_mae': [], 'val_mae': []}

    def train(self, train_loader, val_loader, num_epochs=100, lr=1e-3):
        """训练模型"""
        optimizer = optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)
        scheduler = optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode='min', patience=10, factor=0.5)
        criterion = nn.SmoothL1Loss()  # 对异常值更鲁棒

        best_val_loss = float('inf')
        patience_counter = 0
        max_patience = 20

        for epoch in range(num_epochs):
            self.model.train()
            train_loss = 0
            train_mae = 0

            for batch in tqdm(train_loader, desc=f'Epoch {epoch + 1}/{num_epochs}'):
                video_repr = batch['video_representation'].to(self.device)
                sales = batch['sales'].to(self.device)

                optimizer.zero_grad()
                predictions = self.model(video_repr)
                loss = criterion(predictions, sales)
                loss.backward()

                torch.nn.utils.clip_grad_norm_(self.model.parameters(), max_norm=1.0)
                optimizer.step()

                train_loss += loss.item()
                train_mae += F.l1_loss(predictions, sales).item()

            # 验证阶段
            self.model.eval()
            val_loss = 0
            val_mae = 0

            with torch.no_grad():
                for batch in val_loader:
                    video_repr = batch['video_representation'].to(self.device)
                    sales = batch['sales'].to(self.device)

                    predictions = self.model(video_repr)
                    loss = criterion(predictions, sales)

                    val_loss += loss.item()
                    val_mae += F.l1_loss(predictions, sales).item()

            # 计算平均损失
            train_loss /= len(train_loader)
            val_loss /= len(val_loader)
            train_mae /= len(train_loader)
            val_mae /= len(val_loader)

            # 记录历史
            self.history['train_loss'].append(train_loss)
            self.history['val_loss'].append(val_loss)
            self.history['train_mae'].append(train_mae)
            self.history['val_mae'].append(val_mae)

            print(f'Epoch {epoch + 1}: Train Loss={train_loss:.4f}, Val Loss={val_loss:.4f}, '
                  f'Train MAE={train_mae:.4f}, Val MAE={val_mae:.4f}')

            # 学习率调整
            scheduler.step(val_loss)

            # 早停检查
            if val_loss < best_val_loss:
                best_val_loss = val_loss
                patience_counter = 0
                torch.save(self.model.state_dict(), 'best_sales_model.pth')
            else:
                patience_counter += 1
                if patience_counter >= max_patience:
                    print(f'Early stopping at epoch {epoch + 1}')
                    break

    def predict(self, dataloader):
        self.model.eval()
        predictions = []
        actuals = []

        with torch.no_grad():
            for batch in tqdm(dataloader, desc='Predicting'):
                video_repr = batch['video_representation'].to(self.device)
                sales = batch['sales'].to(self.device)

                pred = self.model(video_repr)

                predictions.extend(pred.cpu().numpy().flatten())
                actuals.extend(sales.cpu().numpy().flatten())

        return np.array(predictions), np.array(actuals)

    def analyze_highlights(self, dataset):
        """分析高光时刻的效果"""
        highlight_stats = []
        for i in range(len(dataset)):
            item = dataset[i]
            highlight_stats.append({
                'video_id': item['video_id'],
                'n_highlights': item['n_highlights'],
                'n_normal': item['n_normal'],
                'highlight_ratio': item['n_highlights'] / (item['n_highlights'] + item['n_normal'] + 1e-8),
                'sales': item['sales'].item()
            })

        stats_df = pd.DataFrame(highlight_stats)
        print("Highlight Analysis:")
        print(f"Average highlight segments per video: {stats_df['n_highlights'].mean():.2f}")
        print(f"Average normal segments per video: {stats_df['n_normal'].mean():.2f}")
        print(f"Average highlight ratio: {stats_df['highlight_ratio'].mean():.3f}")

        # 分析高光比例和销量的关系
        correlation = stats_df['highlight_ratio'].corr(stats_df['sales'])
        print(f"Correlation between highlight ratio and sales: {correlation:.3f}")

        return stats_df


def create_sample_json_dataset():
    np.random.seed(42)

    sample_data = []
    for i in range(100):
        # 模拟不同的销量水平
        base_sales = np.random.lognormal(mean=6, sigma=1)  # 对数正态分布模拟销量
        sample_data.append({
            "video_path": f"sample_videos/live_stream_{i:03d}.flv",
            "sales": float(base_sales)
        })

    # 保存为JSON
    with open('sample_livestream_dataset.json', 'w', encoding='utf-8') as f:
        json.dump(sample_data, f, ensure_ascii=False, indent=2)

    print("Created sample dataset with 100 videos")
    return sample_data


# 使用示例
if __name__ == "__main__":
    print("=== Creating Sample Dataset ===")
    sample_data = create_sample_json_dataset()

    # 在实际使用中，需要先运行get_feature为每个视频生成特征CSV文件
    print("\nNote: You need to run VideoMultimodalAnalyzer first to generate feature CSV files")
    print("Expected file pattern: video_path.replace('.flv', '_features.csv')")


    try:
        dataset = LiveStreamingDataset(
            'sample_livestream_dataset.json',
            target_dim=512,
            max_segments=200
        )


        train_size = int(0.8 * len(dataset))
        val_size = len(dataset) - train_size
        train_dataset, val_dataset = torch.utils.data.random_split(dataset, [train_size, val_size])


        train_loader = DataLoader(train_dataset, batch_size=8, shuffle=True)
        val_loader = DataLoader(val_dataset, batch_size=8, shuffle=False)


        model = SalesPredictionModel(
            input_dim=512,
            hidden_dims=[256, 128, 64],
            dropout=0.3
        )

        print(f"Model parameters: {sum(p.numel() for p in model.parameters()):,}")

        # 训练模型
        predictor = SalesPredictor(model)
        print("\n=== Starting Training ===")
        predictor.train(train_loader, val_loader, num_epochs=50, lr=1e-3)

        # 分析高光时刻效果
        print("\n=== Analyzing Highlights ===")
        highlight_analysis = predictor.analyze_highlights(dataset)

        #预测和评估
        print("\n=== Evaluating Model ===")
        predictions, actuals = predictor.predict(val_loader)

        from sklearn.metrics import mean_absolute_error, r2_score

        mae = mean_absolute_error(actuals, predictions)
        r2 = r2_score(actuals, predictions)

        print(f"Validation MAE: {mae:.2f}")
        print(f"Validation R²: {r2:.3f}")

    except Exception as e:
        print(f"Demo failed (expected without real feature files): {e}")
