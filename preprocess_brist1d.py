import pandas as pd
import numpy as np
from sklearn.preprocessing import RobustScaler, LabelEncoder
from sklearn.model_selection import train_test_split
from typing import Tuple, Dict, Optional, List
import warnings
import pickle
import os
import re
from datetime import datetime, time as dt_time
from collections import defaultdict
warnings.filterwarnings('ignore')


class DataValidator:
    """数据质量验证器"""

    @staticmethod
    def validate_dataframe(df: pd.DataFrame, stage: str = "") -> Dict:
        """完整数据验证"""
        report = {
            'stage': stage,
            'shape': df.shape,
            'columns': len(df.columns),
            'missing': {},
            'dtypes': {},
            'ranges': {},
            'issues': []
        }

        # 检查缺失
        for col in df.columns:
            null_count = df[col].isnull().sum()
            if null_count > 0:
                report['missing'][col] = {
                    'count': int(null_count),
                    'percent': float(null_count / len(df) * 100)
                }

        # 检查数据类型
        for dtype, cols in df.dtypes.groupby(df.dtypes).groups.items():
            report['dtypes'][str(dtype)] = len(cols)

        # 检查数值范围
        numeric_cols = df.select_dtypes(include=[np.number]).columns
        for col in numeric_cols:
            if col not in ['id', 'p_num']:
                try:
                    report['ranges'][col] = {
                        'min': float(df[col].min()),
                        'max': float(df[col].max()),
                        'mean': float(df[col].mean()),
                        'std': float(df[col].std())
                    }

                    # 检查异常
                    if np.isinf(df[col]).any():
                        report['issues'].append(f"{col}: 包含Inf值")
                    if df[col].std() == 0:
                        report['issues'].append(f"{col}: 零方差")
                except:
                    pass

        return report

    @staticmethod
    def print_report(report: Dict):
        """打印验证报告"""
        print(f"\n{'='*60}")
        print(f"数据验证报告 - {report['stage']}")
        print(f"{'='*60}")
        print(f"形状: {report['shape']}")
        print(f"列数: {report['columns']}")

        if report['missing']:
            print(f"\n缺失值 ({len(report['missing'])} 列):")
            for col, info in list(report['missing'].items())[:5]:
                print(f"  {col}: {info['count']} ({info['percent']:.2f}%)")
            if len(report['missing']) > 5:
                print(f"  ... 还有 {len(report['missing'])-5} 列")

        print(f"\n数据类型:")
        for dtype, count in report['dtypes'].items():
            print(f"  {dtype}: {count} 列")

        if report['issues']:
            print(f"\n⚠️ 问题 ({len(report['issues'])}):")
            for issue in report['issues'][:10]:
                print(f"  - {issue}")
        else:
            print(f"\n✅ 无数据质量问题")

        print(f"{'='*60}\n")


class TimeParser:
    """健壮的时间解析器"""

    # 支持的时间格式
    TIME_FORMATS = [
        '%H:%M:%S',
        '%H:%M',
        '%I:%M:%S %p',
        '%I:%M %p',
        '%Y-%m-%d %H:%M:%S',
        '%Y-%m-%d %H:%M',
    ]

    @staticmethod
    def parse_time_robust(time_str: str) -> Optional[dt_time]:
        """尝试多种格式解析时间"""
        if pd.isna(time_str) or time_str == '':
            return None

        time_str = str(time_str).strip()

        # 尝试所有格式
        for fmt in TimeParser.TIME_FORMATS:
            try:
                dt = datetime.strptime(time_str, fmt)
                return dt.time()
            except:
                continue

        # 尝试直接解析
        try:
            dt = pd.to_datetime(time_str, errors='coerce')
            if pd.notna(dt):
                return dt.time()
        except:
            pass

        return None

    @staticmethod
    def parse_column(series: pd.Series) -> Tuple[pd.Series, bool]:
        """解析整列时间"""
        parsed = series.apply(TimeParser.parse_time_robust)
        success_rate = parsed.notna().sum() / len(series)

        if success_rate > 0.5:
            hours = parsed.apply(lambda t: t.hour if pd.notna(t) else None)
            minutes = parsed.apply(lambda t: t.minute if pd.notna(t) else None)
            return hours, minutes, True
        else:
            return None, None, False


class ColumnParser:
    """健壮的列名解析器"""

    @staticmethod
    def extract_time_offset(col_name: str, prefix: str) -> int:
        """
        提取时间偏移（分钟）

        支持格式：
        - bg-5:00 -> 300
        - bg-300 -> 300
        - bg-5h -> 300
        - bg_5_00 -> 300
        """
        time_part = col_name[len(prefix):]

        # 方法1: H:MM 或 HH:MM
        match = re.match(r'^(\d+):(\d+)', time_part)
        if match:
            h, m = int(match.group(1)), int(match.group(2))
            return h * 60 + m

        # 方法2: 纯数字（分钟）
        match = re.match(r'^(\d+)$', time_part)
        if match:
            return int(match.group(1))

        # 方法3: Xh 或 Xm
        match = re.match(r'^(\d+)h', time_part)
        if match:
            return int(match.group(1)) * 60
        match = re.match(r'^(\d+)m', time_part)
        if match:
            return int(match.group(1))

        # 方法4: X_YY (下划线分隔)
        match = re.match(r'^(\d+)_(\d+)', time_part)
        if match:
            h, m = int(match.group(1)), int(match.group(2))
            return h * 60 + m

        # 方法5: 提取所有数字
        numbers = re.findall(r'\d+', time_part)
        if len(numbers) >= 2:
            return int(numbers[0]) * 60 + int(numbers[1])
        elif len(numbers) == 1:
            return int(numbers[0])

        # 默认
        return 0

    @staticmethod
    def sort_time_columns(df: pd.DataFrame, prefix: str) -> List[str]:
        """按时间偏移排序列"""
        cols = [c for c in df.columns if c.startswith(prefix)]
        if not cols:
            return []

        # 提取偏移并排序
        col_offsets = [(c, ColumnParser.extract_time_offset(c, prefix)) for c in cols]
        sorted_cols = [c for c, _ in sorted(col_offsets, key=lambda x: x[1], reverse=True)]

        return sorted_cols


class BrisT1DPreprocessorComplete:
    """完整版BrisT1D数据预处理器"""

    def __init__(self, activities_path: str, verbose: bool = True):
        self.verbose = verbose
        self.validator = DataValidator()

        # 加载活动类型
        with open(activities_path, 'r') as f:
            activities = [line.strip() for line in f.readlines()]

        self.activity_encoder = LabelEncoder()
        self.activity_encoder.fit(activities + ['unknown', 'missing'])

        # Scaler存储
        self.global_scaler = None
        self.patient_scalers = {}

        # 阈值
        self.insulin_threshold = None
        self.carbs_threshold = None

        # 特征名称（保存用于推理）
        self.feature_names = None

        if self.verbose:
            print("✓ 预处理器初始化完成")
            print(f"  活动类型: {len(activities)}")

    def load_data(self, filepath: str) -> pd.DataFrame:
        """加载并验证数据"""
        if self.verbose:
            print(f"\n加载数据: {filepath}")

        df = pd.read_csv(filepath)

        if self.verbose:
            report = self.validator.validate_dataframe(df, "加载后")
            self.validator.print_report(report)

        return df

    def sort_by_patient_time(self, df: pd.DataFrame) -> pd.DataFrame:
        """使用真实datetime排序"""
        if self.verbose:
            print("\n排序数据...")

        df = df.copy()

        if 'time' in df.columns:
            # 尝试解析为datetime
            df['_sort_time'] = pd.to_datetime(df['time'], errors='coerce')

            # 如果全部失败，尝试添加日期前缀
            if df['_sort_time'].isnull().all():
                df['_sort_time'] = pd.to_datetime('2000-01-01 ' + df['time'].astype(str),
                                                  errors='coerce')

            # 排序
            if df['_sort_time'].notna().sum() > len(df) * 0.5:
                df = df.sort_values(['p_num', '_sort_time']).reset_index(drop=True)
                if self.verbose:
                    print(f"  ✓ 按datetime排序")
            else:
                if 'id' in df.columns:
                    df = df.sort_values(['p_num', 'id']).reset_index(drop=True)
                    if self.verbose:
                        print(f"  ⚠️ 使用id排序")
                else:
                    df = df.sort_values('p_num').reset_index(drop=True)
        elif 'id' in df.columns:
            df = df.sort_values(['p_num', 'id']).reset_index(drop=True)
        else:
            df = df.sort_values('p_num').reset_index(drop=True)

        return df

    def parse_time_column(self, df: pd.DataFrame) -> pd.DataFrame:
        """健壮的时间解析"""
        if self.verbose:
            print("\n解析时间...")

        df = df.copy()
        df['_time_is_real'] = False

        if 'time' in df.columns:
            hours, minutes, success = TimeParser.parse_column(df['time'])

            if success:
                df['hour'] = hours
                df['minute'] = minutes
                df['_time_is_real'] = True
                if self.verbose:
                    print(f"  ✓ 时间解析成功")
            else:
                # 回退到估计
                df['minute_idx'] = df.groupby('p_num').cumcount() * 5
                df['hour'] = (df['minute_idx'] // 60) % 24
                df['minute'] = df['minute_idx'] % 60
                df['_time_is_real'] = False
                if self.verbose:
                    print(f"  ⚠️ 使用估计时间")
        else:
            df['minute_idx'] = df.groupby('p_num').cumcount() * 5
            df['hour'] = (df['minute_idx'] // 60) % 24
            df['minute'] = df['minute_idx'] % 60
            df['_time_is_real'] = False

        return df

    def handle_missing_values(self, df: pd.DataFrame) -> pd.DataFrame:
        """智能缺失值处理"""
        if self.verbose:
            print("\n处理缺失值...")

        df = df.copy()

        # 获取列
        bg_cols = ColumnParser.sort_time_columns(df, 'bg-')
        insulin_cols = ColumnParser.sort_time_columns(df, 'insulin-')
        carbs_cols = ColumnParser.sort_time_columns(df, 'carbs-')
        hr_cols = ColumnParser.sort_time_columns(df, 'hr-')
        steps_cols = ColumnParser.sort_time_columns(df, 'steps-')
        cals_cols = ColumnParser.sort_time_columns(df, 'cals-')

        # 缺失掩码
        if bg_cols:
            df['bg_missing_mask'] = df[bg_cols].isnull().any(axis=1).astype(int)
            df['bg_missing_ratio'] = df[bg_cols].isnull().sum(axis=1) / len(bg_cols)

        if hr_cols:
            df['hr_missing_mask'] = df[hr_cols].isnull().any(axis=1).astype(int)

        # 血糖：组内前向填充 + 均值
        for col in bg_cols:
            if col in df.columns:
                df[col] = df.groupby('p_num')[col].ffill()
                df[col] = df.groupby('p_num')[col].transform(lambda x: x.fillna(x.mean()))
                df[col] = df[col].fillna(df[col].mean())

        # 胰岛素/碳水：0
        for col in insulin_cols + carbs_cols:
            if col in df.columns:
                df[col] = df[col].fillna(0)

        # 心率/步数/卡路里：插值 + 均值
        for col in hr_cols + steps_cols + cals_cols:
            if col in df.columns:
                df[col] = df.groupby('p_num')[col].transform(
                    lambda x: x.interpolate(method='linear', limit_direction='both')
                )
                df[col] = df.groupby('p_num')[col].transform(lambda x: x.fillna(x.mean()))
                df[col] = df[col].fillna(df[col].mean())

        remaining = df.isnull().sum().sum()
        if self.verbose:
            print(f"  ✓ 剩余NaN: {remaining}")

        return df

    def encode_activity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """活动编码（保留历史）"""
        if self.verbose:
            print("\n编码活动...")

        df = df.copy()

        activity_cols = ColumnParser.sort_time_columns(df, 'activity-')

        if activity_cols:
            def safe_encode(act):
                if pd.isna(act) or act == '':
                    return self.activity_encoder.transform(['missing'])[0]
                try:
                    return self.activity_encoder.transform([act])[0]
                except:
                    return self.activity_encoder.transform(['unknown'])[0]

            # 多窗口
            windows = {
                'current': -1,
                '15min': -4,
                '30min': -7,
                '1h': -13,
                '2h': -25,
                '4h': -49
            }

            for name, idx in windows.items():
                if abs(idx) <= len(activity_cols):
                    col = activity_cols[idx]
                    df[f'activity_{name}'] = df[col].apply(safe_encode)

            # 统计：变化次数
            if len(activity_cols) >= 13:
                recent = df[activity_cols[-13:]].apply(lambda row: row.apply(safe_encode), axis=1)
                df['activity_changes_1h'] = recent.apply(lambda row: (row != row.shift()).sum(), axis=1)

            # 众数活动
            if len(activity_cols) >= 13:
                df['activity_mode_1h'] = df[activity_cols[-13:]].apply(
                    lambda row: safe_encode(row.mode()[0]) if len(row.mode()) > 0 else 0, axis=1
                )

            df = df.drop(columns=activity_cols)

            activity_features = [c for c in df.columns if c.startswith('activity_')]
            if self.verbose:
                print(f"  ✓ 活动特征: {len(activity_features)}")

        return df

    def create_time_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """时间特征"""
        if self.verbose:
            print("\n创建时间特征...")

        df = df.copy()

        # 周期编码
        df['hour_sin'] = np.sin(2 * np.pi * df['hour'] / 24)
        df['hour_cos'] = np.cos(2 * np.pi * df['hour'] / 24)
        df['minute_sin'] = np.sin(2 * np.pi * df['minute'] / 60)
        df['minute_cos'] = np.cos(2 * np.pi * df['minute'] / 60)

        # 餐段（只在真实时间时）
        if df['_time_is_real'].any():
            df['is_breakfast'] = ((df['hour'] >= 6) & (df['hour'] < 10)).astype(int)
            df['is_lunch'] = ((df['hour'] >= 11) & (df['hour'] < 14)).astype(int)
            df['is_dinner'] = ((df['hour'] >= 17) & (df['hour'] < 21)).astype(int)
            df['is_night'] = ((df['hour'] >= 22) | (df['hour'] < 6)).astype(int)

        # 时段
        df['time_of_day'] = pd.cut(df['hour'], bins=[0, 6, 12, 18, 24],
                                    labels=[0, 1, 2, 3], include_lowest=True).astype(int)

        if self.verbose:
            print(f"  ✓ 时间特征完成")

        return df

    def compute_event_thresholds(self, df: pd.DataFrame):
        """计算事件阈值"""
        insulin_cols = ColumnParser.sort_time_columns(df, 'insulin-')
        carbs_cols = ColumnParser.sort_time_columns(df, 'carbs-')

        if insulin_cols:
            values = df[insulin_cols].values.flatten()
            nonzero = values[values > 0]
            self.insulin_threshold = np.percentile(nonzero, 1) if len(nonzero) > 0 else 0.01

        if carbs_cols:
            values = df[carbs_cols].values.flatten()
            nonzero = values[values > 0]
            self.carbs_threshold = np.percentile(nonzero, 1) if len(nonzero) > 0 else 0.1

        if self.verbose:
            print(f"  阈值: insulin={self.insulin_threshold:.4f}, carbs={self.carbs_threshold:.4f}")

    def create_glucose_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """血糖特征（包括高级特征）"""
        if self.verbose:
            print("\n创建血糖特征...")

        df = df.copy()
        bg_cols = ColumnParser.sort_time_columns(df, 'bg-')

        if len(bg_cols) > 0:
            bg_values = df[bg_cols].values

            # 一阶导数（变化率）
            if len(bg_cols) >= 2:
                df['bg_rate_5min'] = bg_values[:, -1] - bg_values[:, -2]
            if len(bg_cols) >= 4:
                df['bg_rate_15min'] = (bg_values[:, -1] - bg_values[:, -4]) / 3
            if len(bg_cols) >= 7:
                df['bg_rate_30min'] = (bg_values[:, -1] - bg_values[:, -7]) / 6
            if len(bg_cols) >= 13:
                df['bg_rate_60min'] = (bg_values[:, -1] - bg_values[:, -13]) / 12

            # 二阶导数（加速度）
            if len(bg_cols) >= 3:
                rate1 = bg_values[:, -1] - bg_values[:, -2]
                rate2 = bg_values[:, -2] - bg_values[:, -3]
                df['bg_acceleration_5min'] = rate1 - rate2

            # 统计特征
            windows = {'30min': 7, '1h': 13, '2h': 25, '3h': 37}
            for window_name, n_points in windows.items():
                if len(bg_cols) >= n_points:
                    recent = bg_values[:, -n_points:]
                    df[f'bg_mean_{window_name}'] = np.mean(recent, axis=1)
                    df[f'bg_std_{window_name}'] = np.std(recent, axis=1)
                    df[f'bg_min_{window_name}'] = np.min(recent, axis=1)
                    df[f'bg_max_{window_name}'] = np.max(recent, axis=1)
                    df[f'bg_range_{window_name}'] = np.ptp(recent, axis=1)

            # 趋势特征
            if len(bg_cols) >= 13:
                recent = bg_values[:, -13:]
                df['bg_trend_slope_1h'] = np.apply_along_axis(
                    lambda x: np.polyfit(np.arange(len(x)), x, 1)[0], 1, recent
                )

        if self.verbose:
            print(f"  ✓ 血糖特征完成")

        return df

    def create_insulin_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """胰岛素特征"""
        if self.verbose:
            print("\n创建胰岛素特征...")

        df = df.copy()
        insulin_cols = ColumnParser.sort_time_columns(df, 'insulin-')

        if len(insulin_cols) > 0:
            insulin_values = df[insulin_cols].values

            # 累积
            windows = {'15min': 4, '30min': 7, '1h': 13, '2h': 25, '3h': 37, '6h': 73}
            for window_name, n_points in windows.items():
                if len(insulin_cols) >= n_points:
                    df[f'insulin_sum_{window_name}'] = np.sum(insulin_values[:, -n_points:], axis=1)

            # 距离上次注射
            threshold = self.insulin_threshold if self.insulin_threshold else 0.01
            time_since = []
            for row in insulin_values:
                idx = np.where(row > threshold)[0]
                if len(idx) > 0:
                    time_since.append(min((len(row) - 1 - idx[-1]) * 5, 999))
                else:
                    time_since.append(999)
            df['time_since_insulin'] = time_since

            # 注射频率
            if len(insulin_cols) >= 73:
                df['insulin_freq_6h'] = (insulin_values[:, -73:] > threshold).sum(axis=1)

        if self.verbose:
            print(f"  ✓ 胰岛素特征完成")

        return df

    def create_carbs_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """碳水特征"""
        if self.verbose:
            print("\n创建碳水特征...")

        df = df.copy()
        carbs_cols = ColumnParser.sort_time_columns(df, 'carbs-')

        if len(carbs_cols) > 0:
            carbs_values = df[carbs_cols].values

            # 累积
            windows = {'15min': 4, '30min': 7, '1h': 13, '2h': 25, '3h': 37, '6h': 73}
            for window_name, n_points in windows.items():
                if len(carbs_cols) >= n_points:
                    df[f'carbs_sum_{window_name}'] = np.sum(carbs_values[:, -n_points:], axis=1)

            # 距离上次进食
            threshold = self.carbs_threshold if self.carbs_threshold else 0.1
            time_since = []
            for row in carbs_values:
                idx = np.where(row > threshold)[0]
                if len(idx) > 0:
                    time_since.append(min((len(row) - 1 - idx[-1]) * 5, 999))
                else:
                    time_since.append(999)
            df['time_since_meal'] = time_since

            # 进食频率
            if len(carbs_cols) >= 73:
                df['meal_freq_6h'] = (carbs_values[:, -73:] > threshold).sum(axis=1)

            # 胰岛素-碳水比例
            for window in ['1h', '2h', '3h']:
                if f'insulin_sum_{window}' in df.columns and f'carbs_sum_{window}' in df.columns:
                    carbs_safe = df[f'carbs_sum_{window}'] + 1e-6
                    df[f'insulin_carb_ratio_{window}'] = df[f'insulin_sum_{window}'] / carbs_safe

        if self.verbose:
            print(f"  ✓ 碳水特征完成")

        return df

    def create_activity_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """活动特征"""
        if self.verbose:
            print("\n创建活动特征...")

        df = df.copy()

        # 心率
        hr_cols = ColumnParser.sort_time_columns(df, 'hr-')
        if len(hr_cols) >= 13:
            hr_values = df[hr_cols].values[:, -13:]
            df['hr_mean_1h'] = np.mean(hr_values, axis=1)
            df['hr_max_1h'] = np.max(hr_values, axis=1)
            df['hr_min_1h'] = np.min(hr_values, axis=1)
            df['hr_std_1h'] = np.std(hr_values, axis=1)
            df['hr_range_1h'] = np.ptp(hr_values, axis=1)

        # 步数
        steps_cols = ColumnParser.sort_time_columns(df, 'steps-')
        if len(steps_cols) >= 13:
            df['steps_sum_1h'] = np.sum(df[steps_cols[-13:]].values, axis=1)
        if len(steps_cols) >= 25:
            df['steps_sum_2h'] = np.sum(df[steps_cols[-25:]].values, axis=1)

        # 卡路里
        cals_cols = ColumnParser.sort_time_columns(df, 'cals-')
        if len(cals_cols) >= 13:
            df['cals_sum_1h'] = np.sum(df[cals_cols[-13:]].values, axis=1)
        if len(cals_cols) >= 25:
            df['cals_sum_2h'] = np.sum(df[cals_cols[-25:]].values, axis=1)

        if self.verbose:
            print(f"  ✓ 活动特征完成")

        return df

    def clip_features_smart(self, df: pd.DataFrame, exclude_cols: list) -> pd.DataFrame:
        """智能裁剪"""
        if self.verbose:
            print("\n裁剪异常值...")

        df = df.copy()
        feature_cols = [c for c in df.columns if c not in exclude_cols]
        numeric_cols = [c for c in feature_cols if pd.api.types.is_numeric_dtype(df[c])]

        clipped = 0
        for col in numeric_cols:
            data = df[col]
            q01, q99 = data.quantile(0.001), data.quantile(0.999)
            q25, q75 = data.quantile(0.25), data.quantile(0.75)
            iqr = q75 - q25

            range_val = q99 - q01

            if range_val < 10 and iqr > 0:
                lower, upper = q25 - 5 * iqr, q75 + 5 * iqr
            elif range_val > 1000:
                lower, upper = q01, q99
            else:
                lower = q25 - 3 * iqr if iqr > 0 else q01
                upper = q75 + 3 * iqr if iqr > 0 else q99

            original_min, original_max = data.min(), data.max()
            df[col] = np.clip(data, lower, upper)

            if original_min < lower or original_max > upper:
                clipped += 1

        if self.verbose:
            print(f"  ✓ 裁剪 {clipped} 个特征")

        return df

    def normalize_features(self, df: pd.DataFrame, mode: str = 'train') -> pd.DataFrame:
        """标准化（保存scaler）"""
        if self.verbose:
            print(f"\n标准化 (mode={mode})...")

        df = df.copy()

        exclude = ['id', 'p_num', 'bg+1:00', 'time', '_sort_time',
                  'hour', 'minute', '_time_is_real', 'minute_idx']

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [c for c in numeric_cols if c not in exclude]

        # 保存特征名
        if mode == 'train':
            self.feature_names = feature_cols

        if len(feature_cols) == 0:
            return df

        if 'p_num' in df.columns:
            for p_num in df['p_num'].unique():
                mask = df['p_num'] == p_num
                indices = df[mask].index
                data = df.loc[indices, feature_cols].values

                if mode == 'train':
                    scaler = RobustScaler()
                    normalized = scaler.fit_transform(data)
                    self.patient_scalers[p_num] = scaler
                else:
                    if p_num in self.patient_scalers:
                        scaler = self.patient_scalers[p_num]
                        normalized = scaler.transform(data)
                    else:
                        normalized = self.global_scaler.transform(data) if self.global_scaler else data

                normalized = np.clip(normalized, -10, 10)
                df.loc[indices, feature_cols] = normalized
        else:
            if mode == 'train':
                self.global_scaler = RobustScaler()
                normalized = self.global_scaler.fit_transform(df[feature_cols])
            else:
                normalized = self.global_scaler.transform(df[feature_cols]) if self.global_scaler else df[feature_cols].values

            normalized = np.clip(normalized, -10, 10)
            df[feature_cols] = normalized

        if self.verbose:
            print(f"  ✓ 标准化完成")

        return df

    def remove_problematic_features(self, df: pd.DataFrame) -> pd.DataFrame:
        """移除问题特征"""
        if self.verbose:
            print("\n检查问题特征...")

        df = df.copy()

        exclude = ['id', 'p_num', 'bg+1:00', 'time', '_sort_time',
                  'hour', 'minute', '_time_is_real', 'minute_idx']
        feature_cols = [c for c in df.columns if c not in exclude]

        remove = []
        for col in feature_cols:
            if not pd.api.types.is_numeric_dtype(df[col]):
                remove.append(col)
            elif df[col].std() < 1e-10:
                remove.append(col)
            elif df[col].isnull().any() or np.isinf(df[col]).any():
                remove.append(col)

        if remove:
            df = df.drop(columns=remove)
            if self.verbose:
                print(f"  移除 {len(remove)} 个问题特征")
        else:
            if self.verbose:
                print(f"  ✓ 无问题特征")

        return df

    def save_preprocessor(self, output_dir: str):
        """保存预处理器状态"""
        os.makedirs(output_dir, exist_ok=True)

        state = {
            'global_scaler': self.global_scaler,
            'patient_scalers': self.patient_scalers,
            'insulin_threshold': self.insulin_threshold,
            'carbs_threshold': self.carbs_threshold,
            'activity_encoder': self.activity_encoder,
            'feature_names': self.feature_names
        }

        path = os.path.join(output_dir, 'preprocessor_state.pkl')
        with open(path, 'wb') as f:
            pickle.dump(state, f)

        if self.verbose:
            print(f"\n✓ 预处理器已保存: {path}")

    def load_preprocessor(self, state_path: str):
        """加载预处理器状态"""
        with open(state_path, 'rb') as f:
            state = pickle.load(f)

        self.global_scaler = state['global_scaler']
        self.patient_scalers = state['patient_scalers']
        self.insulin_threshold = state['insulin_threshold']
        self.carbs_threshold = state['carbs_threshold']
        self.activity_encoder = state['activity_encoder']
        self.feature_names = state['feature_names']

        if self.verbose:
            print(f"✓ 预处理器已加载: {state_path}")

    def full_pipeline(self, df: pd.DataFrame, mode: str = 'train') -> pd.DataFrame:
        """完整流程"""
        if self.verbose:
            print(f"\n{'='*60}")
            print(f"预处理流程 (mode={mode})")
            print(f"{'='*60}")

        df = self.sort_by_patient_time(df)
        df = self.parse_time_column(df)
        df = self.handle_missing_values(df)

        if mode == 'train':
            self.compute_event_thresholds(df)

        df = self.encode_activity_features(df)
        df = self.create_time_features(df)
        df = self.create_glucose_features(df)
        df = self.create_insulin_features(df)
        df = self.create_carbs_features(df)
        df = self.create_activity_features(df)

        exclude = ['id', 'p_num', 'bg+1:00', 'time', '_sort_time', 'hour', 'minute', '_time_is_real']
        df = self.clip_features_smart(df, exclude)
        df = self.remove_problematic_features(df)
        df = self.normalize_features(df, mode=mode)

        if self.verbose:
            report = self.validator.validate_dataframe(df, f"预处理后 ({mode})")
            self.validator.print_report(report)

        return df

    def create_sequences(self, df: pd.DataFrame, target_col: str = 'bg+1:00') -> Tuple:
        """创建序列"""
        if self.verbose:
            print("\n创建序列...")

        exclude = ['id', 'p_num', 'time', '_sort_time', 'hour', 'minute',
                  '_time_is_real', 'minute_idx', target_col]

        numeric_cols = df.select_dtypes(include=[np.number]).columns
        feature_cols = [c for c in numeric_cols if c not in exclude]

        X = df[feature_cols].values
        y = df[target_col].values if target_col in df.columns else None

        if y is not None:
            y = np.clip(y, 2.0, 20.0)

        metadata = {
            'feature_names': feature_cols,
            'n_samples': len(X),
            'n_features': X.shape[1]
        }

        if self.verbose:
            print(f"  X: {X.shape}")
            if y is not None:
                print(f"  y: {y.shape}")

        return X, y, metadata

    def split_data(self, X, y, test_size=0.2, val_size=0.1, random_state=42):
        """数据分割"""
        # 先分出测试集
        X_temp, X_test, y_temp, y_test = train_test_split(
            X, y, test_size=test_size, random_state=random_state
        )

        # 再从剩余数据分出验证集
        val_ratio = val_size / (1 - test_size)
        X_train, X_val, y_train, y_val = train_test_split(
            X_temp, y_temp, test_size=val_ratio, random_state=random_state
        )

        if self.verbose:
            print(f"\n数据分割:")
            print(f"  训练: {X_train.shape}")
            print(f"  验证: {X_val.shape}")
            print(f"  测试: {X_test.shape}")

        return {
            'train': (X_train, y_train),
            'val': (X_val, y_val),
            'test': (X_test, y_test)
        }


# 使用示例
if __name__ == "__main__":
    # 训练流程
    preprocessor = BrisT1DPreprocessorComplete(
        activities_path='./data/activities.txt',
        verbose=True
    )

    # 加载训练数据
    df_train = preprocessor.load_data('./data/train.csv')

    # 预处理
    df_processed = preprocessor.full_pipeline(df_train, mode='train')

    # 保存状态
    preprocessor.save_preprocessor('./data')

    # 创建序列
    X, y, metadata = preprocessor.create_sequences(df_processed)

    # 分割数据
    splits = preprocessor.split_data(X, y)

    # 保存
    np.save('./data/X_train.npy', splits['train'][0])
    np.save('./data/y_train.npy', splits['train'][1])
    np.save('./data/X_val.npy', splits['val'][0])
    np.save('./data/y_val.npy', splits['val'][1])
    np.save('./data/X_test.npy', splits['test'][0])
    np.save('./data/y_test.npy', splits['test'][1])

    print("\n✅ 预处理完成")
