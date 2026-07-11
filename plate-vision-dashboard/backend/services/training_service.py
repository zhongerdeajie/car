"""
训练监控服务
负责读取和解析 YOLO 训练输出的 results.csv 文件
提供训练状态、指标查询等功能
"""

import os
from datetime import datetime
from pathlib import Path
from typing import Optional

import pandas as pd

from core.config import get_latest_run_dir, get_results_csv_path, settings


class TrainingService:
    """
    训练监控服务类
    
    功能：
    - 读取 YOLO 训练结果 CSV
    - 解析训练指标
    - 提供训练状态查询
    """
    
    def __init__(self):
        self._csv_path: Optional[Path] = None
        self._df: Optional[pd.DataFrame] = None
    
    def _load_csv(self) -> Optional[pd.DataFrame]:
        """
        加载训练结果 CSV 文件
        
        Returns:
            DataFrame 对象，如果文件不存在则返回 None
        """
        csv_path = get_results_csv_path()
        if csv_path is None:
            return None
        
        try:
            df = pd.read_csv(csv_path)
            self._csv_path = csv_path
            self._df = df
            return df
        except Exception as e:
            print(f"读取训练结果文件失败: {e}")
            return None
    
    def _get_dataframe(self) -> Optional[pd.DataFrame]:
        """
        获取 DataFrame（带缓存）
        
        Returns:
            缓存的 DataFrame 或新加载的 DataFrame
        """
        if self._df is not None:
            return self._df
        return self._load_csv()
    
    def get_training_status(self) -> dict:
        """
        获取当前训练状态
        
        Returns:
            包含训练状态的字典
        """
        df = self._get_dataframe()
        
        if df is None or df.empty:
            return {
                "is_training": False,
                "current_epoch": 0,
                "total_epochs": 0,
                "start_time": None,
                "elapsed_time": None,
                "remaining_time": None,
                "best_metrics": None
            }
        
        # 获取最新 epoch 信息
        latest_idx = len(df) - 1
        current_epoch = latest_idx + 1
        
        # 尝试获取总 epochs（从列名推断或使用配置）
        total_epochs = self._infer_total_epochs(df)
        
        # 计算时间信息
        start_time, elapsed_time, remaining_time = self._calculate_time_info(df)
        
        # 获取最佳指标
        best_metrics = self._get_best_metrics(df)
        
        # 判断是否正在训练（基于文件修改时间）
        is_training = self._check_if_training()
        
        return {
            "is_training": is_training,
            "current_epoch": int(current_epoch),
            "total_epochs": int(total_epochs),
            "start_time": start_time.isoformat() if start_time else None,
            "elapsed_time": elapsed_time,
            "remaining_time": remaining_time,
            "best_metrics": best_metrics
        }
    
    def get_recent_metrics(self, epochs: int = 10) -> list[dict]:
        """
        获取最近 N 个 epoch 的训练指标
        
        Args:
            epochs: 要获取的 epoch 数量
            
        Returns:
            指标列表
        """
        df = self._get_dataframe()
        
        if df is None or df.empty:
            return []
        
        # 获取最近的 N 行
        recent_df = df.tail(epochs)
        metrics_list = []
        
        for idx, row in recent_df.iterrows():
            epoch_num = idx + 1
            
            metric = {
                "epoch": int(epoch_num),
                "train_box_loss": self._safe_float(row.get("train/box_loss")),
                "train_cls_loss": self._safe_float(row.get("train/cls_loss")),
                "train_dfl_loss": self._safe_float(row.get("train/dfl_loss")),
                "val_precision": self._safe_float(row.get("metrics/precision(B)")),
                "val_recall": self._safe_float(row.get("metrics/recall(B)")),
                "val_mAP50": self._safe_float(row.get("metrics/mAP50(B)")),
                "val_mAP5095": self._safe_float(row.get("metrics/mAP50-95(B)")),
                "lr_pg0": self._safe_float(row.get("lr/pg0")),
                "lr_pg1": self._safe_float(row.get("lr/pg1")),
                "lr_pg2": self._safe_float(row.get("lr/pg2")),
                "epoch_time": self._safe_float(row.get("time"))
            }
            metrics_list.append(metric)
        
        return metrics_list
    
    def get_all_metrics_summary(self) -> dict:
        """
        获取所有训练指标的摘要统计
        
        Returns:
            包含摘要统计的字典
        """
        df = self._get_dataframe()
        
        if df is None or df.empty:
            return {"total_epochs": 0, "summary": {}}
        
        summary = {}
        
        # 关键指标列
        key_columns = [
            ("train/box_loss", "train_box_loss"),
            ("train/cls_loss", "train_cls_loss"),
            ("train/dfl_loss", "train_dfl_loss"),
            ("metrics/precision(B)", "val_precision"),
            ("metrics/recall(B)", "val_recall"),
            ("metrics/mAP50(B)", "val_mAP50"),
            ("metrics/mAP50-95(B)", "val_mAP5095"),
        ]
        
        for col_name, friendly_name in key_columns:
            if col_name in df.columns:
                series = df[col_name].dropna()
                if not series.empty:
                    summary[friendly_name] = {
                        "min": float(series.min()),
                        "max": float(series.max()),
                        "mean": float(series.mean()),
                        "latest": float(series.iloc[-1])
                    }
        
        return {
            "total_epochs": len(df),
            "summary": summary
        }
    
    def _infer_total_epochs(self, df: pd.DataFrame) -> int:
        """
        从 DataFrame 推断总 epoch 数
        
        Args:
            df: 训练结果 DataFrame
            
        Returns:
            推断的总 epoch 数
        """
        # 方法1：从 'epochs' 列获取（如果存在）
        if 'epochs' in df.columns:
            return int(df['epochs'].iloc[-1])
        
        # 方法2：默认返回当前已完成的 epoch 数 + 预估剩余
        # 通常 YOLO 训练会预设 epochs，这里保守估计
        current = len(df)
        common_epochs = [100, 150, 200, 300]
        
        for ep in common_epochs:
            if current < ep * 0.8:
                return ep
        
        return max(current, 100)
    
    def _calculate_time_info(self, df: pd.DataFrame) -> tuple:
        """
        计算时间相关信息
        
        Args:
            df: 训练结果 DataFrame
            
        Returns:
            (开始时间, 已用时间, 剩余时间) 元组
        """
        if self._csv_path is None:
            return None, None, None
        
        try:
            # 获取文件创建时间作为训练开始时间
            file_stat = self._csv_path.stat()
            start_time = datetime.fromtimestamp(file_stat.st_ctime)
            
            # 计算已用时间
            now = datetime.now()
            elapsed = (now - start_time).total_seconds()
            
            # 根据平均每个 epoch 的时间估算剩余时间
            if 'time' in df.columns and len(df) > 0:
                avg_epoch_time = df['time'].mean()
                total_epochs = self._infer_total_epochs(df)
                remaining_epochs = total_epochs - len(df)
                
                if remaining_epochs > 0 and avg_epoch_time > 0:
                    remaining = avg_epoch_time * remaining_epochs
                else:
                    remaining = None
            else:
                remaining = None
            
            return start_time, elapsed, remaining
            
        except Exception:
            return None, None, None
    
    def _get_best_metrics(self, df: pd.DataFrame) -> Optional[dict]:
        """
        获取最佳训练指标
        
        Args:
            df: 训练结果 DataFrame
            
        Returns:
            最佳指标字典
        """
        best = {}
        
        # 找到 mAP 最高的行
        map_col = "metrics/mAP50-95(B)"
        if map_col in df.columns:
            best_idx = df[map_col].idxmax()
            best_row = df.loc[best_idx]
            
            best = {
                "epoch": int(best_idx + 1),
                "mAP50": float(best_row.get("metrics/mAP50(B)", 0)),
                "mAP5095": float(best_row.get(map_col, 0)),
                "precision": float(best_row.get("metrics/precision(B)", 0)),
                "recall": float(best_row.get("metrics/recall(B)", 0))
            }
        
        return best if best else None
    
    def _check_if_training(self) -> bool:
        """
        检查是否正在训练
        
        基于文件最近修改时间判断：
        如果 results.csv 在最近 60 秒内有更新，认为正在训练
        
        Returns:
            是否正在训练
        """
        if self._csv_path is None:
            return False
        
        try:
            file_stat = self._csv_path.stat()
            now = datetime.now().timestamp()
            last_modified = file_stat.st_mtime
            
            # 如果文件在 120 秒内被修改过，认为正在训练
            return (now - last_modified) < 120
        except Exception:
            return False
    
    @staticmethod
    def _safe_float(value) -> Optional[float]:
        """
        安全转换为浮点数
        
        Args:
            value: 要转换的值
            
        Returns:
            浮点数或 None
        """
        if value is None:
            return None
        try:
            return float(value)
        except (ValueError, TypeError):
            return None


# 创建全局服务实例
training_service = TrainingService()
