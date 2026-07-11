"""
数据库模块
使用 SQLAlchemy ORM 管理识别记录、违章事件、系统日志
支持 SQLite（开发）和 PostgreSQL（生产）
"""

import os
import json
import time
from datetime import datetime
from pathlib import Path
from typing import Optional, List, Dict, Any
from dataclasses import dataclass, asdict

from sqlalchemy import create_engine, Column, Integer, String, Float, Text, Boolean, DateTime, ForeignKey, Index
from sqlalchemy.ext.declarative import declarative_base
from sqlalchemy.orm import sessionmaker, relationship, Session
from sqlalchemy.sql import func

Base = declarative_base()


# ==================== ORM 模型 ====================

class RecognitionRecord(Base):
    """车牌识别记录"""
    __tablename__ = "recognition_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    filename = Column(String(256), nullable=False, index=True)
    plate_number = Column(String(32), nullable=False, index=True)
    plate_type = Column(String(32), default="未知")
    plate_color = Column(String(32), default="未知")
    confidence = Column(Float, default=0.0)
    final_confidence = Column(Float, default=0.0)
    quality_score = Column(Float, default=0.0)
    is_quality_acceptable = Column(Boolean, default=True)
    source = Column(String(32), default="")
    bbox_x1 = Column(Integer, default=0)
    bbox_y1 = Column(Integer, default=0)
    bbox_x2 = Column(Integer, default=0)
    bbox_y2 = Column(Integer, default=0)
    lm_corrections = Column(Text, default="")  # JSON
    stream_id = Column(String(128), default="", index=True)
    channel_id = Column(String(128), default="")
    created_at = Column(DateTime, server_default=func.now(), index=True)

    violations = relationship("ViolationRecord", back_populates="recognition", cascade="all, delete-orphan")


class ViolationRecord(Base):
    """违章记录"""
    __tablename__ = "violation_records"

    id = Column(Integer, primary_key=True, autoincrement=True)
    recognition_id = Column(Integer, ForeignKey("recognition_records.id"), nullable=True)
    violation_type = Column(String(64), nullable=False, index=True)
    plate_number = Column(String(32), nullable=False, index=True)
    confidence = Column(Float, default=0.0)
    timestamp = Column(Float, nullable=False, index=True)
    stream_id = Column(String(128), default="", index=True)
    channel_id = Column(String(128), default="")
    frame_index = Column(Integer, default=0)
    speed = Column(Float, default=0.0)
    speed_limit = Column(Float, default=120.0)
    description = Column(Text, default="")
    evidence_path = Column(String(512), default="")
    is_confirmed = Column(Boolean, default=False)
    is_dispatched = Column(Boolean, default=False)
    metadata = Column(Text, default="")  # JSON
    created_at = Column(DateTime, server_default=func.now())

    recognition = relationship("RecognitionRecord", back_populates="violations")


class SystemLog(Base):
    """系统运行日志"""
    __tablename__ = "system_logs"

    id = Column(Integer, primary_key=True, autoincrement=True)
    level = Column(String(16), default="INFO", index=True)
    module = Column(String(64), default="")
    message = Column(Text, nullable=False)
    stream_id = Column(String(128), default="")
    metadata = Column(Text, default="")
    created_at = Column(DateTime, server_default=func.now(), index=True)


# ==================== 数据库管理 ====================

class DatabaseManager:
    """数据库管理器"""

    def __init__(self, database_url: Optional[str] = None, base_dir: Optional[Path] = None):
        if database_url is None:
            if base_dir is None:
                base_dir = Path(__file__).parent.parent.parent
            db_path = base_dir / "data" / "lpr.db"
            db_path.parent.mkdir(parents=True, exist_ok=True)
            database_url = f"sqlite:///{db_path}"

        self.engine = create_engine(
            database_url,
            echo=False,
            pool_pre_ping=True,
            connect_args={"check_same_thread": False} if "sqlite" in database_url else {},
        )
        self.SessionLocal = sessionmaker(bind=self.engine, autoflush=False, autocommit=False)
        self._init_tables()

    def _init_tables(self):
        """初始化所有表"""
        Base.metadata.create_all(bind=self.engine)

    def get_session(self) -> Session:
        return self.SessionLocal()

    def add_recognition(self, record: Dict[str, Any]) -> Optional[int]:
        """添加识别记录，返回主键 ID"""
        session = self.get_session()
        try:
            rec = RecognitionRecord(
                filename=record.get("filename", ""),
                plate_number=record.get("plate_number", ""),
                plate_type=record.get("plate_type", "未知"),
                plate_color=record.get("plate_color", "未知"),
                confidence=record.get("confidence", 0.0),
                final_confidence=record.get("final_confidence", 0.0),
                quality_score=record.get("quality_score", 0.0),
                is_quality_acceptable=record.get("is_quality_acceptable", True),
                source=record.get("source", ""),
                bbox_x1=record.get("bbox", (0, 0, 0, 0))[0],
                bbox_y1=record.get("bbox", (0, 0, 0, 0))[1],
                bbox_x2=record.get("bbox", (0, 0, 0, 0))[2],
                bbox_y2=record.get("bbox", (0, 0, 0, 0))[3],
                lm_corrections=json.dumps(record.get("lm_corrections", []), ensure_ascii=False),
                stream_id=record.get("stream_id", ""),
                channel_id=record.get("channel_id", ""),
            )
            session.add(rec)
            session.commit()
            return rec.id
        except Exception as e:
            session.rollback()
            print(f"[DB] 添加识别记录失败: {e}")
            return None
        finally:
            session.close()

    def add_violation(self, violation: Dict[str, Any], recognition_id: Optional[int] = None) -> Optional[int]:
        """添加违章记录"""
        session = self.get_session()
        try:
            v = ViolationRecord(
                recognition_id=recognition_id,
                violation_type=violation.get("violation_type", ""),
                plate_number=violation.get("plate_number", ""),
                confidence=violation.get("confidence", 0.0),
                timestamp=violation.get("timestamp", time.time()),
                stream_id=violation.get("stream_id", ""),
                channel_id=violation.get("channel_id", ""),
                frame_index=violation.get("frame_index", 0),
                speed=violation.get("speed", 0.0),
                speed_limit=violation.get("speed_limit", 120.0),
                description=violation.get("description", ""),
                evidence_path=violation.get("image_path", ""),
                metadata=json.dumps(violation.get("metadata", {}), ensure_ascii=False),
            )
            session.add(v)
            session.commit()
            return v.id
        except Exception as e:
            session.rollback()
            print(f"[DB] 添加违章记录失败: {e}")
            return None
        finally:
            session.close()

    def add_log(self, level: str, message: str, module: str = "", stream_id: str = "", metadata: Dict = None):
        """添加系统日志"""
        session = self.get_session()
        try:
            log = SystemLog(
                level=level, module=module, message=message,
                stream_id=stream_id,
                metadata=json.dumps(metadata or {}, ensure_ascii=False),
            )
            session.add(log)
            session.commit()
        except Exception:
            session.rollback()
        finally:
            session.close()

    def get_recent_records(self, limit: int = 100, stream_id: str = "") -> List[Dict]:
        """获取最近的识别记录"""
        session = self.get_session()
        try:
            q = session.query(RecognitionRecord)
            if stream_id:
                q = q.filter(RecognitionRecord.stream_id == stream_id)
            records = q.order_by(RecognitionRecord.created_at.desc()).limit(limit).all()
            return [self._record_to_dict(r) for r in records]
        finally:
            session.close()

    def get_violations(self, limit: int = 100, confirmed_only: bool = False) -> List[Dict]:
        """获取违章记录"""
        session = self.get_session()
        try:
            q = session.query(ViolationRecord)
            if confirmed_only:
                q = q.filter(ViolationRecord.is_confirmed == True)
            records = q.order_by(ViolationRecord.created_at.desc()).limit(limit).all()
            return [self._violation_to_dict(r) for r in records]
        finally:
            session.close()

    def confirm_violation(self, violation_id: int) -> bool:
        """确认违章（人工审核后）"""
        session = self.get_session()
        try:
            v = session.query(ViolationRecord).filter_by(id=violation_id).first()
            if v:
                v.is_confirmed = True
                session.commit()
                return True
        except Exception:
            session.rollback()
        finally:
            session.close()
        return False

    def _record_to_dict(self, r: RecognitionRecord) -> Dict:
        return {
            "id": r.id,
            "filename": r.filename,
            "plate_number": r.plate_number,
            "plate_type": r.plate_type,
            "plate_color": r.plate_color,
            "confidence": r.confidence,
            "final_confidence": r.final_confidence,
            "source": r.source,
            "stream_id": r.stream_id,
            "channel_id": r.channel_id,
            "created_at": r.created_at.isoformat() if r.created_at else "",
        }

    def _violation_to_dict(self, v: ViolationRecord) -> Dict:
        return {
            "id": v.id,
            "violation_type": v.violation_type,
            "plate_number": v.plate_number,
            "confidence": v.confidence,
            "timestamp": v.timestamp,
            "stream_id": v.stream_id,
            "channel_id": v.channel_id,
            "speed": v.speed,
            "speed_limit": v.speed_limit,
            "description": v.description,
            "is_confirmed": v.is_confirmed,
            "created_at": v.created_at.isoformat() if v.created_at else "",
        }
