"""通用工具：统一日志配置。

规范 §3.6 要求正式代码用 ``logging`` 记录阶段、参数摘要、指标和错误，
``print`` 只保留给 CLI 面向用户的简短输出。CLI 入口调用一次
``configure_logging`` 即可；单独调用 ``get_logger`` 时也会兜底挂一个
输出到 stderr 的 handler，避免脚本里日志被静默吞掉。
"""

from __future__ import annotations

import logging

_LOG_FORMAT = "%(asctime)s %(levelname)s %(name)s: %(message)s"


def configure_logging(level: int = logging.INFO) -> None:
    """配置根日志器，重复调用不会叠加 handler。"""
    logging.basicConfig(level=level, format=_LOG_FORMAT, force=True)


def get_logger(name: str) -> logging.Logger:
    """取模块级 logger；根日志器未配置时挂一个默认 handler。"""
    logger = logging.getLogger(name)
    if not logger.handlers and not logging.getLogger().handlers:
        handler = logging.StreamHandler()
        handler.setFormatter(logging.Formatter(_LOG_FORMAT))
        logger.addHandler(handler)
        logger.setLevel(logging.INFO)
        logger.propagate = False
    return logger
