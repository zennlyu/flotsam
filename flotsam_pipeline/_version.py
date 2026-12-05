"""发行版版本的唯一权威 (E-33).

一个发行版一个号: pyproject.toml 的 [tool.setuptools.dynamic] version 指向
这里的 attr, flotsam_pipeline 与 flotsam_watershed 都从这里取 —— 它们同一个
wheel, 没有独立发布轨.

上游快照 ADVECTOR/_version.py (0.1.0) 保持原样: 它描述的是 vendored 上游
代码的血统版本, 不是本发行版的版本, 两者不再是同一条轨.
"""

from __future__ import annotations

__all__ = ["__version__"]

__version__ = "0.2.0"
