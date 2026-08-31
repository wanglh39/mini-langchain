"""pytest 全局配置。

在 Windows 上使用 SelectorEventLoop 避免 ProactorEventLoop
需要 socketpair 的限制（沙箱环境可能阻止本地套接字连接）。
"""

from __future__ import annotations

import asyncio
import sys

if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())
