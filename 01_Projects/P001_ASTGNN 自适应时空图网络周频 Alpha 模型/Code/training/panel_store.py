from datetime import date

import torch

from dataset.day import DayPanel
from training.performance import span, timed

# 将按日存储的行情、股票索引和池内收益率标签打包，以便进行内存映射。
def write_panel(path, panel):
    """Pack daily tensors into contiguous storages for memory mapping."""
    with span("panel_pack"):
        payload = {
            "dates": [day.isoformat() for day in panel.dates],
            "stocks": panel.stocks,
            "daily_sizes": [ids.numel() for ids in panel.stock_rows], #每日行情数据长度
            "pool_sizes": [ids.numel() for ids in panel.pool_stock_rows], #记录每日股票池长度
            "daily": torch.cat(panel.daily),
            "stock_rows": torch.cat(panel.stock_rows),
            "pool_stock_rows": torch.cat(panel.pool_stock_rows),
            "pool_targets": torch.cat(panel.pool_targets),
            "target_offsets": panel.target_offsets,
        }
    with span("panel_write"):
        torch.save(payload, path)

#通过内存映射恢复行情面板
@timed("panel_mmap_open")
def open_panel(path):
    """Rebuild the existing DayPanel interface using views of mapped storage."""
    #mmap=True，使用内存映射方式加载张量存储，让不同进程能够共享文件对应的物理内存
    data = torch.load(path, map_location="cpu", mmap=True, weights_only=True)
    panel = DayPanel.__new__(DayPanel)
    panel.dates = [date.fromisoformat(day) for day in data["dates"]]
    panel.stocks = data["stocks"]
    panel.daily = data["daily"].split(data["daily_sizes"])
    panel.stock_rows = data["stock_rows"].split(data["daily_sizes"])
    panel.pool_stock_rows = data["pool_stock_rows"].split(data["pool_sizes"])
    panel.pool_targets = data["pool_targets"].split(data["pool_sizes"])
    panel.target_offsets = data["target_offsets"]
    return panel
