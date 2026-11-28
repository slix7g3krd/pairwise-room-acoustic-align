# pairwise-room-acoustic-align

## 领域

游戏、图形与多媒体

## 主题

房间声学校正与扬声器延时对齐

## 说明

听者位置加权、分数延时、模态在线更新。

初始状态下 `av/room_calib.py` 中所有函数抛出 `NotImplementedError`，测试全部失败。
修复实现后运行：

```bash
python -m pytest -q
```

期望全部通过。
