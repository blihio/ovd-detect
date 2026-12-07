# -*- coding: utf-8 -*-
"""开放词表：候选名称词表

开放词表检测的"词表"不再等同于训练时的类别表，而是**可以随时替换的
候选名称集合**。本文件提供三层词表：

  CORE    —— 常见类别（COCO/LVIS 高频），保证基础召回
  RARE    —— 生僻/专业/细粒度类别，用于检验"模型没见过的类别"
  DOMAIN  —— 场景相关词（校园、实验室、宿舍），用于自建测试集

实际使用时可以把它们拼成一个大词表；词表越大，"任意类别"的覆盖越广，
但检索噪声也越大——这个权衡本身就是一个很好的消融实验点。

注意：词表是**英文**的，因为主流视觉语言模型的文本塔以英文为主。
中文提示词 -> 英文类别名的映射在 prompt_parser.ZH2EN 中完成。
"""
from __future__ import annotations

from typing import Iterable, List, Sequence

CORE: List[str] = [
    # 人
    "person", "man", "woman", "child", "baby", "police officer", "driver",
    # 动物
    "cat", "dog", "bird", "horse", "cow", "sheep", "pig", "chicken",
    "rabbit", "fish", "duck", "pigeon",
    # 交通
    "car", "truck", "bus", "bicycle", "motorcycle", "train", "airplane",
    "boat", "traffic light", "traffic sign", "fire hydrant", "bench",
    # 室内
    "chair", "table", "desk", "sofa", "bed", "cabinet", "door", "window",
    "lamp", "mirror", "shelf", "wardrobe", "refrigerator", "microwave",
    "oven", "sink", "toilet", "shower",
    # 电子
    "laptop", "monitor", "computer", "keyboard", "computer mouse",
    "cell phone", "camera", "headphone", "earphone", "charger", "cable",
    "remote control", "printer", "router", "speaker",
    # 日用品
    "cup", "mug", "bottle", "bowl", "plate", "spoon", "fork", "knife",
    "book", "notebook", "pen", "pencil", "paper", "backpack", "handbag",
    "suitcase", "umbrella", "watch", "glasses", "hat", "cap", "shoe",
    "clothes", "towel", "pillow", "blanket", "curtain", "trash can",
    # 食物
    "apple", "banana", "orange", "bread", "pizza", "cake", "watermelon",
    "vegetable", "food", "drink", "snack",
    # 户外
    "tree", "flower", "grass", "plant", "road", "sidewalk", "building",
    "house", "signboard", "street light", "fence", "pole", "wall",
]

RARE: List[str] = [
    # 专业/少见类别：用来检验开放词表的上限
    "oscilloscope", "soldering iron", "circuit board", "multimeter",
    "breadboard", "jumper wire", "screwdriver", "wrench", "drill",
    "3d printer", "robot arm", "conveyor belt", "pallet", "forklift",
    "hydrant valve", "fire extinguisher", "smoke detector", "thermostat",
    "air conditioner", "dehumidifier", "water purifier", "induction cooker",
    "rice cooker", "electric kettle", "coffee machine", "blender",
    "vending machine", "atm machine", "recycling bin", "hand sanitizer",
    "whiteboard", "projector", "lectern", "podium", "tripod", "gimbal",
    "drone", "drone controller", "power bank", "usb hub", "graphics card",
    "cooling fan", "heatsink", "oscilloscope probe", "lab coat",
    "goggles", "glove", "face mask", "thermometer", "stethoscope",
]

DOMAIN: List[str] = [
    "campus", "classroom", "dormitory", "laboratory", "library",
    "canteen", "playground", "gate", "staircase", "corridor",
    "air conditioner outdoor unit", "bicycle rack", "parcel locker",
    "charging station", "bulletin board", "fire exit sign",
]


def merge(*groups: Iterable[str]) -> List[str]:
    """合并词表并去重（保持首次出现顺序）。"""
    seen, out = set(), []
    for g in groups:
        for w in g:
            k = w.strip().lower()
            if k and k not in seen:
                seen.add(k)
                out.append(k)
    return out


def full_lexicon() -> List[str]:
    return merge(CORE, RARE, DOMAIN)


def load_custom(path: str) -> List[str]:
    """从文本文件读词表，一行一个名字。"""
    with open(path, encoding="utf-8") as f:
        return [ln.strip() for ln in f if ln.strip()]