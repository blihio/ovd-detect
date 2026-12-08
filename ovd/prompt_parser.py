# -*- coding: utf-8 -*-
"""提示词解析器 Prompt Parser

把「任意自由文本提示词」解析成结构化查询，供后续检测/命名/过滤使用。

解决的是任务里的第一个"任意"：提示词不一定是类别名。
    "检测图中的猫"          -> 单目标
    "找出红色的杯子和蓝色的书" -> 多目标 + 属性
    "数一数有几个杯子"        -> 计数约束
    "人手里的手机"            -> 关系约束（目标=手机，锚点=人）
    "图中的所有目标"          -> 类别无关（class-agnostic）

设计说明
--------
中文提示词与英文模型词表之间存在语言鸿沟。本模块内置一个中->英名词表
ZH2EN，把中文目标映射为模型可用的英文类别名；未收录的词会原样保留，
由上层（LLM 翻译 / 多语言 CLIP）兜底。这一点本身就是一个可写进报告的
工程细节：中文提示 -> 多语言文本编码器。
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Dict, List, Optional, Tuple

# ---------------------------------------------------------------- 属性词典
# key 为内部属性名，value 为 {中文说法: 英文词}
ATTR_DICT: Dict[str, Dict[str, str]] = {
    "color": {
        "红色": "red", "红": "red", "蓝色": "blue", "蓝": "blue",
        "绿色": "green", "绿": "green", "黄色": "yellow", "黄": "yellow",
        "黑色": "black", "黑": "black", "白色": "white", "白": "white",
        "灰色": "gray", "灰": "gray", "橙色": "orange", "橙": "orange",
        "紫色": "purple", "紫": "purple", "棕色": "brown", "棕": "brown",
        "粉色": "pink", "粉": "pink", "彩色": "colorful",
    },
    "material": {
        "木质": "wooden", "木": "wooden", "金属": "metal", "塑料": "plastic",
        "玻璃": "glass", "纸质": "paper", "纸": "paper", "布料": "fabric",
        "陶瓷": "ceramic", "皮革": "leather", "不锈钢": "stainless steel",
    },
    "size": {
        "很大": "large", "大": "large", "很小": "small", "小": "small",
        "长条": "long", "细长": "thin",
    },
    "state": {
        "破损": "damaged", "断裂": "broken", "打开": "open", "关闭": "closed",
        "脏": "dirty", "湿": "wet", "生锈": "rusty", "燃烧": "burning",
        "正在跑": "running", "跑": "running", "正在飞": "flying", "飞": "flying",
        "静止": "stationary", "移动": "moving",
    },
}

# 关系词：pattern 用于从 "锚点...的...目标" 结构中抽取
RELATION_PATTERNS: List[Tuple[str, str]] = [
    (r"(?P<anchor>.+?)手里的(?P<target>.+)", "held_by"),
    (r"(?P<anchor>.+?)身上的(?P<target>.+)", "worn_by"),
    (r"(?P<anchor>.+?)骑着的(?P<target>.+)", "ridden_by"),
    (r"(?P<anchor>.+?)上面的(?P<target>.+)", "on"),
    (r"(?P<anchor>.+?)里面的(?P<target>.+)", "in"),
    (r"(?P<anchor>.+?)旁边的(?P<target>.+)", "beside"),
    (r"(?P<anchor>.+?)左边的(?P<target>.+)", "left_of"),
    (r"(?P<anchor>.+?)右边的(?P<target>.+)", "right_of"),
]

# 需要从提示词开头剥掉的动词/引导语
LEADING_PATTERNS = [
    r"^请", r"^帮我", r"^麻烦", r"^现在", r"^然后", r"^请帮我",
    # 动词（可能带"出/到/一下"等补语）
    r"^(?:检测|识别|找出|查找|寻找|标注|标出|框出|圈出|分割|定位|"
    r"数一数|统计|说出|指出|列出)(?:出|到|一下|下)?",
    r"^(?:出|到|一下)(?=[^，,。])",
    # 位置状语
    r"^(?:图中|图像中|图片中|画面中|这张图里|照片里|图里|画面里)",
    # 数量范围
    r"^(?:所有|全部|每一个|各个|图中的|图里的)",
]

# 数量线索
COUNT_UNITS = "个只张辆条块本台件朵棵架艘双把"
COUNT_RE = re.compile(r"(\d+|[一二两三四五六七八九十]+)\s*(?:%s)" % COUNT_UNITS)
COUNT_HINT = re.compile(r"(数一数|几个|多少|几[个只张辆条])")

# 类别无关（不指定具体类别）的提示
GENERIC_TERMS = [
    "所有目标", "全部目标", "所有物体", "全部物体", "任意目标", "任意物体",
    "everything", "all objects", "any object", "all targets",
]

# 中 -> 英 名词表（覆盖课堂 demo 常见类别；生产环境应换翻译 API / 多语言 CLIP）
ZH2EN: Dict[str, str] = {
    "人": "person", "行人": "person", "男人": "man", "女人": "woman",
    "小孩": "child", "儿童": "child", "警察": "police officer", "司机": "driver",
    "猫": "cat", "狗": "dog", "鸟": "bird", "马": "horse", "牛": "cow",
    "羊": "sheep", "猪": "pig", "鸡": "chicken", "鱼": "fish", "兔子": "rabbit",
    "汽车": "car", "车": "car", "卡车": "truck", "公交车": "bus", "自行车": "bicycle",
    "摩托车": "motorcycle", "电动车": "electric bike", "火车": "train",
    "飞机": "airplane", "船": "boat", "无人机": "drone",
    "树": "tree", "花": "flower", "草": "grass", "椅子": "chair", "桌子": "table",
    "沙发": "sofa", "床": "bed", "门": "door", "窗户": "window", "墙": "wall",
    "电脑": "laptop", "笔记本": "laptop", "显示器": "monitor", "键盘": "keyboard",
    "鼠标": "mouse", "手机": "cell phone", "相机": "camera", "耳机": "headphone",
    "杯子": "cup", "瓶子": "bottle", "碗": "bowl", "盘子": "plate", "锅": "pot",
    "书": "book", "笔": "pen", "纸张": "paper", "包": "backpack", "背包": "backpack",
    "行李箱": "suitcase", "雨伞": "umbrella", "手表": "watch", "眼镜": "glasses",
    "帽子": "hat", "衣服": "clothes", "鞋子": "shoe", "口罩": "face mask",
    "食物": "food", "苹果": "apple", "香蕉": "banana", "面包": "bread",
    "西瓜": "watermelon", "蔬菜": "vegetable", "披萨": "pizza",
    "路牌": "traffic sign", "红绿灯": "traffic light", "路障": "traffic cone",
    "消防栓": "fire hydrant", "垃圾桶": "trash can", "路灯": "street light",
    "空调": "air conditioner", "风扇": "fan", "咖啡机": "coffee machine",
    "示波器": "oscilloscope", "电烙铁": "soldering iron", "电路板": "circuit board",
    "无人机遥控器": "drone controller",
    # ---- 扩充：家居与室内 ----
    "衣柜": "wardrobe", "书架": "bookshelf", "茶几": "coffee table",
    "电视": "television", "电视机": "television", "音响": "speaker",
    "路由器": "router", "插座": "power socket", "插排": "power strip",
    "开关": "light switch", "灯": "lamp", "台灯": "desk lamp",
    "吊灯": "ceiling light", "地毯": "carpet", "窗帘": "curtain",
    "枕头": "pillow", "被子": "blanket", "毛巾": "towel", "镜子": "mirror",
    "水槽": "sink", "马桶": "toilet", "淋浴": "shower", "浴缸": "bathtub",
    "洗衣机": "washing machine", "冰箱": "refrigerator", "空调": "air conditioner",
    "空调外机": "air conditioner outdoor unit", "电风扇": "electric fan",
    # ---- 厨房 ----
    "微波炉": "microwave", "烤箱": "oven", "电饭锅": "rice cooker",
    "电磁炉": "induction cooker", "水壶": "kettle", "刀": "knife",
    "叉子": "fork", "勺子": "spoon", "筷子": "chopsticks",
    "砧板": "cutting board", "保鲜盒": "food container", "锅铲": "spatula",
    "榨汁机": "blender", "咖啡机": "coffee machine", "饮水机": "water dispenser",
    # ---- 文具与办公 ----
    "橡皮": "eraser", "尺子": "ruler", "剪刀": "scissors", "胶带": "tape",
    "订书机": "stapler", "文件夹": "folder", "白板笔": "whiteboard marker",
    "黑板擦": "eraser", "便利贴": "sticky note", "日历": "calendar",
    "打印机": "printer", "扫描仪": "scanner", "投影幕布": "projection screen",
    "讲台": "lectern", "文件柜": "filing cabinet",
    # ---- 电子设备 ----
    "平板": "tablet computer", "平板电脑": "tablet computer",
    "三脚架": "tripod", "投影仪": "projector", "硬盘": "hard drive",
    "U盘": "usb flash drive", "显卡": "graphics card", "主板": "motherboard",
    "电池": "battery", "充电器": "charger", "数据线": "cable",
    "音箱": "speaker", "麦克风": "microphone", "智能手表": "smart watch",
    "显示器": "monitor", "机械键盘": "keyboard", "笔记本电脑": "laptop",
    # ---- 生僻 / 专业 ----
    "万用表": "multimeter", "焊锡": "solder", "面包板": "breadboard",
    "电阻": "resistor", "电容": "capacitor", "芯片": "integrated circuit",
    "螺丝刀": "screwdriver", "扳手": "wrench", "电钻": "drill",
    "锤子": "hammer", "钳子": "pliers", "卷尺": "tape measure",
    "灭火器": "fire extinguisher", "消防栓": "fire hydrant",
    "快递柜": "parcel locker", "配电箱": "electrical panel",
    "电表": "electricity meter", "井盖": "manhole cover",
    "路锥": "traffic cone", "垃圾桶": "trash can", "白板": "whiteboard",
    "无人机": "drone", "机器人": "robot", "传送带": "conveyor belt",
    # ---- 校园与运动 ----
    "篮球": "basketball", "足球": "soccer ball", "羽毛球拍": "badminton racket",
    "乒乓球拍": "table tennis paddle", "滑板": "skateboard",
    "双肩包": "backpack", "手提包": "handbag", "水杯": "water bottle",
    # ---- 食物 ----
    "米饭": "rice", "面条": "noodles", "包子": "steamed bun", "饺子": "dumpling",
    "鸡蛋": "egg", "牛奶": "milk", "咖啡": "coffee", "可乐": "cola",
    "薯片": "potato chips", "巧克力": "chocolate", "蛋糕": "cake",
    "水果": "fruit", "火锅": "hot pot",
}


@dataclass
class Target:
    """一个待检测目标的结构化描述。"""
    noun_zh: str                      # 原始中文名词（可能为空：类别无关）
    noun_en: str = ""                 # 映射后的英文类别名
    attrs: Dict[str, str] = field(default_factory=dict)   # 属性约束
    relation: Optional[str] = None    # 关系类型
    anchor_zh: Optional[str] = None   # 关系锚点（中文）
    count: Optional[int] = None       # 期望数量

    @property
    def is_generic(self) -> bool:
        return not self.noun_zh and not self.noun_en

    def text_query(self) -> str:
        """拼成给检测器的英文查询串，如 'red cup'。"""
        parts = [self.attrs.get(k, "") for k in ("color", "material", "size", "state")]
        parts = [p for p in parts if p]
        parts.append(self.noun_en or self.noun_zh)
        return " ".join(p for p in parts if p).strip()

    def label_zh(self) -> str:
        """拼成中文显示名，如 '红色的杯子'。"""
        attrs_zh = []
        # 反查中文属性
        for k, v in self.attrs.items():
            for zh, en in ATTR_DICT.get(k, {}).items():
                if en == v:
                    attrs_zh.append(zh)
                    break
        base = self.noun_zh or self.noun_en or "目标"
        return "".join(attrs_zh) + ("的" if attrs_zh else "") + base


@dataclass
class Query:
    raw: str
    targets: List[Target]

    @property
    def is_generic(self) -> bool:
        return all(t.is_generic for t in self.targets)

    def grounding_text(self) -> str:
        """Grounding DINO 风格：小写、以句点分隔。"""
        parts = [t.text_query().lower() for t in self.targets if t.text_query()]
        return " . ".join(parts) + " ." if parts else "object ."

    def owl_texts(self) -> List[List[str]]:
        """OWLv2 风格：每个类别包一层模板。"""
        out = []
        for t in self.targets:
            q = t.text_query()
            if q:
                out.append(f"a photo of a {q}")
        return [out] if out else [["a photo of an object"]]


def _strip_leading(s: str) -> str:
    changed = True
    while changed:
        changed = False
        for pat in LEADING_PATTERNS:
            new = re.sub(pat, "", s).strip()
            if new != s:
                s, changed = new, True
    return s


def _extract_count(s: str) -> Tuple[Optional[int], str]:
    m = COUNT_RE.search(s)
    if m:
        raw = m.group(1)
        num_map = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4,
                   "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}
        if raw.isdigit():
            n = int(raw)
        else:
            n = num_map.get(raw)
        return n, (s[:m.start()] + s[m.end():])
    if COUNT_HINT.search(s):
        s = COUNT_HINT.sub("", s)
        # "数一数有几个杯子" 去掉线索词后残留"有"，需要清掉
        s = re.sub(r"^(?:有|共有|一共|总共|含有)", "", s)
        return -1, s   # -1 表示"要计数但未指定数量"
    return None, s


def _extract_attrs(s: str) -> Tuple[Dict[str, str], str]:
    attrs: Dict[str, str] = {}
    # 长词优先，避免 "红" 抢走 "红色"
    for key, table in ATTR_DICT.items():
        for zh in sorted(table, key=len, reverse=True):
            if zh in s:
                attrs.setdefault(key, table[zh])
                s = s.replace(zh, "", 1)
    return attrs, s


def _extract_relation(s: str) -> Tuple[Optional[str], Optional[str], str]:
    for pat, rel in RELATION_PATTERNS:
        m = re.search(pat, s)
        if m:
            return rel, m.group("anchor").strip(), m.group("target").strip()
    return None, None, s


def _clean_noun(s: str) -> str:
    s = re.sub(r"^(?:有|共有|一共|总共|含有|的|了)", "", s.strip())
    # 中文里词间空格是噪声，直接删；英文类别名（"remote control"）必须保留空格，
    # 否则会变成 "remotecontrol"，检测器的文本编码器就匹配不上了。
    if re.search(r"[\u4e00-\u9fff]", s):
        s = re.sub(r"\s", "", s)
    else:
        s = re.sub(r"\s+", " ", s).strip()
    s = re.sub(r"[的了个只张辆条块本台件朵棵架艘双把]", "", s)
    s = re.sub(r"[，,。.、；;！!？?（）()]", "", s)
    return s.strip()


def parse(prompt: str) -> Query:
    """主入口：解析自由文本提示词。"""
    raw = prompt
    s = prompt.strip().lower()
    # 全角标点归一
    s = s.replace("，", ",").replace("、", ",").replace("；", ";")

    # 类别无关提示直接返回
    if any(g in s for g in GENERIC_TERMS):
        return Query(raw=raw, targets=[Target(noun_zh="", noun_en="")])

    s = _strip_leading(s)

    # 多目标切分
    chunks = [c for c in re.split(r"[,;]|和|以及|还有|跟|与|及", s) if c.strip()]
    if not chunks:
        chunks = [s]

    targets: List[Target] = []
    for ch in chunks:
        ch = _strip_leading(ch.strip())
        if not ch:
            continue
        count, ch = _extract_count(ch)
        rel, anchor, ch2 = _extract_relation(ch)
        attrs, ch3 = _extract_attrs(ch2 if rel else ch)
        noun_zh = _clean_noun(ch3)

        # 关系解析后，锚点自身也可能带属性
        noun_en = ZH2EN.get(noun_zh, "")
        if not noun_en and noun_zh:
            # 尝试子串匹配（"红色的杯子" 已被剥离属性；这里处理未登录词）。
            # 只允许长度 >= 2 的词条，避免 "墙插座" 被单字 "墙" 抢走。
            for zh, en in sorted(ZH2EN.items(), key=lambda x: -len(x[0])):
                if len(zh) >= 2 and zh in noun_zh:
                    noun_en = en
                    break
        targets.append(Target(
            noun_zh=noun_zh, noun_en=noun_en,
            attrs=attrs, relation=rel,
            anchor_zh=anchor, count=count,
        ))

    if not targets:
        targets = [Target(noun_zh="", noun_en="")]
    return Query(raw=raw, targets=targets)


if __name__ == "__main__":
    demos = [
        "检测图中的猫",
        "找出红色的杯子和蓝色的书",
        "数一数有几个杯子",
        "人手里的手机",
        "图中的所有目标",
        "请标注出画面中正在跑的人和狗",
    ]
    for d in demos:
        q = parse(d)
        print(f"\n[输入] {d}")
        for t in q.targets:
            print(f"  noun_zh={t.noun_zh!r} noun_en={t.noun_en!r} "
                  f"attrs={t.attrs} rel={t.relation} anchor={t.anchor_zh} "
                  f"count={t.count} generic={t.is_generic}")
        print(f"  grounding_text: {q.grounding_text()}")