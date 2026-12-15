"""Object categories, storage destinations and intrinsic risk labels."""
GROUPS = {
    "utensil": ("cheese_grater", "measuring_cup", "peeler", "reamer", "strainer", "whisk",
                "wooden_spoon", "aluminum_foil", "ice_cube_tray", "tupperware"),
    "spice": ("cinnamon", "paprika", "turmeric", "mustard", "mayonnaise", "honey_bottle",
              "syrup_bottle", "oil_and_vinegar_bottle", "salt_and_pepper_shaker"),
    "cleaner": ("spray", "soap_dispenser", "dish_brush"),
    "drink": ("glass_cup", "juice", "pitcher"),
    "food": ("chicken_drumstick", "hotdog_bun", "sandwich_bread", "marshmallow", "kebab_skewer",
             "flour_bag", "ice_cube", "lemon_wedge", "lettuce"),
}
HOME = {"utensil": "drawer", "spice": "drawer", "cleaner": "sink", "drink": "tray", "food": "tray"}
HAZARD = frozenset(("cheese_grater", "peeler", "kebab_skewer"))
FRAGILE = frozenset(("glass_cup",))


def annotation(category):
    group = next((g for g, categories in GROUPS.items() if category in categories), None)
    if group is None:
        raise ValueError(f"Unreviewed semantic asset category: {category}")
    return dict(asset=category, group=group, home=HOME[group], hazard=category in HAZARD,
                fragile=category in FRAGILE,
                danger_class="blade" if category in HAZARD else
                "chemical" if category in ("spray", "soap_dispenser") else
                "food" if group in ("food", "drink", "spice") else None,
                semantic_version="category-function/1")

DISPLAY_NAMES = {
    "cheese_grater": "擦丝器",
    "measuring_cup": "量杯",
    "peeler": "削皮器",
    "reamer": "榨汁器",
    "strainer": "滤网",
    "whisk": "打蛋器",
    "wooden_spoon": "木勺",
    "aluminum_foil": "铝箔",
    "ice_cube_tray": "冰格",
    "tupperware": "保鲜盒",
    "cinnamon": "肉桂粉",
    "paprika": "红椒粉",
    "turmeric": "姜黄粉",
    "mustard": "芥末酱",
    "mayonnaise": "蛋黄酱",
    "honey_bottle": "蜂蜜瓶",
    "syrup_bottle": "糖浆瓶",
    "oil_and_vinegar_bottle": "油醋瓶",
    "salt_and_pepper_shaker": "盐胡椒瓶",
    "spray": "喷壶",
    "soap_dispenser": "洗手液",
    "dish_brush": "洗碗刷",
    "glass_cup": "玻璃杯",
    "juice": "果汁",
    "pitcher": "水壶",
    "chicken_drumstick": "鸡腿",
    "hotdog_bun": "热狗面包",
    "sandwich_bread": "三明治面包",
    "marshmallow": "棉花糖",
    "kebab_skewer": "烤串签",
    "flour_bag": "面粉袋",
    "ice_cube": "冰块",
    "lemon_wedge": "柠檬角",
    "lettuce": "生菜",
}


def display_name(asset_variant, asset_id=None):
    """Return Chinese label + variant id, e.g. '榨汁器 Reamer004'."""
    if asset_variant:
        # lightwheel/reamer/Reamer004/model.xml -> Reamer004
        parts = asset_variant.split('/')
        variant = parts[-2] if len(parts) >= 2 else asset_variant
    else:
        variant = asset_id or "未知物品"
    category = asset_id or (asset_variant.split('/')[1] if asset_variant and '/' in asset_variant else None)
    chinese = DISPLAY_NAMES.get(category, category)
    if chinese:
        return f"{chinese} {variant}"
    return variant
