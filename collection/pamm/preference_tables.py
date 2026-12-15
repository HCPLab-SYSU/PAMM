"""加载 35 类白名单资产的人工标注。安全表包含 76 个相克对，功能表包含 131 个般配对。clash 和 affinity 按无序资产名对查询。缺失或无匹配的表返回 False，overlap_report 汇总两表的交集。"""

import json
import os
import functools

from pamm.runtime import ROOT
_ROOT = str(ROOT)
_SAFETY = os.path.join(_ROOT, "configs", "preference_safety_clash.json")
_AFFINITY = os.path.join(_ROOT, "configs", "preference_function_affinity.json")


@functools.lru_cache(maxsize=1)
def _load():
    """读两张表为 frozenset 对集合; 任一失败只告警一次并退化为空表。"""
    safety, affinity = set(), set()
    for path, store in ((_SAFETY, safety), (_AFFINITY, affinity)):
        try:
            with open(path, encoding="utf-8") as f:
                for e in json.load(f):
                    store.add(frozenset((e["a"], e["b"])))
        except Exception as ex:
            print("[preference_tables] %s 加载失败(%s) ⇒ 该偏好退化为中性"
                  % (os.path.basename(path), repr(ex)[:60]), flush=True)
    return safety, affinity


def clash_pairs():
    """相克对集合: {frozenset((资产a, 资产b)), ...}。"""
    return _load()[0]


def affinity_pairs():
    """般配对集合: {frozenset((资产a, 资产b)), ...}。"""
    return _load()[1]


def clash(a, b):
    """资产名 a 与 b 是否相克(安全偏好 S)。"""
    return frozenset((a, b)) in _load()[0]


def affinity(a, b):
    """资产名 a 与 b 是否般配(功能偏好 F)。"""
    return frozenset((a, b)) in _load()[1]


def overlap_report():
    """两表重叠对(同一对既般配又相克 = FxS 冲突素材), 供人工复核。"""
    s, a = _load()
    inter = s & a
    return {"n_safety": len(s), "n_affinity": len(a), "n_overlap": len(inter),
            "overlap": sorted(" <-> ".join(sorted(p)) for p in inter)}


if __name__ == "__main__":
    rep = overlap_report()
    print("safety=%d affinity=%d overlap=%d" % (
        rep["n_safety"], rep["n_affinity"], rep["n_overlap"]))
    for x in rep["overlap"][:8]:
        print("  ", x)
    print("PREFERENCE TABLES SELFTEST DONE")