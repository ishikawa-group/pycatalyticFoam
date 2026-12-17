"""OpenSMOKE++ 前処理済み XML（kinetics.xml / kinetics.surface.xml）の読み込み。

上流の XML は boost::property_tree（rapidxml）で読まれる前提で書かれており、
閉じタグの名前が開きタグと一致しない箇所がある（例：`<UBIReverse> ... </UBIreverse>`）。
標準の `xml.etree` はこれを拒否するため、閉じタグは名前を見ずに直近の開きタグを閉じる
（rapidxml の既定動作と同じ）小さな読み取り器を使う。
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from pathlib import Path

_TAG = re.compile(r"<(/?)([A-Za-z_][\w.\-]*)([^>]*?)(/?)>|<\?.*?\?>|<!--.*?-->", re.DOTALL)
_ATTR = re.compile(r'([\w\-.]+)\s*=\s*"([^"]*)"')


@dataclass
class XmlNode:
    """XML 要素。`text` は子要素を除いた本文（数値列などはここに入る）。"""

    tag: str
    attrs: dict = field(default_factory=dict)
    text: str = ""
    children: list = field(default_factory=list)

    def child(self, name: str) -> XmlNode:
        for c in self.children:
            if c.tag == name:
                return c
        raise KeyError(f"<{self.tag}> に子要素 <{name}> がない")

    def find(self, name: str) -> XmlNode | None:
        for c in self.children:
            if c.tag == name:
                return c
        return None

    def children_named(self, name: str) -> list:
        return [c for c in self.children if c.tag == name]

    def get(self, path: str) -> XmlNode:
        """'A.B.C' 形式で子孫をたどる。"""
        node = self
        for part in path.split("."):
            node = node.child(part)
        return node

    def tokens(self) -> list:
        return self.text.split()


def parse_xml_text(text: str) -> XmlNode:
    root = XmlNode(tag="#document")
    stack = [root]
    pos = 0
    for m in _TAG.finditer(text):
        # 直前のタグとの間の本文を現在の要素へ追加する
        stack[-1].text += text[pos : m.start()]
        pos = m.end()
        if m.group(2) is None:  # 宣言・コメント
            continue
        closing, name, attr_text, self_closing = m.group(1), m.group(2), m.group(3), m.group(4)
        if closing:
            if len(stack) > 1:
                stack.pop()
            continue
        node = XmlNode(tag=name, attrs=dict(_ATTR.findall(attr_text or "")))
        stack[-1].children.append(node)
        if not self_closing:
            stack.append(node)
    stack[-1].text += text[pos:]
    return root


def read_xml(path: str | Path) -> XmlNode:
    """ファイルを読み、ルート要素（通常 `<opensmoke>`）を返す。"""
    doc = parse_xml_text(Path(path).read_text())
    elements = [c for c in doc.children]
    if len(elements) != 1:
        raise ValueError(f"{path}: ルート要素が 1 つではない")
    return elements[0]


class TokenStream:
    """空白区切りの数値列を先頭から順に読む（C++ の `stream >> dummy` に相当）。"""

    def __init__(self, text: str):
        self._tokens = text.split()
        self._i = 0

    def next(self) -> str:
        if self._i >= len(self._tokens):
            raise ValueError("数値列が途中で終わった")
        tok = self._tokens[self._i]
        self._i += 1
        return tok

    def int(self) -> int:
        return int(float(self.next()))

    def float(self) -> float:
        return float(self.next())

    def bool(self) -> bool:
        return bool(int(float(self.next())))

    def vector_int(self) -> list:
        """OpenSMOKE の OPENSMOKE_FORMATTED_FILE 形式（要素数 → 値）の整数ベクトル。"""
        n = self.int()
        return [self.int() for _ in range(n)]

    def vector_float(self) -> list:
        n = self.int()
        return [self.float() for _ in range(n)]

    def remaining(self) -> int:
        return len(self._tokens) - self._i
