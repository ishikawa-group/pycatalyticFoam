"""OpenFOAM 形式ファイル（辞書・場・polyMesh）の読み書き。

対応範囲：
- ASCII / binary（``FoamFile.format``）。binary の配列は ``arch`` の ``label=32|64``・``scalar=64`` に従う。
- 辞書：入れ子、``$var`` 展開（同一階層と親階層、``$a.b`` 形式）、``#include``、``#calc``（四則演算のみ）、
  未対応の指示は拒否する。キーに正規表現（``"(rho|rhoFinal)"``）を使える。
- 語の中の括弧（``div(phi,U)``）は OpenFOAM と同じく、括弧が釣り合っていれば 1 語として読む。

値の表現：
- 部分辞書は ``FoamDict``（``dict`` の派生）。
- 1 エントリの値は、トークンが 1 個ならそのもの、複数なら ``list``。
- 数値の一様リスト（``nonuniform List<scalar> N (...)``）や polyMesh の配列は ``numpy.ndarray``。
- 次元 ``[0 1 -1 0 0 0 0]`` は ``Dimensions``（中身を保持するだけ）。
"""

from __future__ import annotations

import os
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

__all__ = [
    "Dimensions",
    "FoamDict",
    "Word",
    "format_value",
    "parse_foam_text",
    "read_foam_file",
    "write_foam_file",
]

_PUNCT = set(b"{};()[]")
_WS = set(b" \t\r\n\f\v")


class Word(str):
    """クォートされていない語（キーワードや ``uniform`` 等）。文字列と区別するための印。"""


@dataclass
class Dimensions:
    """``[0 1 -1 0 0 0 0]`` などの次元指定。中身はトークン列のまま保持する。"""

    tokens: list

    def __repr__(self) -> str:  # pragma: no cover - 表示用
        return "[" + " ".join(str(t) for t in self.tokens) + "]"


class FoamDict(dict):
    """OpenFOAM の辞書。正規表現キーによる検索（後に定義されたものを優先）を持つ。"""

    def lookup(self, key: str, default: Any = KeyError) -> Any:
        if key in self:
            return self[key]
        for k in reversed(list(self.keys())):
            if isinstance(k, str) and len(k) > 1 and k.startswith('"') and k.endswith('"'):
                if re.fullmatch(k[1:-1], key):
                    return self[k]
        if default is KeyError:
            raise KeyError(key)
        return default

    def get_path(self, path: str, default: Any = KeyError) -> Any:
        """``"PIMPLE/nCorrectors"`` のように ``/`` 区切りで入れ子をたどる。"""
        node: Any = self
        for part in path.split("/"):
            if not isinstance(node, FoamDict):
                if default is KeyError:
                    raise KeyError(path)
                return default
            try:
                node = node.lookup(part)
            except KeyError:
                if default is KeyError:
                    raise
                return default
        return node


# --------------------------------------------------------------------------------------
# トークナイザ
# --------------------------------------------------------------------------------------


class _Lexer:
    def __init__(self, data: bytes, path: Path | None = None):
        self.data = data
        self.pos = 0
        self.n = len(data)
        self.path = path

    def error(self, msg: str) -> Exception:
        line = self.data.count(b"\n", 0, self.pos) + 1
        where = f"{self.path}:{line}" if self.path else f"line {line}"
        return ValueError(f"{where}: {msg}")

    def skip_ws(self) -> None:
        d, n = self.data, self.n
        while self.pos < n:
            c = d[self.pos]
            if c in _WS:
                self.pos += 1
            elif c == 0x2F and self.pos + 1 < n and d[self.pos + 1] == 0x2F:  # //
                j = d.find(b"\n", self.pos)
                self.pos = n if j < 0 else j + 1
            elif c == 0x2F and self.pos + 1 < n and d[self.pos + 1] == 0x2A:  # /*
                j = d.find(b"*/", self.pos + 2)
                self.pos = n if j < 0 else j + 2
            else:
                break

    def peek(self) -> int | None:
        self.skip_ws()
        return self.data[self.pos] if self.pos < self.n else None

    def next_token(self):
        """次のトークンを返す。種類は (kind, value)。kind: punct/string/word/number/eof。"""
        self.skip_ws()
        if self.pos >= self.n:
            return ("eof", None)
        d = self.data
        c = d[self.pos]
        if c in _PUNCT:
            self.pos += 1
            return ("punct", chr(c))
        if c == 0x22:  # "
            j = self.pos + 1
            while j < self.n:
                if d[j] == 0x5C:  # backslash
                    j += 2
                    continue
                if d[j] == 0x22:
                    break
                j += 1
            s = d[self.pos + 1 : j].decode("utf-8", errors="replace")
            self.pos = j + 1
            return ("string", s)
        # 語：空白・; { } で終わる。括弧は釣り合っている間だけ語に含める
        start = self.pos
        depth = 0
        j = self.pos
        while j < self.n:
            ch = d[j]
            if ch in _WS or ch in (0x3B, 0x7B, 0x7D):  # ; { }
                break
            if ch == 0x28:  # (
                if j == start:
                    break
                depth += 1
            elif ch == 0x29:  # )
                if depth == 0:
                    break
                depth -= 1
            elif depth == 0 and (ch in (0x5B, 0x5D) or (ch == 0x2F and j + 1 < self.n and d[j + 1] in (0x2F, 0x2A))):
                # [ ] またはコメント開始で単語を終える
                break
            j += 1
        if j == start:
            raise self.error(f"unexpected character {chr(c)!r}")
        text = d[start:j].decode("utf-8", errors="replace")
        self.pos = j
        num = _to_number(text)
        if num is not None:
            return ("number", num)
        return ("word", Word(text))


_INT_RE = re.compile(r"[+-]?\d+\Z")
_FLOAT_RE = re.compile(r"[+-]?(\d+\.?\d*([eE][+-]?\d+)?|\.\d+([eE][+-]?\d+)?|inf|nan)\Z", re.IGNORECASE)


def _to_number(text: str):
    if _INT_RE.match(text):
        return int(text)
    if _FLOAT_RE.match(text):
        return float(text)
    return None


# --------------------------------------------------------------------------------------
# パーサ
# --------------------------------------------------------------------------------------


@dataclass
class _Format:
    binary: bool = False
    label_bytes: int = 4
    scalar_bytes: int = 8


_LIST_TYPE_NCMPT = {
    "scalar": 1,
    "vector": 3,
    "tensor": 9,
    "symmTensor": 6,
    "sphericalTensor": 1,
    "label": 1,
    "bool": 1,
}


class _Parser:
    def __init__(self, lexer: _Lexer, fmt: _Format, base_dir: Path | None):
        self.lx = lexer
        self.fmt = fmt
        self.base_dir = base_dir

    # ---- 辞書 ----
    def parse_dict_body(self, parent_scopes: list[FoamDict], terminator: str | None) -> FoamDict:
        result = FoamDict()
        scopes = parent_scopes + [result]
        while True:
            kind, val = self.lx.next_token()
            if kind == "eof":
                if terminator is not None:
                    raise self.lx.error("unexpected end of file in dictionary")
                return result
            if kind == "punct" and val == terminator:
                return result
            if kind == "punct" and val == ";":
                continue
            if kind == "word" and val.startswith("#"):
                self._directive(val, result, scopes)
                continue
            if kind == "word" and val.startswith("$"):
                # 辞書・エントリの取り込み（例：pFinal { $p; relTol 0; }）
                ref = self._resolve_variable(val[1:], scopes)
                if isinstance(ref, FoamDict):
                    for k, v in ref.items():
                        result[k] = _deepcopy(v)
                self._expect_optional(";")
                continue
            if kind not in ("word", "string", "number"):
                raise self.lx.error(f"unexpected token {val!r} where a keyword was expected")
            key = val if kind != "string" else f'"{val}"'
            key = str(key)
            nxt = self.lx.peek()
            if nxt == 0x7B:  # {
                self.lx.next_token()
                sub = self.parse_dict_body(scopes, "}")
                if key in result and isinstance(result[key], FoamDict):
                    result[key].update(sub)
                else:
                    result[key] = sub
            else:
                result[key] = self.parse_entry_value(scopes)
        # unreachable

    def _expect_optional(self, punct: str) -> None:
        if self.lx.peek() == ord(punct):
            self.lx.next_token()

    def _directive(self, name: str, result: FoamDict, scopes: list[FoamDict]) -> None:
        if name in ("#include", "#includeIfPresent", "#sinclude"):
            _kind, fname = self.lx.next_token()
            path = Path(os.path.expandvars(str(fname)))
            if not path.is_absolute() and self.base_dir is not None:
                path = self.base_dir / path
            if not path.exists():
                if name == "#include":
                    raise self.lx.error(f"#include file not found: {path}")
                return
            data = path.read_bytes()
            lx = _Lexer(data, path)
            sub = _Parser(lx, self.fmt, path.parent)
            inc = sub.parse_dict_body(scopes[:-1] + [result], None)
            # FoamFile ヘッダーは取り込まない
            inc.pop("FoamFile", None)
            result.update(inc)
        else:
            raise self.lx.error(f"unsupported directive {name}")

    def _resolve_variable(self, name: str, scopes: list[FoamDict]):
        name = name.strip("{}")
        if name.startswith(":"):
            parts = name[1:].split(".")
            node: Any = scopes[0]
        else:
            parts = name.split(".")
            node = None
            for sc in reversed(scopes):
                if parts[0] in sc:
                    node = sc
                    break
            if node is None:
                raise self.lx.error(f"undefined variable ${name}")
        for p in parts:
            node = node.lookup(p)
        return node

    # ---- エントリの値 ----
    def parse_entry_value(self, scopes: list[FoamDict]):
        items: list = []
        while True:
            c = self.lx.peek()
            if c is None:
                break
            if c == 0x3B:  # ;
                self.lx.next_token()
                break
            if c == 0x7D:  # } （; を省略した最後のエントリ）
                break
            items.append(self.parse_item(scopes, items))
        items = self._post_process(items)
        if len(items) == 1:
            return items[0]
        return items

    def _post_process(self, items: list) -> list:
        # "uniform" / "nonuniform" の後の値を結合しない（そのまま並べる）
        return items

    def parse_item(self, scopes: list[FoamDict], previous: list):
        kind, val = self.lx.next_token()
        if kind == "punct":
            if val == "(":
                return self._parse_list(scopes, count=None, elem_type=None)
            if val == "[":
                toks = []
                while True:
                    k, v = self.lx.next_token()
                    if k == "punct" and v == "]":
                        break
                    if k == "eof":
                        raise self.lx.error("unterminated dimension set")
                    toks.append(v)
                return Dimensions(toks)
            if val == "{":
                return self.parse_dict_body(scopes, "}")
            raise self.lx.error(f"unexpected {val!r}")
        if kind == "word":
            if val.startswith("$"):
                return _deepcopy(self._resolve_variable(val[1:], scopes))
            if val == "#calc":
                k, expr = self.lx.next_token()
                return self._calc(str(expr), scopes)
            nxt = self.lx.peek()
            typed = val.startswith("List<") or (
                val.endswith("List") and nxt is not None and (chr(nxt).isdigit() or nxt == 0x28)
            )
            if typed:
                # 型付きリスト：List<scalar> N (...) / labelList N (...)
                elem = val[5:-1] if val.startswith("List<") else val[:-4]
                c = self.lx.peek()
                count = None
                if c is not None and chr(c).isdigit():
                    k0, count = self.lx.next_token()
                    if k0 == "word":
                        # "1(wall)" のように数と括弧が 1 語になった短いリスト
                        mm = re.fullmatch(r"(\d+)\((.*)\)", str(count))
                        if mm is None:
                            raise self.lx.error("malformed typed list")
                        return [Word(x) for x in mm.group(2).split()]
                k, v = self.lx.next_token()
                if k == "punct" and v == "(":
                    return self._parse_list(scopes, count=count, elem_type=elem)
                if k == "punct" and v == "{":
                    # N{value} の一様リスト
                    _k2, uv = self.lx.next_token()
                    self.lx.next_token()  # }
                    return np.full(count, uv)
                raise self.lx.error("malformed typed list")
            return val
        if kind == "number":
            # N ( ... ) や N{v} の形式
            if isinstance(val, int):
                c = self.lx.peek()
                if c == 0x28:  # (
                    self.lx.next_token()
                    return self._parse_list(scopes, count=val, elem_type=None)
                if c == 0x7B:  # {
                    self.lx.next_token()
                    _k2, uv = self.lx.next_token()
                    self.lx.next_token()
                    return np.full(val, uv)
            return val
        return val  # string

    def _parse_list(self, scopes, count: int | None, elem_type: str | None):
        """'(' の直後から ')' までを読む。数値だけのリストは numpy で一括変換する。"""
        if self.fmt.binary and count is not None and elem_type is not None:
            return self._read_binary_list(count, elem_type)
        if self.fmt.binary and count is not None and elem_type is None and count > 0:
            # 型名なしの binary リスト（polyMesh の labelList 等）は呼び出し側で型を指定して読む
            pass
        start = self.lx.pos
        fast = self._try_fast_numeric_list(start, count)
        if fast is not None:
            return fast
        items = []
        while True:
            c = self.lx.peek()
            if c is None:
                raise self.lx.error("unterminated list")
            if c == 0x29:  # )
                self.lx.next_token()
                break
            items.append(self.parse_item(scopes, items))
        return items

    def _try_fast_numeric_list(self, start: int, count: int | None):
        d = self.lx.data
        end = _matching_paren(d, start)
        if end < 0:
            return None
        chunk = d[start:end]
        # コメントや語を含むなら一般の経路で読む
        if re.search(rb"[A-DF-Za-df-z_\"{};$#/]", chunk):
            return None
        stripped = chunk.strip()
        if not stripped:
            self.lx.pos = end + 1
            return np.zeros(0) if count is not None else []
        if stripped[:1] == b"(":
            # ベクトル等：(x y z) の並び
            body = chunk.replace(b"(", b" ").replace(b")", b" ")
            arr = np.array(body.split(), dtype=float)
            n = count if count is not None else stripped.count(b"(")
            if n == 0 or arr.size % n != 0:
                return None
            self.lx.pos = end + 1
            return arr.reshape(n, arr.size // n)
        if re.search(rb"\d\s*\(", chunk):
            # face リスト：4(0 1 2 3) の並び
            faces = [
                np.array(m.group(2).split(), dtype=np.int64)
                for m in re.finditer(rb"(\d+)\s*\(([^)]*)\)", chunk)
            ]
            self.lx.pos = end + 1
            return faces
        arr = np.array(stripped.split(), dtype=float)
        if count is not None and arr.size != count:
            return None
        if np.all(np.mod(arr, 1) == 0) and not re.search(rb"[.eE]", chunk):
            arr = arr.astype(np.int64)
        self.lx.pos = end + 1
        return arr

    def _read_binary_list(self, count: int, elem_type: str):
        ncmpt = _LIST_TYPE_NCMPT.get(elem_type)
        if ncmpt is None:
            raise self.lx.error(f"unsupported binary list type {elem_type}")
        if elem_type in ("label",):
            dtype = np.int32 if self.fmt.label_bytes == 4 else np.int64
        elif elem_type == "bool":
            dtype = np.uint8
        else:
            dtype = np.float64 if self.fmt.scalar_bytes == 8 else np.float32
        nbytes = count * ncmpt * np.dtype(dtype).itemsize
        start = self.lx.pos  # '(' の直後
        raw = self.lx.data[start : start + nbytes]
        if len(raw) != nbytes:
            raise self.lx.error("binary list truncated")
        arr = np.frombuffer(raw, dtype=dtype).copy()
        self.lx.pos = start + nbytes
        k, v = self.lx.next_token()
        if not (k == "punct" and v == ")"):
            raise self.lx.error("binary list not terminated by ')'")
        if ncmpt > 1:
            arr = arr.reshape(count, ncmpt)
        return arr.astype(np.float64) if dtype in (np.float32,) else arr

    def _calc(self, expr: str, scopes: list[FoamDict]):
        def repl(m: re.Match) -> str:
            v = self._resolve_variable(m.group(1), scopes)
            return f"({v})"

        text = re.sub(r"\$([A-Za-z_][A-Za-z0-9_.:]*)", repl, expr)
        if not re.fullmatch(r"[0-9eE+\-*/(). \t]*", text):
            raise self.lx.error(f"#calc supports arithmetic only: {expr!r}")
        return eval(text, {"__builtins__": {}}, {})


def _matching_paren(d: bytes, start: int) -> int:
    """d[start-1] == '(' に対応する ')' の位置。"""
    depth = 1
    i = start
    n = len(d)
    find_open = d.find
    while i < n:
        j_open = find_open(b"(", i)
        j_close = find_open(b")", i)
        if j_close < 0:
            return -1
        if 0 <= j_open < j_close:
            depth += 1
            i = j_open + 1
        else:
            depth -= 1
            if depth == 0:
                return j_close
            i = j_close + 1
    return -1


def _deepcopy(v):
    if isinstance(v, FoamDict):
        out = FoamDict()
        for k, x in v.items():
            out[k] = _deepcopy(x)
        return out
    if isinstance(v, list):
        return [_deepcopy(x) for x in v]
    if isinstance(v, np.ndarray):
        return v.copy()
    return v


def _format_from_header(header: FoamDict | None) -> _Format:
    fmt = _Format()
    if header is None:
        return fmt
    fmt.binary = str(header.get("format", "ascii")) == "binary"
    arch = str(header.get("arch", ""))
    m = re.search(r"label=(\d+)", arch)
    if m:
        fmt.label_bytes = int(m.group(1)) // 8
    m = re.search(r"scalar=(\d+)", arch)
    if m:
        fmt.scalar_bytes = int(m.group(1)) // 8
    return fmt


def parse_foam_text(text: str | bytes, base_dir: str | Path | None = None) -> FoamDict:
    """文字列を辞書として読む（テスト・小さな辞書用）。"""
    data = text.encode() if isinstance(text, str) else text
    lx = _Lexer(data)
    p = _Parser(lx, _Format(), Path(base_dir) if base_dir else None)
    return p.parse_dict_body([], None)


def read_foam_file(path: str | Path, list_type: str | None = None):
    """OpenFOAM ファイルを読む。

    Parameters
    ----------
    path : ファイル（``.gz`` 可）。
    list_type : polyMesh のようにファイル全体が 1 つのリストである場合の要素型
        （``"vector"``・``"label"``・``"face"``・``"faceCompact"``）。None なら辞書として読む。

    Returns
    -------
    (header, content)。content は辞書なら ``FoamDict``、リストなら ``numpy.ndarray`` または face のリスト。
    """
    path = Path(path)
    if not path.exists() and Path(str(path) + ".gz").exists():
        path = Path(str(path) + ".gz")
    data = path.read_bytes()
    if path.suffix == ".gz":
        import gzip

        data = gzip.decompress(data)
    lx = _Lexer(data, path)
    # ヘッダー
    header = None
    save = lx.pos
    kind, val = lx.next_token()
    if kind == "word" and val == "FoamFile":
        lx.next_token()  # {
        header = _Parser(lx, _Format(), path.parent).parse_dict_body([], "}")
    else:
        lx.pos = save
    fmt = _format_from_header(header)
    parser = _Parser(lx, fmt, path.parent)
    if list_type == "face" and header is not None and str(header.get("class", "")) == "faceCompactList":
        list_type = "faceCompact"
    if list_type is None:
        body = parser.parse_dict_body([], None)
        return header, body
    return header, _read_toplevel_list(parser, fmt, list_type)


def _read_toplevel_list(parser: _Parser, fmt: _Format, list_type: str):
    lx = parser.lx
    if list_type == "boundary":
        # polyMesh/boundary：N ( name { ... } ... )
        k, count = lx.next_token()
        lx.next_token()  # (
        patches = []
        while True:
            k, v = lx.next_token()
            if k == "punct" and v == ")":
                break
            lx.next_token()  # {
            patches.append((str(v), parser.parse_dict_body([], "}")))
        return patches
    if list_type == "faceCompact" or (list_type == "face" and fmt.binary):
        # faceCompactList：offsets（N+1）と連結した点番号
        k, n_off = lx.next_token()
        lx.next_token()  # (
        if fmt.binary:
            offsets = parser._read_binary_list(n_off, "label")
        else:
            offsets = parser._parse_list([], n_off, None)
        k, n_lab = lx.next_token()
        lx.next_token()
        if fmt.binary:
            labels = parser._read_binary_list(n_lab, "label")
        else:
            labels = parser._parse_list([], n_lab, None)
        offsets = np.asarray(offsets, dtype=np.int64)
        labels = np.asarray(labels, dtype=np.int64)
        return [labels[offsets[i] : offsets[i + 1]] for i in range(len(offsets) - 1)]
    k, count = lx.next_token()
    if k != "number":
        raise lx.error("expected list size")
    k, v = lx.next_token()
    if not (k == "punct" and v == "("):
        if k == "punct" and v == "{":
            _k2, uv = lx.next_token()
            return np.full(count, uv)
        raise lx.error("expected '('")
    if fmt.binary:
        elem = {"vector": "vector", "label": "label", "scalar": "scalar"}[list_type]
        return parser._read_binary_list(count, elem)
    out = parser._parse_list([], count, None)
    if list_type == "label":
        return np.asarray(out, dtype=np.int64).reshape(-1)
    if list_type == "vector":
        return np.asarray(out, dtype=np.float64).reshape(count, 3)
    return out


# --------------------------------------------------------------------------------------
# 書き出し
# --------------------------------------------------------------------------------------

_BANNER = """/*--------------------------------*- C++ -*----------------------------------*\\
  =========                 |
  \\\\      /  F ield         | pycatalyticFoam (PyTorch port of catalyticFoam)
   \\\\    /   O peration     | File format compatible with OpenFOAM
    \\\\  /    A nd           |
     \\\\/     M anipulation  |
\\*---------------------------------------------------------------------------*/
"""


def format_value(v, indent: int = 0) -> str:
    """値を OpenFOAM の書式に変換する。"""
    pad = " " * indent
    if isinstance(v, (FoamDict, dict)):
        lines = ["", pad + "{"]
        for k, x in v.items():
            lines.append(_format_entry(k, x, indent + 4))
        lines.append(pad + "}")
        return "\n".join(lines)
    if isinstance(v, Dimensions):
        return "[" + " ".join(str(t) for t in v.tokens) + "]"
    if isinstance(v, bool):
        return "true" if v else "false"
    if isinstance(v, (int, np.integer)):
        return str(int(v))
    if isinstance(v, (float, np.floating)):
        return _fmt_float(float(v))
    if isinstance(v, Word):
        return str(v)
    if isinstance(v, str):
        return v
    if isinstance(v, np.ndarray):
        return _format_array(v)
    if isinstance(v, (list, tuple)):
        return "(" + " ".join(format_value(x) for x in v) + ")"
    return str(v)


def _fmt_float(x: float) -> str:
    return repr(float(x)) if np.isfinite(x) else ("inf" if x > 0 else "-inf")


def _format_array(a: np.ndarray) -> str:
    if a.ndim == 1:
        body = "\n".join(_fmt_float(x) if a.dtype.kind == "f" else str(int(x)) for x in a)
    else:
        body = "\n".join("(" + " ".join(_fmt_float(x) for x in row) + ")" for row in a)
    return f"\n{a.shape[0]}\n(\n{body}\n)\n"


def _format_entry(k, v, indent: int) -> str:
    pad = " " * indent
    if isinstance(v, (FoamDict, dict)):
        return pad + str(k) + format_value(v, indent)
    if isinstance(v, list) and not isinstance(v, np.ndarray):
        body = " ".join(format_value(x, indent) for x in v)
    else:
        body = format_value(v, indent)
    return f"{pad}{k!s:<16}{body};"


def write_foam_file(path: str | Path, foam_class: str, obj_name: str, content: dict, location: str | None = None) -> None:
    """ASCII の OpenFOAM ファイルを書く。content の各エントリを順に書き出す。"""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    lines = [_BANNER, "FoamFile", "{", "    format      ascii;", f"    class       {foam_class};"]
    if location is not None:
        lines.append(f'    location    "{location}";')
    lines += [f"    object      {obj_name};", "}", "// " + "* " * 37, ""]
    for k, v in content.items():
        lines.append(_format_entry(k, v, 0))
        lines.append("")
    lines.append("// " + "*" * 73)
    path.write_text("\n".join(lines) + "\n")
