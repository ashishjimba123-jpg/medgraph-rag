"""A small, read-only Cypher engine (no external graph DB needed).

Supported: MATCH (multiple comma-separated / chained path patterns, directed or undirected, labels, inline
property maps, relationship type alternatives), WHERE (AND/OR/NOT, comparisons, IS [NOT] NULL, IN, CONTAINS,
STARTS/ENDS WITH), RETURN [DISTINCT] with aliases, count()/collect(), ORDER BY, LIMIT.
Every result row carries the exact nodes/edges that matched -> path-level evidence lineage (slide 6).
"""
import json
import re
from dataclasses import dataclass, field


class CypherError(Exception):
    def __init__(self, msg, kind="syntax", bad=None, **extra):
        super().__init__(msg)
        self.kind, self.bad, self.extra = kind, bad, extra


_TOK = re.compile(
    r"""\s*(?:(?P<s>'(?:[^'\\]|\\.)*'|"(?:[^"\\]|\\.)*")|(?P<n>\d+(?:\.\d+)?)|(?P<i>[A-Za-z_]\w*)"""
    r"""|(?P<o><-|->|<>|!=|<=|>=|[-=<>()\[\]{}:,.|*]))"""
)


def tokenize(q):
    out, pos = [], 0
    while pos < len(q):
        if not q[pos:].strip():
            break
        m = _TOK.match(q, pos)
        if not m:
            raise CypherError(f"Unexpected character near '{q[pos:pos + 10].strip()}'")
        k = m.lastgroup
        out.append((k, m.group(k), m.start(k), m.end(k)))
        pos = m.end()
    return out


@dataclass
class N:
    var: str
    labels: list
    props: dict


@dataclass
class R:
    var: str
    types: list
    props: dict
    dir: str


@dataclass
class Path:
    nodes: list = field(default_factory=list)
    rels: list = field(default_factory=list)


@dataclass
class Query:
    paths: list
    where: object
    distinct: bool
    items: list  # (expr, alias, text)
    order: list  # (expr, desc)
    limit: object


class _Parser:
    def __init__(self, q):
        self.q, self.t, self.i, self.anon = q, tokenize(q), 0, 0

    def peek(self, k=0):
        j = self.i + k
        return self.t[j] if j < len(self.t) else (None, None, len(self.q), len(self.q))

    def isop(self, v):
        t = self.peek()
        return t[0] == "o" and t[1] == v

    def iskw(self, v):
        t = self.peek()
        return t[0] == "i" and t[1].upper() == v

    def eatop(self, v):
        if self.isop(v):
            self.i += 1
            return True
        return False

    def eatkw(self, v):
        if self.iskw(v):
            self.i += 1
            return True
        return False

    def _show(self):
        return self.peek()[1] or "end of query"

    def expectop(self, v):
        if not self.eatop(v):
            raise CypherError(f"Expected '{v}' but found '{self._show()}'")

    def expectkw(self, v):
        if not self.eatkw(v):
            raise CypherError(f"Expected {v} but found '{self._show()}'")

    def ident(self):
        t = self.peek()
        if t[0] != "i":
            raise CypherError(f"Expected an identifier but found '{self._show()}'")
        self.i += 1
        return t[1]

    def literal(self):
        t = self.peek()
        self.i += 1
        if t[0] == "s":
            return re.sub(r"\\(.)", r"\1", t[1][1:-1])
        if t[0] == "n":
            return float(t[1]) if "." in t[1] else int(t[1])
        if t[0] == "o" and t[1] == "-":
            return -self.literal()
        if t[0] == "i" and t[1].upper() in ("TRUE", "FALSE"):
            return t[1].upper() == "TRUE"
        if t[0] == "i" and t[1].upper() == "NULL":
            return None
        raise CypherError(f"Expected a literal but found '{t[1] or 'end of query'}'")

    def props(self):
        out = {}
        while True:
            k = self.ident()
            self.expectop(":")
            out[k] = self.literal()
            if not self.eatop(","):
                break
        self.expectop("}")
        return out

    def node(self):
        self.expectop("(")
        var, labels, props = None, [], {}
        if self.peek()[0] == "i":
            var = self.ident()
        while self.eatop(":"):
            labels.append(self.ident())
        if self.eatop("{"):
            props = self.props()
        self.expectop(")")
        if var is None:
            self.anon += 1
            var = f"_n{self.anon}"
        return N(var, labels, props)

    def rel(self):
        left_in = self.eatop("<-")
        if not left_in:
            self.expectop("-")
        var, types, props = None, [], {}
        if self.eatop("["):
            if self.peek()[0] == "i":
                var = self.ident()
            if self.eatop(":"):
                types.append(self.ident())
                while self.eatop("|"):
                    self.eatop(":")
                    types.append(self.ident())
            if self.isop("*"):
                raise CypherError("Variable-length paths are not supported", "unsupported")
            if self.eatop("{"):
                props = self.props()
            self.expectop("]")
        if left_in:
            self.expectop("-")
            d = "in"
        elif self.eatop("->"):
            d = "out"
        else:
            self.expectop("-")
            d = "any"
        if var is None:
            self.anon += 1
            var = f"_r{self.anon}"
        return R(var, types, props, d)

    def path(self):
        p = Path([self.node()], [])
        while self.isop("-") or self.isop("<-"):
            p.rels.append(self.rel())
            p.nodes.append(self.node())
        return p

    # ---- expressions
    def expr(self):
        a = self.and_()
        while self.eatkw("OR"):
            a = ("or", a, self.and_())
        return a

    def and_(self):
        a = self.not_()
        while self.eatkw("AND"):
            a = ("and", a, self.not_())
        return a

    def not_(self):
        return ("not", self.not_()) if self.eatkw("NOT") else self.cmp()

    def cmp(self):
        a = self.prim()
        t = self.peek()
        if t[0] == "o" and t[1] in ("=", "<>", "!=", "<", ">", "<=", ">="):
            self.i += 1
            return ("cmp", "<>" if t[1] == "!=" else t[1], a, self.prim())
        if self.eatkw("IS"):
            neg = self.eatkw("NOT")
            self.expectkw("NULL")
            return ("isnull", a, neg)
        if self.eatkw("CONTAINS"):
            return ("str", "contains", a, self.prim())
        if self.eatkw("STARTS"):
            self.expectkw("WITH")
            return ("str", "starts", a, self.prim())
        if self.eatkw("ENDS"):
            self.expectkw("WITH")
            return ("str", "ends", a, self.prim())
        if self.eatkw("IN"):
            return ("in", a, self.prim())
        return a

    def prim(self):
        t = self.peek()
        if t[0] in ("s", "n") or (t[0] == "o" and t[1] == "-") or (t[0] == "i" and t[1].upper() in ("TRUE", "FALSE", "NULL")):
            return ("lit", self.literal())
        if self.eatop("("):
            e = self.expr()
            self.expectop(")")
            return e
        if self.eatop("["):
            items = []
            if not self.isop("]"):
                while True:
                    items.append(self.expr())
                    if not self.eatop(","):
                        break
            self.expectop("]")
            return ("list", items)
        if t[0] == "i":
            name = self.ident()
            if self.eatop("("):
                if self.eatop("*"):
                    self.expectop(")")
                    return ("fn", name.lower(), [("star",)])
                args = []
                if not self.isop(")"):
                    self.eatkw("DISTINCT")
                    while True:
                        args.append(self.expr())
                        if not self.eatop(","):
                            break
                self.expectop(")")
                return ("fn", name.lower(), args)
            if self.eatop("."):
                return ("prop", name, self.ident())
            return ("var", name)
        raise CypherError(f"Unexpected token '{self._show()}'")

    def parse(self):
        if not self.iskw("MATCH"):
            raise CypherError("Query must start with MATCH")
        paths = []
        while self.eatkw("MATCH"):
            paths.append(self.path())
            while self.eatop(","):
                paths.append(self.path())
        where = self.expr() if self.eatkw("WHERE") else None
        self.expectkw("RETURN")
        distinct = self.eatkw("DISTINCT")
        items = []
        while True:
            s = self.peek()[2]
            e = self.expr()
            text = self.q[s:self.t[self.i - 1][3]]
            alias = self.ident() if self.eatkw("AS") else text
            items.append((e, alias, text))
            if not self.eatop(","):
                break
        order = []
        if self.eatkw("ORDER"):
            self.expectkw("BY")
            while True:
                e = self.expr()
                desc = self.eatkw("DESC")
                if not desc:
                    self.eatkw("ASC")
                order.append((e, desc))
                if not self.eatop(","):
                    break
        limit = None
        if self.eatkw("LIMIT"):
            t = self.peek()
            if t[0] != "n":
                raise CypherError("LIMIT expects a number")
            self.i += 1
            limit = int(float(t[1]))
        if self.peek()[0] is not None:
            raise CypherError(f"Unexpected token '{self._show()}'")
        return Query(paths, where, distinct, items, order, limit)


def normalize(q):
    """Cheap lexical clean-up of LLM-style output before parsing. Returns (query, notes)."""
    notes, t = [], q.strip()
    t2 = re.sub(r"^```[a-zA-Z]*\s*|\s*```$", "", t).strip()
    if t2 != t:
        notes.append("Stripped markdown code fence")
    t3 = t2.rstrip(";").strip()
    if t3 != t2:
        notes.append("Removed trailing semicolon")
    t4 = t3.replace("==", "=")
    if t4 != t3:
        notes.append("Replaced '==' with '='")
    return t4, notes


def parse(text):
    return _Parser(text).parse()


# --------------------------------------------------------------------------- validation
def walk(e):
    if isinstance(e, tuple):
        yield e
        for x in e[1:]:
            yield from walk(x)
    elif isinstance(e, list):
        for x in e:
            yield from walk(x)


def _check_props(keys, scopes, names):
    for k in keys:
        if scopes and not any(k in s for s in scopes):
            raise CypherError(f"Unknown property '{k}' on {'/'.join(names)}", "unknown_prop", k,
                              valid=sorted(set().union(*scopes)))


def validate(g, q):
    """Schema check BEFORE execution: unknown labels / rel types / properties, wrong direction, unbound vars."""
    sc = g.schema
    vl, vr, allv = {}, {}, set()
    for p in q.paths:
        for n in p.nodes:
            allv.add(n.var)
            for l in n.labels:
                if l not in sc["labels"]:
                    raise CypherError(f"Unknown node label '{l}'", "unknown_label", l, valid=sorted(sc["labels"]))
            if n.labels:
                vl.setdefault(n.var, n.labels)
            _check_props(n.props, [sc["labels"][l] for l in n.labels], n.labels)
        for i, r in enumerate(p.rels):
            allv.add(r.var)
            for t in r.types:
                if t not in sc["rels"]:
                    raise CypherError(f"Unknown relationship type '{t}'", "unknown_rel", t, valid=sorted(sc["rels"]))
            if r.types:
                vr.setdefault(r.var, r.types)
            _check_props(r.props, [sc["rels"][t]["props"] for t in r.types], r.types)
            if len(r.types) == 1 and r.dir != "any":
                a, b = p.nodes[i].labels, p.nodes[i + 1].labels
                s, d = (a, b) if r.dir == "out" else (b, a)
                ends = sc["rels"][r.types[0]]["ends"]
                if s and d and not any(x in s and y in d for x, y in ends) and any(x in d and y in s for x, y in ends):
                    raise CypherError(f"Relationship {r.types[0]} points the other way", "bad_direction", r.types[0])
    aliases = {a for _, a, _ in q.items}
    roots = ([q.where] if q.where is not None else []) + [e for e, _, _ in q.items] + [e for e, _ in q.order]
    for root in roots:
        for n in walk(root):
            v = n[1] if n[0] in ("prop", "var") else None
            if v is not None and v not in allv and v not in aliases:
                raise CypherError(f"Variable '{v}' is not defined", "unbound_var", v, valid=sorted(allv))
            if n[0] == "prop":
                if n[1] in vl:
                    _check_props([n[2]], [sc["labels"][l] for l in vl[n[1]]], vl[n[1]])
                elif n[1] in vr:
                    _check_props([n[2]], [sc["rels"][t]["props"] for t in vr[n[1]]], vr[n[1]])


# --------------------------------------------------------------------------- execution
def _ref(g, r):
    k, i = r
    if k == "n":
        n = g.nodes[i]
        return {"_id": i, "_labels": n["labels"], **n["props"]}
    e = g.edges[i]
    return {"_id": i, "_type": e["type"], **e["props"]}


def _ev(g, e, row, al):
    t = e[0]

    def f(x):
        return _ev(g, x, row, al)

    if t == "lit":
        return e[1]
    if t == "star":
        return None
    if t == "list":
        return [f(x) for x in e[1]]
    if t == "var":
        if e[1] in row:
            return _ref(g, row[e[1]])
        if e[1] in al:
            return al[e[1]]
        raise CypherError(f"Variable '{e[1]}' is not defined", "unbound_var", e[1])
    if t == "prop":
        if e[1] in row:
            k, i = row[e[1]]
            return (g.nodes if k == "n" else g.edges)[i]["props"].get(e[2])
        v = al.get(e[1])
        return v.get(e[2]) if isinstance(v, dict) else None
    if t == "and":
        return bool(f(e[1])) and bool(f(e[2]))
    if t == "or":
        return bool(f(e[1])) or bool(f(e[2]))
    if t == "not":
        return not f(e[1])
    if t == "isnull":
        r = f(e[1]) is None
        return (not r) if e[2] else r
    if t == "cmp":
        a, b = f(e[2]), f(e[3])
        if a is None or b is None:
            return False
        try:
            return {"=": a == b, "<>": a != b, "<": a < b, ">": a > b, "<=": a <= b, ">=": a >= b}[e[1]]
        except TypeError:
            return False
    if t == "str":
        a, b = f(e[2]), f(e[3])
        if not (isinstance(a, str) and isinstance(b, str)):
            return False
        return {"contains": b in a, "starts": a.startswith(b), "ends": a.endswith(b)}[e[1]]
    if t == "in":
        b = f(e[2])
        return f(e[1]) in b if isinstance(b, list) else False
    if t == "fn":
        a = f(e[2][0]) if e[2] else None
        if e[1] == "tolower":
            return a.lower() if isinstance(a, str) else a
        if e[1] == "toupper":
            return a.upper() if isinstance(a, str) else a
        if e[1] == "size":
            return len(a) if a is not None else None
        raise CypherError(f"Function {e[1]}() is not supported here", "unsupported")
    raise CypherError(f"Cannot evaluate {t}", "unsupported")


def _props_ok(actual, want):
    return all(actual.get(k) == v for k, v in want.items())


def _bind(g, n, nid, b):
    node = g.nodes[nid]
    if n.labels and not all(l in node["labels"] for l in n.labels):
        return None
    if not _props_ok(node["props"], n.props):
        return None
    if n.var in b:
        return b if b[n.var] == ("n", nid) else None
    return {**b, n.var: ("n", nid)}


def _expand(g, p, i, cur, b, used):
    if i == len(p.rels):
        yield b, used
        return
    r, nn = p.rels[i], p.nodes[i + 1]
    for e, other in g.neighbors(cur, r.dir):
        if e["id"] in used or (r.types and e["type"] not in r.types) or not _props_ok(e["props"], r.props):
            continue
        if r.var in b and b[r.var] != ("e", e["id"]):
            continue
        b1 = _bind(g, nn, other, {**b, r.var: ("e", e["id"])})
        if b1 is not None:
            yield from _expand(g, p, i + 1, other, b1, used | {e["id"]})


def _match_path(g, p, b, used):
    n0 = p.nodes[0]
    if n0.var in b:
        cands = [b[n0.var][1]]
    elif n0.labels:
        cands = g.by_label.get(n0.labels[0], [])
    else:
        cands = list(g.nodes)
    for nid in cands:
        b1 = _bind(g, n0, nid, b)
        if b1 is not None:
            yield from _expand(g, p, 0, nid, b1, used)


def _evidence(rows):
    nodes, edges = [], []
    for r in rows:
        for k, i in r.values():
            tgt = nodes if k == "n" else edges
            if i not in tgt:
                tgt.append(i)
    return {"nodes": nodes, "edges": edges}


def _sortkey(x):
    return (x is None, x if isinstance(x, (int, float, str)) else str(x))


def execute(g, q):
    rows = []

    def rec(pi, b, used):
        if len(rows) > 20000:
            raise CypherError("Result too large", "unsupported")
        if pi == len(q.paths):
            rows.append(b)
            return
        for b2, u2 in _match_path(g, q.paths[pi], b, used):
            rec(pi + 1, b2, u2)

    rec(0, {}, frozenset())
    if q.where is not None:
        rows = [r for r in rows if bool(_ev(g, q.where, r, {}))]
    cols = [a for _, a, _ in q.items]
    is_agg = lambda e: e[0] == "fn" and e[1] in ("count", "collect")
    out = []  # (values, evidence rows)
    if any(is_agg(e) for e, _, _ in q.items):
        groups = {}
        for r in rows:
            kv = [_ev(g, e, r, {}) for e, _, _ in q.items if not is_agg(e)]
            groups.setdefault(json.dumps(kv, default=str), (kv, []))[1].append(r)
        if not groups and all(is_agg(e) for e, _, _ in q.items):
            groups["_"] = ([], [])
        for kv, rs in groups.values():
            it, vals = iter(kv), []
            for e, _, _ in q.items:
                if not is_agg(e):
                    vals.append(next(it))
                elif e[1] == "count":
                    a = e[2][0]
                    vals.append(len(rs) if a == ("star",) else sum(1 for r in rs if _ev(g, a, r, {}) is not None))
                else:
                    vals.append([_ev(g, e[2][0], r, {}) for r in rs])
            out.append((vals, rs))
    else:
        for r in rows:
            out.append(([_ev(g, e, r, {}) for e, _, _ in q.items], [r]))
    if q.distinct:
        seen, ded = {}, []
        for vals, rs in out:
            k = json.dumps(vals, default=str, sort_keys=True)
            if k in seen:
                seen[k][1].extend(rs)
            else:
                seen[k] = (vals, list(rs))
                ded.append(seen[k])
        out = ded
    for e, desc in reversed(q.order):
        out.sort(key=lambda o: _sortkey(_ev(g, e, o[1][0] if o[1] else {}, dict(zip(cols, o[0])))), reverse=desc)
    if q.limit is not None:
        out = out[:q.limit]
    return {"columns": cols, "rows": [v for v, _ in out], "evidence": [_evidence(rs) for _, rs in out]}
