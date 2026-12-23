"""Korean / English switch for logikTHubo.

The texts of the program stay in Korean in the code. With English chosen, each text is translated at the moment
it is shown: in a widget (text, label, values), in a Tk variable, in a window title, in a message box. Nothing in
the program itself has to ask for a translation, and what the program reads back (a variable, a widget option)
is the Korean text it wrote, so comparisons in the code keep working in both languages.

    import lang
    lang.install()                  # once, before the first window
    lang.set_language('en')         # or 'ko': every window on screen changes at once
    lang.tr('연결')                 # -> 'Connect'

The English texts are in lang_en.json: "text" for whole texts, "format" for texts with values in them
({0}, {1} ... are the values, in the order of the Korean text; English may use them in another order).
A text that is not in the table is shown in Korean, and listed in lang.MISSING.

    python lang.py --check          # Korean texts in the code without an English one, and entries no longer used
    python lang.py --add            # adds the missing ones to lang_en.json with an empty English text
"""
import ast, json, re, sys, weakref
from pathlib import Path

HERE = Path(__file__).resolve().parent
TABLE_FILE = HERE / 'lang_en.json'
SOURCES = ['logikTHubo.py', 'dashboard.py', 'thubo_pi.py', 'HARDWARE/*.py', 'SOURCE/thubo_walk.py', 'SOURCE/export_policy.py']   # what can show a text in the program
HANGUL = re.compile('[가-힣]')
LANGS = ('ko', 'en')
LANG = 'ko'
TEXT, RULES, PARTS, BACK, CACHE, MISSING, LISTENERS = {}, [], [], {}, {}, set(), []
WIDGETS, VARS, WINDOWS = [], [], []          # weak references to what shows a Korean text now
_tk = {}                                     # the original Tk functions, once installed


class Raw(str):
    """A text that is shown as it is in every language (the name of a language on its own button)."""


def _rule(ko):
    """Regular expression for a text with values in it: 'ID {0} → {1}' matches 'ID 3 → 7'."""
    pieces = re.split(r'\{(\d+)\}', ko); order = [int(n) for n in pieces[1::2]]
    rx = ''.join(re.escape(p.replace('{{', '{').replace('}}', '}')) if i % 2 == 0 else '(.*?)' for i, p in enumerate(pieces))
    return re.compile(rx, re.S), order, sum(len(p) for p in pieces[::2]), bool(pieces[0]), bool(pieces[-1])


def load():
    data = json.loads(TABLE_FILE.read_text(encoding='utf8')) if TABLE_FILE.exists() else {}
    TEXT.clear(); RULES.clear(); PARTS.clear(); CACHE.clear()
    TEXT.update({k: v for k, v in data.get('text', {}).items() if v})
    for ko, en in data.get('format', {}).items():
        if en:
            RULES.append((*_rule(ko), en))
    RULES.sort(key=lambda r: -r[2])          # the most specific first
    for ko in sorted(TEXT, key=len, reverse=True):          # texts found inside a longer one that was joined from pieces
        core = ko.strip()
        if core:
            PARTS.append((re.compile(('(?<![가-힣])' if len(core) < 4 else '') + re.escape(ko) + ('(?![가-힣])' if len(core) < 4 else '')), TEXT[ko]))


def tr(s):
    """s in the language chosen (s itself for Korean, for a text without Korean in it, and for anything but a str)."""
    if LANG == 'ko' or not isinstance(s, str) or isinstance(s, Raw) or not HANGUL.search(s):
        return s
    out = CACHE.get(s)
    if out is None:
        if len(CACHE) > 5000:
            CACHE.clear()
        out = CACHE[s] = _translate(s, 0)
    return out


def _fill(rule, groups):
    return rule[5].format(*[tr(groups[rule[1].index(i)]) if i in rule[1] else '' for i in range(max(rule[1], default=-1) + 1)])


def _translate(s, depth):
    if s in TEXT:
        return TEXT[s]
    core = s.strip()
    if core != s and core in TEXT:
        return s[:len(s) - len(s.lstrip())] + TEXT[core] + s[len(s.rstrip()):]
    for rule in RULES:
        m = rule[0].fullmatch(s)
        if m:
            return _fill(rule, m.groups())
    if depth < 6:          # a text joined from pieces: a known text at its start or at its end, the rest on its own
        for ko in sorted((k for k in TEXT if len(k) >= 6 and (s.startswith(k) or s.endswith(k))), key=len, reverse=True):
            rest = s[len(ko):] if s.startswith(ko) else s[:-len(ko)]
            return TEXT[ko] + _translate(rest, depth + 1) if s.startswith(ko) else _translate(rest, depth + 1) + TEXT[ko]
        for rule in RULES:
            if rule[2] < 6:
                continue
            if rule[4]:          # ends with fixed words: it may be the start of s
                m = rule[0].match(s)
                if m and m.end() < len(s) and HANGUL.search(m.group(0)):
                    return _fill(rule, m.groups()) + _translate(s[m.end():], depth + 1)
            if rule[3]:          # starts with fixed words: it may be the end of s
                m = re.search(rule[0].pattern + r'\Z', s, re.S)
                if m and m.start() > 0:
                    return _translate(s[:m.start()], depth + 1) + _fill(rule, m.groups())
        if '\n' in s:
            return '\n'.join(_translate(x, depth + 1) if HANGUL.search(x) else x for x in s.split('\n'))
    out = s
    for rx, en in PARTS:
        if not HANGUL.search(out):
            break
        out = rx.sub(lambda m: en, out)
    if HANGUL.search(out):
        MISSING.add(s)
    return out


def _korean(v):
    if isinstance(v, (list, tuple)):
        return any(_korean(x) for x in v)
    return isinstance(v, str) and not isinstance(v, Raw) and bool(HANGUL.search(v))


def _show(v):
    if isinstance(v, (list, tuple)):          # the choices of a list box: what the user picks comes back as the Korean text
        out = [tr(x) for x in v]
        BACK.update({e: k for k, e in zip(v, out) if e != k})
        return out
    return tr(v)


def _alive(refs):
    live = [r for r in refs if r() is not None]
    refs[:] = live
    return [r() for r in live]


def install():
    """Hooks Tk so that every text passes tr() on its way to the screen. Safe to call more than once."""
    if _tk:
        return
    import tkinter as tk
    from tkinter import filedialog, messagebox
    load()
    OPTS = ('text', 'label', 'values')
    _tk.update(init=tk.BaseWidget.__init__, conf=tk.Misc._configure, cget=tk.Misc.cget, vset=tk.Variable.set, vget=tk.StringVar.get, title=tk.Wm.wm_title, show=messagebox._show,
               open=filedialog.askopenfilename)

    def take(widget, options):
        """Remembers the Korean texts among the options of a widget, and puts the texts to show in their place."""
        src = widget.__dict__.setdefault('_lang', {})
        for o in OPTS:
            if o in options:
                if _korean(options[o]):
                    if not src:
                        WIDGETS.append(weakref.ref(widget))
                    src[o] = options[o]; options[o] = _show(options[o])
                else:
                    src.pop(o, None)
        return options

    def init(self, master, widgetName, cnf={}, kw={}, extra=()):
        cnf = dict(cnf) if isinstance(cnf, dict) else cnf; kw = dict(kw)
        if isinstance(cnf, dict):
            take(self, cnf)
        take(self, kw)
        _tk['init'](self, master, widgetName, cnf, kw, extra)

    def conf(self, cmd, cnf, kw):
        if cmd == 'configure' and (kw or isinstance(cnf, dict)):
            cnf = take(self, {**(cnf if isinstance(cnf, dict) else {}), **kw}); kw = {}
        return _tk['conf'](self, cmd, cnf, kw)

    def cget(self, key):
        src = self.__dict__.get('_lang')
        return src[key] if src and key in src else _tk['cget'](self, key)

    def vset(self, value):
        if _korean(value):
            if '_lang_src' not in self.__dict__:
                VARS.append(weakref.ref(self))
            self._lang_src = value; self._lang_out = value = tr(value)
        else:
            self._lang_src = None
        return _tk['vset'](self, value)

    def vget(self):
        v = _tk['vget'](self); src = self.__dict__.get('_lang_src')
        if src is not None and v == self.__dict__.get('_lang_out'):
            return src
        return BACK.get(v, v) if LANG != 'ko' else v

    def title(self, string=None):
        if string is None:
            return self.__dict__.get('_lang_title') or _tk['title'](self)
        if '_lang_title' not in self.__dict__:
            WINDOWS.append(weakref.ref(self))
        self._lang_title = string
        return _tk['title'](self, tr(string))

    def show(title=None, message=None, *a, **k):
        if 'detail' in k:
            k['detail'] = tr(k['detail'])
        return _tk['show'](tr(title), tr(message), *a, **k)

    def ask_open(**k):
        if 'title' in k:
            k['title'] = tr(k['title'])
        if 'filetypes' in k:
            k['filetypes'] = [(tr(n), p) for n, p in k['filetypes']]
        return _tk['open'](**k)

    tk.BaseWidget.__init__ = init; tk.Misc._configure = conf; tk.Misc.cget = tk.Misc.__getitem__ = cget
    tk.Variable.set = tk.Variable.initialize = vset; tk.StringVar.get = vget; tk.Wm.wm_title = tk.Wm.title = title
    messagebox._show = show; filedialog.askopenfilename = ask_open


def set_language(name):
    """Chooses the language and rewrites every text on screen."""
    global LANG
    LANG = name if name in LANGS else 'ko'; CACHE.clear()
    if _tk:
        for w in _alive(WIDGETS):
            try:
                _tk['conf'](w, 'configure', {o: _show(v) for o, v in w._lang.items()}, {})
            except Exception:          # a window that has been closed
                pass
        for v in _alive(VARS):
            try:
                if v._lang_src is not None and _tk['vget'](v) == v._lang_out:
                    v._lang_out = tr(v._lang_src); _tk['vset'](v, v._lang_out)
            except Exception:
                pass
        for t in _alive(WINDOWS):
            try:
                _tk['title'](t, tr(t._lang_title))
            except Exception:
                pass
    for f in list(LISTENERS):
        f(LANG)
    return LANG


def other():
    return 'en' if LANG == 'ko' else 'ko'


def toggle():
    return set_language(other())


def sources():
    """The Korean texts in the program's code: (file, line, text, has values) in the order they appear, each once."""
    out = []; seen = set()
    for pattern in SOURCES:
        for f in sorted(HERE.glob(pattern)):
            tree = ast.parse(f.read_text(encoding='utf8')); skip = set(); items = []
            for n in ast.walk(tree):
                if isinstance(n, (ast.Module, ast.FunctionDef, ast.ClassDef)) and n.body and isinstance(n.body[0], ast.Expr) and isinstance(n.body[0].value, ast.Constant):
                    skip.add(id(n.body[0].value))          # a docstring
                if isinstance(n, ast.JoinedStr):
                    skip.update(id(v) for v in n.values if isinstance(v, ast.Constant))
            for n in ast.walk(tree):
                if isinstance(n, ast.JoinedStr):
                    t = ''; k = 0
                    for v in n.values:
                        if isinstance(v, ast.Constant):
                            t += v.value.replace('{', '{{').replace('}', '}}')
                        else:
                            t += '{%d}' % k; k += 1
                    if HANGUL.search(t):
                        items.append((n.lineno, t, True))
                elif isinstance(n, ast.Constant) and isinstance(n.value, str) and id(n) not in skip and HANGUL.search(n.value):
                    items.append((n.lineno, n.value, False))
            for line, t, f_string in sorted(items):
                if (t, f_string) not in seen:
                    seen.add((t, f_string)); out.append((f.relative_to(HERE).as_posix(), line, t, f_string))
    return out


def check(add=False):
    data = json.loads(TABLE_FILE.read_text(encoding='utf8')) if TABLE_FILE.exists() else {}
    text, fmt = data.setdefault('text', {}), data.setdefault('format', {}); used = set(); missing = []; wrong = []
    for file, line, t, f_string in sources():
        table = fmt if f_string else text; used.add((t, f_string))
        if not table.get(t):
            missing.append((file, line, t))
            if add:
                table.setdefault(t, '')
    for ko, en in fmt.items():          # the same values on both sides
        if en and set(re.findall(r'\{(\d+)\}', ko)) != set(re.findall(r'\{(\d+)\}', en)):
            wrong.append(ko)
    unused = [k for k in text if (k, False) not in used] + [k for k in fmt if (k, True) not in used]
    if add:
        TABLE_FILE.write_text(json.dumps(data, ensure_ascii=False, indent=1), encoding='utf8')
    return missing, unused, wrong


if __name__ == '__main__':
    if hasattr(sys.stdout, 'reconfigure'):
        sys.stdout.reconfigure(encoding='utf8')
    missing, unused, wrong = check(add='--add' in sys.argv)
    for file, line, t in missing:
        print(f'no English text   {file}:{line}   {t!r}')
    for t in unused:
        print(f'no longer in the code   {t!r}')
    for t in wrong:
        print(f'values differ between Korean and English   {t!r}')
    print(f'{len(sources())} Korean texts in the code, {len(missing)} without English, {len(unused)} entries unused, {len(wrong)} with different values')
    sys.exit(1 if missing or wrong else 0)
