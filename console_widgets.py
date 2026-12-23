"""Small Tk controls shared by the robot console and its calibration dialogs."""
import tkinter as tk
from tkinter import ttk
from PIL import Image, ImageDraw, ImageTk

BG = '#0b111b'
PANEL = '#141d2a'
LINE = '#293849'
FIELD = '#0e1622'
BUTTON = '#263548'
WHITE = '#eef4fc'
MUTED = '#9cb0c8'
ACCENT = '#51e1c2'
INK = '#0d2827'
SOFT = '#173b3c'
RED = '#d93248'
AMBER = '#ffbf74'
FONT = ('Malgun Gothic', -15)
SMALL = ('Malgun Gothic', -13)
BOLD = ('Malgun Gothic', -15, 'bold')
MONO = ('Consolas', -16, 'bold')


def icon(name, color=WHITE, size=18):
    """Line icons on a 24-unit grid."""
    image = Image.new('RGBA', (96, 96))
    pen = ImageDraw.Draw(image)
    def xy(points):
        return [round(v * 4) for v in points]
    def line(*pts):
        pen.line(xy(pts), color, 8, joint='curve')
    def ring(x, y, r):
        pen.ellipse(xy((x-r, y-r, x+r, y+r)), outline=color, width=8)
    def poly(*pts):
        pen.polygon(xy(pts), color)
    if name == 'brand':
        poly(1, 3, 7, 3, 5, 10, 12, 10, 10.7, 14, 4, 14, 2, 21, 0, 21, 0, 7)
        poly(17, 3, 23, 3, 18, 21, 12, 21, 14, 14, 12, 14, 13.3, 10, 15, 10)
        poly(10, 3, 14, 3, 12.8, 7, 8.8, 7)
    elif name == 'play':
        poly(5, 3, 21, 12, 5, 21)
    elif name == 'stop':
        pen.rounded_rectangle(xy((4, 4, 20, 20)), radius=7, fill=color)
    elif name == 'alert':
        line(8, 2, 16, 2, 22, 8, 22, 16, 16, 22, 8, 22, 2, 16, 2, 8, 8, 2)
        line(12, 6, 12, 14)
        line(12, 16, 12, 18)
    elif name == 'globe':
        ring(12,12,10)
        pen.ellipse(xy((8,2,16,22)), outline=color, width=6)
        line(2,12,22,12)
    elif name == 'refresh':
        pen.arc(xy((3,3,21,21)), 0, 287, fill=color, width=8)
        poly(19,1,19,9,11,7)
    elif name == 'box':
        line(12,2,21,7,21,17,12,22,3,17,3,7,12,2)
        line(3,7,12,12,21,7)
        line(12,12,12,22)
    elif name == 'link':
        ring(12,5,3)
        line(12,8,12,12,5,12,5,15)
        line(12,12,19,12,19,15)
        for x in (5,19):
            pen.rectangle(xy((x-3,15,x+3,21)),outline=color,width=8)
    elif name == 'walk':
        line(1,12,6,12,10,3,14,21,18,12,23,12)
    elif name == 'setup':
        for y,x in ((6,8),(12,16),(18,10)):
            line(2,y,x-2,y)
            line(x+2,y,22,y)
            ring(x,y,2.5)
    elif name == 'motion':
        for x in (3,13):
            for y in (3,13):
                pen.rounded_rectangle(xy((x,y,x+8,y+8)),radius=5,outline=color,width=7)
    elif name == 'import':
        line(12,2,12,15)
        line(6,9,12,15,18,9)
        line(3,15,3,21,21,21,21,15)
    elif name == 'log':
        line(3,5,10,12,3,19)
        line(11,19,22,19)
    elif name == 'clock':
        ring(12,12,10)
        line(12,5,12,12,17,15)
    elif name == 'tilt':
        line(2,19,22,19)
        line(3,19,19,4)
        pen.arc(xy((-7,9,13,29)),316,358,fill=color,width=7)
    elif name == 'move':
        line(3,12,21,12)
        line(9,6,3,12,9,18)
        line(15,6,21,12,15,18)
    elif name == 'heading':
        line(2,21,12,3,22,21,12,17,2,21)
    elif name == 'dot':
        pen.ellipse(xy((4,4,20,20)), fill=color)
    elif name in ('plus','minus'):
        line(4,12,20,12)
        if name == 'plus':
            line(12,4,12,20)
    elif name in ('forward','left','right','back'):
        line(12,2,12,22)
        line(3,11,12,2,21,11)
        image = image.rotate(dict(forward=0,left=90,right=270,back=180)[name])
    else:
        raise ValueError(name)
    return ImageTk.PhotoImage(image.resize((size,size), Image.Resampling.LANCZOS))


def theme(root):
    style = ttk.Style(root)
    style.theme_use('clam')
    root._pictures = []
    style.configure('.', background=PANEL, foreground=WHITE, font=FONT,
                    bordercolor=LINE, lightcolor=LINE, darkcolor=LINE, focuscolor=ACCENT)
    style.configure('TLabel', background=PANEL, foreground=WHITE, font=FONT)
    style.configure('TLabelframe.Label', background=PANEL, foreground=MUTED, font=BOLD)
    style.configure('TCheckbutton', foreground=WHITE, background=PANEL,
                    indicatorbackground=FIELD, indicatorforeground=ACCENT, font=FONT, padding=(0,4))
    style.map('TCheckbutton', background=[('active', PANEL)], foreground=[('disabled', MUTED)],
              indicatorbackground=[('selected', ACCENT), ('!selected', FIELD)],
              indicatorforeground=[('selected', INK)])
    for cls in ('TCombobox', 'TSpinbox', 'TEntry'):
        style.configure(cls, bordercolor=LINE, lightcolor=FIELD, darkcolor=FIELD,
                        background=FIELD, fieldbackground=FIELD, foreground=WHITE,
                        arrowsize=14, arrowcolor=MUTED, padding=(6,5), insertcolor=WHITE)
        style.map(cls, fieldbackground=[('disabled', PANEL), ('readonly', FIELD)],
                  foreground=[('disabled', MUTED), ('readonly', WHITE)],
                  background=[('active', BUTTON), ('readonly', FIELD)],
                  arrowcolor=[('disabled', MUTED), ('active', ACCENT)],
                  bordercolor=[('focus', ACCENT), ('active','#516378')],
                  selectbackground=[('!disabled', FIELD)], selectforeground=[('!disabled',WHITE)])
    for option, value in [('background', FIELD), ('foreground', WHITE), ('selectBackground', SOFT),
                          ('selectForeground', ACCENT), ('font', FONT)]:
        root.option_add('*TCombobox*Listbox.'+option, value)
    style.configure('Slim.Vertical.TScrollbar', troughcolor=PANEL, arrowsize=10, background='#394c60',
                    arrowcolor=MUTED, relief='flat', borderwidth=0)
    style.map('Slim.Vertical.TScrollbar', background=[('active','#59748a')])

    def shape(fill, border):
        im = Image.new('RGBA',(88,88))
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((0,0,87,87),radius=24, fill=fill, outline=border, width=4)
        pic = ImageTk.PhotoImage(im.resize((22,22), Image.Resampling.LANCZOS))
        root._pictures.append(pic)
        return pic

    # Nine-slice elements keep native ttk buttons, focus and disabled behaviour.
    for family, fill, over, stroke, text in (
            ('Base', BUTTON,'#334960','#35475c',WHITE),
            ('Quiet',PANEL,'#223043',PANEL,MUTED),
            ('Tab',SOFT,'#204847',SOFT,ACCENT),
            ('Mint',ACCENT,'#77eed1',ACCENT,INK),
            ('Link','#1b343e','#244d55','#2b625f',ACCENT),
            ('Danger',RED,'#ed4657',RED,'white'),
            ('Stop','#302535','#522f3d','#603345','#ff9d9d'),
            ('Glass','#1b2a3b','#31475b','#314254',WHITE)):
        element = family+'.face'
        style.element_create(element,'image',shape(fill,stroke),
                             ('disabled',shape('#1b2635','#273546')),
                             ('pressed',shape(over,text)),
                             ('active',shape(over,over)),border=8,padding=2,sticky='nsew')
        name = family+'.TButton'
        style.layout(name, [(element, {'sticky':'nsew','children':[
            ('Button.padding', {'sticky':'nsew','children':[
                ('Button.label', {'sticky':'nsew'})]})]})])
        style.configure(name, anchor='center', foreground=text, padding=(9,6), font=BOLD, width=0)
        style.map(name, foreground=[('disabled','#7c8da1'), ('active',WHITE if family=='Quiet' else text)])
    for alias, base, font, padding in (
            ('TButton','Base',BOLD,(9,6)), ('S.TButton','Base',SMALL,(5,4)),
            ('Go.TButton','Mint',BOLD,(10,8)), ('Small.TButton','Glass',SMALL,(8,4)),
            ('Step.TButton','Base',SMALL,(6,4))):
        style.layout(alias, style.layout(base+'.TButton'))
        style.configure(alias, padding=padding, font=font, width=0, anchor='center',
                        foreground=INK if base=='Mint' else WHITE)
        style.map(alias, foreground=[('disabled','#7c8da1')])
    return style


class Stepper(tk.Frame):
    """Read-only numeric control. HZW durations can be a discrete list."""
    def __init__(self, master, var, icons, low, high, step, *, unit='', command=None,
                 precision=0, width=184):
        super().__init__(master, bg=FIELD, height=36, width=width, bd=0,
                         highlightthickness=1, highlightbackground=LINE)
        self.pack_propagate(False)
        self.var, self.command, self.unit = var, command, unit
        self.low, self.high, self.step = low, high, step
        self.precision, self.values, self.locked = precision, (), False
        self.buttons = []
        for delta,side,glyph in [(-1,'left','minus'),(1,'right','plus')]:
            b = ttk.Button(self, image=(icons[glyph],'disabled',icons[glyph+'_off']),
                           style='Step.TButton', cursor='hand2',
                           takefocus=False, command=lambda d=delta:self.bump(d))
            b.pack(side=side,fill='y',padx=3,pady=3,ipadx=2)
            self.buttons.append(b)
        self.value = tk.Label(self, bg=FIELD, fg=WHITE, font=MONO)
        self.value.pack(fill='both',expand=True)
        var.trace_add('write', self.paint)
        self.paint()

    def configure(self, **kw):
        self.low = kw.pop('from_', self.low)
        self.high = kw.pop('to', self.high)
        self.step = kw.pop('increment', self.step)
        self.values = kw.pop('values', self.values)
        self.locked = kw.pop('state', 'disabled' if self.locked else 'readonly') == 'disabled'
        if kw:
            super().configure(**kw)
        self.paint()

    def paint(self, *_):
        v = self.var.get()
        self.value.configure(text=(v+' '+self.unit).strip(), fg=MUTED if self.locked else WHITE)
        if not v:
            return
        lo, hi = (float(self.values[0]), float(self.values[-1])) if self.values else (self.low, self.high)
        for button, at_end in zip(self.buttons, (float(v)<=lo, float(v)>=hi)):
            button.configure(state='disabled' if at_end or self.locked else 'normal')

    def bump(self, delta):
        if self.locked:
            return
        value = self.var.get()
        if self.values:
            k = self.values.index(value)
            value = self.values[min(len(self.values)-1,max(0,k+delta))]
        else:
            x = min(self.high,max(self.low, float(value)+delta*self.step))
            value = f'{x:.{self.precision}f}'
        if self.var.get() != value:
            self.var.set(value)
            if self.command:
                self.command()
