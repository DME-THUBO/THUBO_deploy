"""logikTHubo workspace. Device and gait commands remain in App."""
from collections import deque
from datetime import datetime
import time
import tkinter as tk
from tkinter import ttk
import numpy as np

import lang
from console_widgets import (ACCENT, AMBER, BG, BOLD, FIELD, FONT, LINE, MUTED,
                             PANEL, SMALL, WHITE, Stepper, icon, theme)
from viewport import Viewport


def row(parent, pad=0, gap=0, **kw):
    frame = tk.Frame(parent, bg=kw.pop('bg', PANEL), **kw)
    frame.pack(fill='x', padx=pad, pady=gap)
    return frame


def label(parent, text='', font=FONT, fg=WHITE, **kw):
    return tk.Label(parent, text=text, font=font, fg=fg, bg=parent['bg'], bd=0,
                    highlightthickness=0, padx=0, pady=0, anchor='w', **kw)


def choice(parent, variable, values=(), width=12, font=FONT):
    field = ttk.Combobox(parent, textvariable=variable, values=values, width=width,
                         state='readonly', font=font, cursor='hand2')
    # Wheel input belongs to the page. Never change a policy or port by scrolling.
    field.bind('<MouseWheel>', lambda e:'break')
    return field


def button(parent, text, action, style='Base', glyph=None, **kw):
    return ttk.Button(parent, text=text, command=action, style=style+'.TButton',
                      takefocus=False, cursor='hand2', image=glyph or '',
                      compound='left', **kw)


class Dashboard:
    BG = PANEL

    def build_workspace(self, bodies, widths, width_key, motions, dead_max, imu_none, sim_port):
        root = self.root
        self.has_hzw = hasattr(self, 'wired')
        self.sim_port = sim_port
        self.style = theme(root)
        self.icons = {key:icon(key, color, size) for key, color, size in (
            ('brand', ACCENT, 32), ('alert', WHITE, 18), ('globe', MUTED, 16),
            ('refresh', WHITE, 15), ('link', ACCENT, 17), ('box', ACCENT, 16),
            ('log', ACCENT, 17), ('import', MUTED, 15),
            ('play','#0d2827', 17), ('stop','#ff9d9d', 14),
            ('walk', ACCENT, 17), ('motion', ACCENT, 16), ('setup', ACCENT, 16),
            ('plus',WHITE,14), ('minus',WHITE,14), ('move',MUTED,14),
            ('tilt',MUTED,14), ('heading',MUTED,14), ('clock',MUTED,14),
            ('forward',ACCENT,18), ('left',ACCENT,18), ('right',ACCENT,18),
            ('back',ACCENT,18))}
        for key in ('plus','minus','play'):
            self.icons[key+'_off'] = icon(key,'#53677d',17 if key=='play' else 14)
        root.iconphoto(True, self.icons['brand'])
        root.configure(bg=BG)
        sw, sh = root.winfo_screenwidth(), root.winfo_screenheight()
        root.minsize(min(880,sw-36),min(560,sh-100))
        w, h = min(1376, sw-54), min(838, sh-108)
        root.geometry(f'{w}x{h}+{max(0,(sw-w)//2)}+{max(0,(sh-h)//2-14)}')
        self.events = deque(maxlen=200)
        self.history = None
        self._status_key = self._live_key = None
        self._last_readout = 0.
        self.names = {n:l for n,l,_ in motions}
        self._build_header(root)
        self._build_footer(root)
        layout = tk.Frame(root, bg=BG)
        layout.pack(fill='both',expand=True,padx=14,pady=(12,10))
        layout.columnconfigure(0,weight=1)
        layout.rowconfigure(0,weight=1)
        side = tk.Frame(layout, bg=PANEL, width=396, highlightthickness=1, highlightbackground=LINE)
        side.grid(row=0,column=1,sticky='ns',padx=(12,0))
        side.pack_propagate(False)
        self._build_stage(layout)
        self._build_connection(side)
        self._build_actions(side)
        self._build_pages(side)
        self._build_walk(self.pages['walk'])
        self._build_motion(self.pages['motion'], motions)
        self._build_setup(self.pages['setup'], bodies, widths, width_key, dead_max, imu_none)
        self.refresh_ports()
        self.show_page('walk')
        self.record(self.logvar.get())
        root.bind('<Escape>', lambda e:self.clear_queue())
        root.bind('r', lambda e:self.reset_sim())
        root.bind('<BackSpace>', lambda e:self.emergency())
        root.protocol('WM_DELETE_WINDOW', self.quit)
        self.wall = time.perf_counter()

    def _build_header(self, root):
        frame = row(root, height=62)
        frame.pack_propagate(False)
        label(frame, '  logikTHubo', ('Segoe UI',-22,'bold'),
              image=self.icons['brand'], compound='left').pack(side='left',padx=(20,18))
        tk.Frame(frame,bg=LINE,width=1,height=23).pack(side='left')
        self.body_title = label(frame,font=('Segoe UI',-14,'bold'),fg=MUTED)
        self.body_title.pack(side='left',padx=17)
        self.e_stop = button(frame, '  비상정지  ·  Backspace', self.emergency, 'Danger', self.icons['alert'])
        self.e_stop.pack(side='right',padx=(8,15),ipadx=5,ipady=3)
        self.b_lang = button(frame,self.lang_name(),self.switch_language,'Quiet',self.icons['globe'])
        self.b_lang.pack(side='right',padx=(6,8))
        tk.Frame(frame,bg=LINE,width=1,height=22).pack(side='right')
        self.link_status = label(frame,font=BOLD,fg=MUTED)
        self.link_status.pack(side='right',padx=(6,18))
        self.link_dot = label(frame,'●',font=('Segoe UI',-13))
        self.link_dot.pack(side='right')
        row(root,bg=LINE,height=1)

    def _build_stage(self, parent):
        left = tk.Frame(parent,bg=PANEL,highlightthickness=1,highlightbackground=LINE)
        left.grid(row=0,column=0,sticky='nsew')
        left.columnconfigure(0, weight=1)
        left.rowconfigure(0, weight=1)
        base = tk.Frame(left,bg=PANEL)
        base.grid(row=0,column=0,sticky='nsew')
        self.view = view = tk.Label(base, bg=PANEL, bd=0, cursor='fleur')
        view.place(relwidth=1, relheight=1)
        self.viewport = Viewport(view)
        self.cam = self.viewport.camera
        self.look = np.array([0.,0.,.265])
        self.simt = 0.
        self.dragp = self.shown = None
        view.bind('<B1-Motion>', self.drag)
        view.bind('<ButtonRelease-1>', lambda e:setattr(self, 'dragp', None))
        view.bind('<MouseWheel>', lambda e:setattr(self.cam, 'distance',
                  float(np.clip(self.cam.distance * (.9 if e.delta>0 else 1.1),.5,4))))
        self.stage_title = tk.Frame(base,bg='#131c28')
        self.stage_title.place(x=18,y=18)
        label(self.stage_title,'  시뮬레이션',BOLD,image=self.icons['box'],compound='left').pack(side='left')
        self.motion_status = label(self.stage_title, font=FONT, fg=ACCENT)
        self.motion_status.pack(side='left', padx=(12,0))
        self.camera_tools = tk.Frame(base,bg=PANEL)
        self.camera_tools.place(relx=1,x=-15,y=14,anchor='ne')
        for key, name in [('iso','3D'),('front','정면'),('side','측면'),('top','위')]:
            button(self.camera_tools,name,lambda k=key:self.viewport.choose(k),'Small').pack(side='left',padx=1)
        self.reset_button = button(base,' 화면 초기화  R', self.reset_sim,'Small',self.icons['refresh'])
        self.reset_button.place(relx=1,rely=1,x=-14,y=-14,anchor='se')
        self.camera_help = label(base,'드래그로 회전   ·   휠로 확대',SMALL,MUTED)
        def arrange(e):
            compact = e.width < 550
            self.camera_tools.place_configure(y=49 if compact else 14)
            if compact:
                self.camera_help.place_forget()
            else:
                self.camera_help.place(x=16,rely=1,y=-20,anchor='sw')
            for number in self.stats:
                number.configure(font=('Consolas',-15 if compact else -19,'bold'))
        base.bind('<Configure>', arrange)
        line = tk.Frame(left,bg=LINE,height=1)
        line.grid(row=1,column=0,sticky='ew')
        meter = tk.Frame(left,bg=PANEL,height=81)
        meter.grid(row=2,column=0,sticky='ew')
        meter.grid_propagate(False)
        self.stats = []
        for k,(text,glyph) in enumerate([('전후 위치','forward'),('좌우 위치','move'),('방향각','heading'),
                                         ('기울기','tilt'),('경과 시간','clock')]):
            meter.columnconfigure(k,weight=1,uniform='readout')
            tile = tk.Frame(meter,bg=PANEL)
            tile.grid(row=0,column=k,sticky='nsew',pady=14)
            if k:
                tk.Frame(tile,bg=LINE,width=1).pack(side='left',fill='y',pady=3)
            label(tile,'  '+text,SMALL,MUTED,image=self.icons[glyph],compound='left').pack(anchor='w',padx=9)
            value = label(tile,font=('Consolas',-19,'bold'))
            value.pack(padx=9,pady=(6,0),anchor='w')
            self.stats.append(value)

        # Give live robot readings their own space, separate from simulated positions.
        self.telemetry = tk.Frame(left,bg=FIELD)
        self.telemetry.grid(row=3,column=0,sticky='ew')
        self.telemetry.grid_remove()
        self.telemetry.columnconfigure(1,weight=1)
        self.telemetry_title = label(self.telemetry,font=BOLD,fg=ACCENT)
        self.telemetry_title.grid(row=0,column=0,padx=14,pady=9,sticky='nw')
        self.l_health = label(self.telemetry,font=SMALL,fg=WHITE,justify='left')
        self.l_health.grid(row=0,column=1,sticky='ew',padx=(0,10),pady=9)
        self.l_health.bind('<Button-1>',lambda e:self.open_log())
        left.bind('<Configure>',lambda e:self.l_health.configure(wraplength=max(260,e.width-150)))

    def _build_connection(self, side):
        frame = row(side, pad=17, gap=(15,12))
        line = row(frame)
        label(line,'  로봇 연결',BOLD,image=self.icons['link'],compound='left').pack(side='left')
        self.l_state = label(line,font=SMALL,fg=MUTED,wraplength=228,justify='right')
        self.l_state.pack(side='right',padx=(4,0))
        line = row(frame,gap=(10,0))
        self.port = tk.StringVar(value=self.set.get('port',''))
        self.port_box = choice(line, self.port)
        self.port_box.configure(postcommand=lambda:self.port_box.configure(values=self.ports()))
        self.port_box.bind('<<ComboboxSelected>>',lambda e:self.root.focus_set())
        self.b_conn = button(line,'연결',self.toggle_conn,'Link')
        self.b_conn.pack(side='right',ipadx=4,ipady=1)
        self.b_refresh = button(line,'',self.refresh_ports,'Base',self.icons['refresh'])
        self.b_refresh.pack(side='right',padx=6,fill='y')
        self.port_box.pack(side='left',fill='both',expand=True)
        self.connection_extra = tk.Frame(frame,bg=PANEL)
        self.b_stand = button(self.connection_extra,'서기 (토크 ON)',self.stand)
        self.b_stand.pack(side='left',expand=True,fill='x')
        if self.has_hzw:
            self.b_rise = button(self.connection_extra,'IMU 기립',lambda:self.stand(True))
            self.b_rise.pack(side='right',expand=True,fill='x',padx=(6,0))
        self.l_state.bind('<Button-1>',lambda e:self.open_log())
        self.l_state.configure(cursor='hand2')
        row(side,bg=LINE,height=1)

    def _build_actions(self, side):
        area = tk.Frame(side,bg=PANEL)
        area.pack(side='bottom',fill='x')
        row(area,height=1,bg=LINE)
        strip = row(area,pad=16,gap=(13,15),height=44)
        strip.pack_propagate(False)
        self.stop_button = button(strip,'  정지  Esc',self.clear_queue,'Stop',self.icons['stop'])
        self.stop_button.pack(side='right',fill='both',ipadx=7)
        self.start_button = button(strip,'  보행 시작', self.policy_walk, 'Mint',
                                   (self.icons['play'],'disabled',self.icons['play_off']))
        self.start_button.pack(side='left',fill='both',expand=True,padx=(0,8))

    def _build_pages(self, side):
        tabs = row(side, pad=13, gap=(12,5))
        self.tabs = {}
        for n,(key,title) in enumerate([('walk','보행'),('motion','기본 동작'),('setup','설정')]):
            tabs.columnconfigure(n,weight=1,uniform='nav')
            tab = button(tabs, '  '+title,lambda k=key:self.show_page(k),'Quiet',self.icons[key])
            tab.grid(row=0,column=n,sticky='ew',ipady=2,padx=1)
            self.tabs[key] = tab
        body = tk.Frame(side,bg=PANEL)
        body.pack(fill='both',expand=True)
        self.scroll = tk.Canvas(body, bg=PANEL,bd=0,highlightthickness=0,yscrollincrement=15)
        self.rail = ttk.Scrollbar(body,orient='vertical',command=self.scroll.yview,style='Slim.Vertical.TScrollbar')
        self.scroll.configure(yscrollcommand=self.rail.set)
        self.scroll.pack(side='left',fill='both',expand=True)
        self.content = tk.Frame(self.scroll,bg=PANEL)
        win = self.scroll.create_window((0,0),anchor='nw',window=self.content)
        self.pages = {k:tk.Frame(self.content,bg=PANEL) for k in self.tabs}
        def fit(e):
            self.scroll.itemconfigure(win,width=self.scroll.winfo_width())
            h = self.content.winfo_reqheight()
            self.scroll.configure(scrollregion=(0,0,0,h))
            if h > self.scroll.winfo_height()+1:
                if not self.rail.winfo_manager():
                    self.rail.pack(side='right',fill='y',before=self.scroll)
            else:
                self.rail.pack_forget()
                self.scroll.yview_moveto(0)
        self.content.bind('<Configure>',fit)
        self.scroll.bind('<Configure>',fit)
        def wheel(e):
            if str(e.widget).startswith(str(self.scroll)) and self.rail.winfo_manager():
                self.scroll.yview_scroll(-3 if e.delta>0 else 3,'units')
        self.root.bind('<MouseWheel>',wheel,add='+')

    def show_page(self, key):
        self.page = key
        for name, frame in self.pages.items():
            if key == name:
                frame.pack(fill='x',padx=17,pady=(10,12))
            else:
                frame.pack_forget()
            self.tabs[name].configure(style=('Tab' if key==name else 'Quiet')+'.TButton')
        self.scroll.yview_moveto(0)
        if key == 'walk':
            self.start_button.pack(side='left',fill='both',expand=True,padx=(0,8))
        else:
            self.start_button.pack_forget()
        self.root.focus_set()

    def _field(self, parent, text, var, low, high, step, **kw):
        line = row(parent,gap=(5,5))
        label(line,text).pack(side='left')
        spin = Stepper(line,var,self.icons,low,high,step,**kw)
        spin.pack(side='right')
        return spin

    def _build_walk(self, parent):
        have = self.policies()
        first = self.set.get('policy')
        if first not in have or self.policy_banned(first):
            first = next((n for n in have if not self.policy_banned(n)), have[0] if have else '')
        self.pol_name = tk.StringVar(value=first)
        top = row(parent)
        label(top,'강화학습 정책',BOLD).pack(side='left')
        self.import_button = button(top,'  가져오기',self.policy_import,'Small',self.icons['import'])
        self.import_button.pack(side='right')
        self.pol_box = choice(parent,self.pol_name,have)
        self.pol_box.pack(fill='x',pady=(8,12),ipady=2)
        self.pol_box.configure(postcommand=lambda:self.pol_box.configure(values=self.policies()))
        self.pol_box.bind('<<ComboboxSelected>>',lambda e:(self.root.focus_set(),self.policy_picked()))
        known = bool(first and self.set.get('policy') == first)
        lo, hi = self.policy_range(first)
        limit = self.policy_scale(first)
        speed = min(max(float(self.set.get('policy_vx',lo)),lo),hi) if known else lo
        scale = min(max(float(self.set.get('policy_scale',.1)),.1),limit) if known else .1
        self.pol_vx = tk.StringVar(value=f'{speed:.2f}')
        self.pol_sec = tk.StringVar(value=str(int(self.set.get('policy_s',6))) if known else '4')
        self.pol_size = tk.StringVar(value=f'{scale:.2f}')
        self.pol_spin = self._field(parent,'전진 속도',self.pol_vx,lo,hi,.01,precision=2,
                                    unit='m/s',command=self.policy_speed)
        self.range_line = tk.Canvas(parent,height=29,bg=PANEL,bd=0,highlightthickness=0)
        self.range_line.pack(fill='x',pady=(4,7))
        self.range_line.bind('<Configure>',self._speed_range)
        self.pol_vx.trace_add('write',self._speed_range)
        self.pol_time = self._field(parent,'보행 시간',self.pol_sec,2,30,1,unit='s')
        self.scale_row = row(parent)
        self.pol_size_spin = self._field(self.scale_row,'동작 크기',self.pol_size,.1,limit,.05,precision=2)
        self.policy_buttons = row(parent,gap=(9,0))
        if self.has_hzw:
            self.reference = tk.BooleanVar(value=False)
            self.hzw_line = tk.StringVar()
            self.hzw_row = tk.Frame(parent,bg=PANEL)
            self.reference_check = ttk.Checkbutton(self.hzw_row,text='IMU 기준 보행',variable=self.reference,takefocus=0)
            self.reference_check.pack(side='left')
            label(self.hzw_row,textvariable=self.hzw_line,font=SMALL,fg=ACCENT).pack(side='right')
            self.policy_picked(initial=True)
        row(self.policy_buttons,bg=LINE,height=1)
        self.policy_hint = label(self.policy_buttons,font=SMALL,fg=MUTED,justify='left',wraplength=325)
        self.policy_hint.pack(anchor='w',pady=(12,0))
        self._policy_check = None

    def _speed_range(self,*_):
        """Read-only scale. Only the +/- buttons can send a speed change."""
        c = self.range_line
        w = c.winfo_width()
        lo,hi = self.pol_spin.low,self.pol_spin.high
        c.delete('all')
        if hi <= lo or w < 80:
            return
        part = max(0.,min(1.,(float(self.pol_vx.get())-lo)/(hi-lo)))
        x = 4 + part*(w-8)
        c.create_line(4,5,w-4,5,width=3,fill=LINE,capstyle='round')
        c.create_line(4,5,x,5,width=3,fill=ACCENT,capstyle='round')
        c.create_oval(x-4,1,x+4,9,fill=ACCENT,outline='')
        for edge,anchor,speed in [(0,'w',lo),(w,'e',hi)]:
            c.create_text(edge,21,text=f'{speed:.2f}',anchor=anchor,font=('Consolas',-13),fill=MUTED)

    def _build_motion(self,parent,motions):
        self.motion_caption = label(parent,'기본 걸음 (동작표)',BOLD)
        self.motion_caption.pack(anchor='w',pady=(6,12))
        grid = row(parent)
        glyphs = ['forward','walk','left','right','motion','back']
        self.motion_buttons = []
        for n,(name,title,_) in enumerate(motions):
            grid.columnconfigure(n%2,weight=1,uniform='move')
            b = button(grid,'  '+title,lambda key=name:self._motion(key),'Base',self.icons[glyphs[n]])
            b.grid(row=n//2,column=n%2,sticky='ew',padx=(0,5) if n%2==0 else (5,0),pady=5,ipady=10)
            self.motion_buttons.append(b)
        self.motion_hint = label(parent,font=SMALL,fg=MUTED,wraplength=315,justify='left')
        self.motion_hint.pack(anchor='w',pady=12)

    def _motion(self, name):
        if self.has_hzw:
            self.table_walk(name)
        elif not (self.hw.bus or self.hw.alive() or self.hw.standing):
            self.play(name)

    @staticmethod
    def _section(parent,title):
        row(parent,height=1,bg=LINE,gap=(14,10))
        label(parent,title,BOLD,ACCENT).pack(anchor='w',pady=(0,7))

    def _build_setup(self,parent,bodies,widths,width_key,dead_max,imu_none):
        line = row(parent,gap=(5,8))
        label(line,'기체',BOLD).pack(side='left')
        self.body = tk.StringVar(value=bodies[self.var]['label'])
        if len(bodies)>1 and hasattr(self,'set_variant'):
            self.body_box = choice(line,self.body,[x['label'] for x in bodies.values()],width=20)
            self.body_box.pack(side='right')
            self.body_box.bind('<<ComboboxSelected>>',lambda e:self.set_variant())
        else:
            label(line,textvariable=self.body,fg=MUTED).pack(side='right')
        line = row(parent,gap=(2,6))
        label(line,'발 간격').pack(side='left')
        self.width = tk.StringVar(value=f'{self.set[width_key(self.var)]} mm')
        self.width_box = choice(line,self.width,[f'{v} mm' for v in widths(self.var)],width=12)
        self.width_box.pack(side='right')
        self.width_box.bind('<<ComboboxSelected>>',lambda e:self.set_width())
        button(parent,'영점 설정 / 보정',self.open_cal).pack(fill='x',pady=4)
        self._section(parent,'자세 센서')
        line = row(parent,gap=(0,8))
        self.l_imu = label(line,'PC IMU')
        self.l_imu.pack(side='left')
        self.pi_imu = tk.StringVar(value='Pi')
        self.imu = None
        self.imu_port = tk.StringVar(value=self.set.get('imu_port') or imu_none)
        self.imu_box = choice(line,self.imu_port,width=7)
        self.imu_box.configure(postcommand=lambda:self.imu_box.configure(values=self.imu_ports()))
        self.imu_box.bind('<<ComboboxSelected>>',lambda e:self.root.focus_set())
        self.imu_box.pack(side='left',expand=True,fill='x',padx=9)
        self.b_imu = button(line,'IMU 연결',self.toggle_imu,'Small')
        self.b_imu.pack(side='right',fill='y')
        button(parent,'장착 보정',self.imu_mount,'Small').pack(fill='x')
        line = row(parent,gap=(7,0))
        button(line,'IMU 자동 영점',lambda:self.imu_zero(True),'Small').pack(side='left',fill='x',expand=True,padx=(0,6))
        button(line,'몸통 영점 (직접)',self.imu_zero,'Small').pack(side='right',fill='x',expand=True)
        line = row(parent,gap=(12,5))
        self.fb_var = tk.BooleanVar(value=bool(self.set['imu_fb']))
        self.local.fb_on = self.fb_var.get()
        self.head_var = tk.BooleanVar(value=bool(self.set['imu_head']))
        for title,var in [('IMU 자세 보정',self.fb_var),('방향 유지',self.head_var)]:
            ttk.Checkbutton(line,text=title,variable=var,takefocus=0,command=self.set_fb).pack(side='left',padx=(0,8))
        self.gain = tk.StringVar(value=f'{float(self.set["imu_gain"]):.1f}')
        self._field(parent,'보정 세기',self.gain,.1,1.5,.1,precision=1,command=self.set_fb)
        self.local.fb.update(self.fb_gains())
        self.remote.gains = self.fb_gains()
        self._section(parent,'서보 설정')
        self.scale_l = tk.StringVar(value=f'{self.set["scale_left"]:.1f}')
        self.scale_r = tk.StringVar(value=f'{self.set["scale_right"]:.1f}')
        self._field(parent,'왼쪽 하중 보상',self.scale_l,0.,1.5,.1,precision=1,command=self.set_scale)
        self._field(parent,'오른쪽 하중 보상',self.scale_r,0.,1.5,.1,precision=1,command=self.set_scale)
        self.dead = tk.StringVar(value=str(int(self.set['servo_dead'])))
        self.vmax = tk.StringVar(value=str(int(self.set['servo_speed'])))
        self._field(parent,'데드밴드',self.dead,0,dead_max,1,command=self.set_servo)
        self._field(parent,'서보 속도',self.vmax,0,4000,100,command=self.set_servo)
        self.set_scale(save=False)
        self.set_servo(save=False)

    def _build_footer(self, root):
        foot = tk.Frame(root,bg=PANEL,height=41)
        foot.pack(side='bottom',fill='x')
        foot.pack_propagate(False)
        row(foot,bg=LINE,height=1)
        self.stamp = label(foot,font=('Consolas',-13),fg=MUTED,image=self.icons['log'],compound='left')
        self.stamp.pack(side='left',padx=(18,13))
        button(foot,'기록 보기',self.open_log,'Small').pack(side='right',padx=15)
        self.latest = label(foot,font=SMALL,fg=WHITE,cursor='hand2',justify='left')
        self.latest.bind('<Configure>',lambda e:self.latest.configure(wraplength=max(100,e.width-6)))
        self.latest.pack(fill='both',expand=True,padx=2)
        self.latest.bind('<Button-1>',lambda e:self.open_log())

    def record(self, message):
        stamp = datetime.now().strftime('%H:%M:%S')
        self.events.append((stamp,str(message)))
        self.stamp.configure(text='  '+stamp)
        self.latest.configure(text=str(message),fg=AMBER if len(self.events)>1 else MUTED)
        self._render_log()

    def open_log(self):
        if self.history is not None:
            self.history.lift()
            return
        win = self.history = tk.Toplevel(self.root,bg=PANEL)
        win.title('상태 및 기록')
        win.geometry('650x415')
        win.bind('<BackSpace>',lambda e:self.emergency())
        win.bind('<Escape>',lambda e:self.clear_queue())
        def close():
            self.history = None
            win.destroy()
        win.protocol('WM_DELETE_WINDOW',close)
        self.detail = label(win,font=FONT,fg=ACCENT,justify='left',wraplength=600)
        self.detail.pack(fill='x',padx=16,pady=14)
        area = tk.Frame(win,bg=FIELD)
        area.pack(fill='both',expand=True,padx=16,pady=(0,16))
        log = self.log_text = tk.Text(area,bg=FIELD,fg=WHITE,font=FONT,padx=12,pady=12,
                                      relief='flat',wrap='word',state='disabled')
        bar = ttk.Scrollbar(area,command=log.yview,style='Slim.Vertical.TScrollbar')
        bar.pack(side='right',fill='y')
        log.configure(yscrollcommand=bar.set)
        log.pack(fill='both',expand=True)
        log.tag_configure('stamp',foreground=MUTED,font=('Consolas',-13))
        self._render_log()
        self._status_key = None

    def _render_log(self):
        if self.history is None:
            return
        log = self.log_text
        log.configure(state='normal')
        log.delete('1.0','end')
        for stamp,message in reversed(self.events):
            log.insert('end',stamp+'   ','stamp')
            log.insert('end',lang.tr(message)+'\n\n')
        log.configure(state='disabled')

    def update_display(self, st, health):
        hw, sim = self.hw, self.sim
        connected = bool(hw.bus)
        virtual = connected and hw is self.local and hw.port == self.sim_port
        connecting = getattr(self,'connecting',False)
        live = bool(hw.standing)
        running = bool(sim.walk or (getattr(hw,'pol_info',None) or {}).get('active')
                       or (self.has_hzw and self.remote.st.get('hzw_active')))
        name = self.pol_name.get()
        if self._policy_check != name:
            self._policy_check = name
            self._blocked = bool(name and self.policy_banned(name))
        spacing = self.width.get()
        occupied = bool(sim.current or sim.queue or hw.busy or hw.jobs or (hw.alive() and not live))
        state = (self.var,spacing,lang.LANG,connected,virtual,connecting,live,running,name,bool(health),
                 occupied,bool(hw.torque_on))
        if self._live_key != state:
            self._live_key = state
            self.body_title.configure(text=self.var+'   /   '+lang.tr('발 간격')+'  '+spacing)
            title = ('연결 중…' if connecting else '가상 서보' if virtual else '실물 연결됨' if connected else '시뮬레이션 모드')
            color = AMBER if connecting or virtual else ACCENT if connected else MUTED
            self.link_status.configure(text=title,fg=color)
            self.link_dot.configure(fg=color)
            if connected:
                self.connection_extra.pack(fill='x',pady=(10,0))
            else:
                self.connection_extra.pack_forget()
            if health:
                self.l_health.configure(cursor='hand2')
                self.telemetry_title.configure(text='가상 서보' if virtual else '로봇 상태' if connected else 'IMU')
                self.telemetry.grid()
            else:
                self.telemetry.grid_remove()
            target = '가상 보행 시작' if live and virtual else '로봇 보행 시작' if live else '시뮬레이션 시작'
            locked = running or connecting or occupied
            blocked = not name or self.var != 'I35' or (live and self._blocked)
            self.start_button.configure(text='  '+('보행 중' if running else target),
                                        state='disabled' if locked or blocked else 'normal')
            self.width_box.configure(state='disabled' if locked else 'readonly')
            if hasattr(self,'body_box'):
                self.body_box.configure(state='disabled' if locked or hw.torque_on else 'readonly')
            mode = 'disabled' if running else 'readonly'
            self.pol_box.configure(state=mode)
            self.pol_size_spin.configure(state=mode)
            self.pol_time.configure(state=mode)
            self.import_button.configure(state='disabled' if running else 'normal')
            if self.has_hzw:
                self.reference_check.configure(state='disabled' if running else 'normal')
            if not name:
                hint = '보행 정책 파일을 가져오세요.'
            elif self.var != 'I35':
                hint = '설정에서 I35 기체를 선택하세요.'
            elif self._blocked:
                hint = '시뮬레이션 전용 정책입니다.'
            elif not live:
                hint = '실물 보행은 연결 후 기립 상태에서 시작합니다.'
            else:
                hint = '보행 중에도 전진 속도를 조절할 수 있습니다.'
            self.policy_hint.configure(text=hint,fg=AMBER if self._blocked or not name else MUTED)
            self.motion_hint.configure(text=('기립 상태에서는 로봇이 움직입니다.' if self.has_hzw
                                            else '연결을 해제한 상태에서 시뮬레이션으로만 실행합니다.'))
            for b in self.motion_buttons:
                b.configure(state='disabled' if running or connecting or (connected and not self.has_hzw) else 'normal')
            self._render_log()
        if self.history is not None and self._status_key != (st,health,lang.LANG):
            self._status_key = st,health,lang.LANG
            self.detail.configure(text=lang.tr(st)+'\n'+lang.tr(health))
        now = time.perf_counter()
        if now-self._last_readout < .08:
            return
        self._last_readout = now
        motion = ('넘어짐' if sim.fallen else '강화학습 보행' if sim.walk else
                  self.names[sim.current] if sim.current else '기립 대기')
        self.motion_status.configure(text=motion,fg='#ff8a8a' if sim.fallen else ACCENT)
        d = sim.d
        values = (f'{round(d.qpos[0],2) or 0:.2f} m',f'{round(d.qpos[1],2) or 0:.2f} m',f'{round(sim.yaw_deg())}°',
                  f'{sim.tilt:.1f}°',f'{d.time:.1f} s')
        for tile,value in zip(self.stats,values):
            tile.configure(text=value)
