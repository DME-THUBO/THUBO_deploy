"""Joint zero calibration. The Pi owns the draft, fresh samples and save checks."""
import tkinter as tk
from tkinter import ttk, messagebox
from robot_core import NAMES


class JointPanel(ttk.Frame):
    def __init__(self, parent, app):
        super().__init__(parent, padding=14, style='Card.TFrame')
        self.app = app
        self.active = self.reading = False
        self.draft = self.checked = self.live = None
        self.verified = False
        self.action = None
        self.head = tk.StringVar()
        self.result = tk.StringVar(value='Support the robot and align all 12 mechanical zero marks.')
        self.footer = tk.StringVar()
        self.columnconfigure(0, weight=1)
        self.rowconfigure(3, weight=1)
        header = ttk.Frame(self, style='Card.TFrame')
        header.grid(row=0, sticky='ew')
        ttk.Button(header, text='3D View', command=self.hide, style='Small.TButton').pack(side='right')
        ttk.Label(header, text='Joint calibration', style='State.TLabel').pack(side='left')
        self.sub = ttk.Label(self, textvariable=self.head, style='Muted.TLabel', wraplength=480)
        self.sub.grid(row=1, sticky='ew', pady=(5,10))
        controls = ttk.Frame(self, style='Card.TFrame')
        controls.grid(row=2, sticky='ew', pady=(0,10))
        self.buttons = {}
        style = ttk.Style(self)
        style.configure('Zero.TButton', font=('Segoe UI',-15,'bold'), padding=(4,8))
        style.configure('Next.Zero.TButton', background='#174d85', foreground='white')
        style.map('Next.Zero.TButton', background=[('active','#2160a1')])
        for i,(op,label) in enumerate((('capture','새 영점 저장'),)):
            controls.columnconfigure(i,weight=1,uniform='zero')
            btn = ttk.Button(controls,text=label,command=lambda key=op:self.request(key),style='Zero.TButton')
            btn.grid(row=0,column=i,sticky='ew',padx=2)
            self.buttons[op] = btn
        self.ankle_zero = ttk.Button(header, text='Zero Ankles (Pitch)',
                                    command=self.zero_ankles, style='Small.TButton')
        self.ankle_zero.pack(side='right', padx=(0, 6))
        area = ttk.Frame(self, style='Card.TFrame')
        area.grid(row=3,sticky='nsew')
        area.columnconfigure(0,weight=1)
        area.rowconfigure(0,weight=1)
        style.configure('Zero.Treeview', font=('Segoe UI',-15),rowheight=31,background='#ffffff',
                        foreground='#18344d',fieldbackground='#ffffff',borderwidth=0)
        style.configure('Zero.Treeview.Heading',font=('Segoe UI',-14,'bold'),padding=(0,6),
                        background='#eaf1f9',foreground='#173454')
        cols = ('Joint','ID','Dir','Saved','Live','Draft','Δ ticks','Verify')
        self.table = t = ttk.Treeview(area,columns=cols,show='headings',style='Zero.Treeview',
                                      height=12,selectmode='browse')
        for c,w in zip(cols,(125,34,36,56,51,54,60,66)):
            t.heading(c,text=c,anchor='w' if c=='Joint' else 'center')
            t.column(c,width=w,minwidth=w,stretch=True,anchor='w' if c=='Joint' else 'center')
        for tag,bg,fg in [('odd','#f4f7fa','#18344d'),('pass','#e5f6ee','#15563e'),('fail','#ffebea','#932920')]:
            t.tag_configure(tag,background=bg,foreground=fg)
        for i,name in enumerate(NAMES):
            t.insert('', 'end', iid=name, tags=('odd',) if i%2 else ())
        t.grid(row=0,column=0,sticky='nsew')
        for axis,row,col,sticky in (('x',1,0,'ew'),('y',0,1,'ns')):
            bar=ttk.Scrollbar(area,orient='horizontal' if axis=='x' else 'vertical',
                              command=getattr(t,axis+'view'))
            bar.grid(row=row,column=col,sticky=sticky)
            def scroll(lo,hi,widget=bar):
                widget.set(lo,hi)
                if float(lo)<=0 and float(hi)>=1:
                    widget.grid_remove()
                else:
                    widget.grid()
            t.configure(**{axis+'scrollcommand':scroll})
        self.message=ttk.Label(self,textvariable=self.result,style='Card.TLabel',wraplength=480)
        self.message.grid(row=4,sticky='ew',pady=(10,5))
        self.hint=ttk.Label(self,textvariable=self.footer,style='Muted.TLabel',wraplength=480)
        self.hint.grid(row=5,sticky='ew')
        self.bind('<Configure>',self.fit)
        self.refresh()

    def fit(self,event):
        w=max(200,event.width-32)
        for label in (self.sub,self.message,self.hint):
            label.configure(wraplength=w)
        for i,btn in enumerate(self.buttons.values()):
            btn.grid_configure(row=i//2 if w<500 else 0,column=i%2 if w<500 else i,
                               columnspan=1,pady=2)
        for i in range(4):
            self.buttons['capture'].master.columnconfigure(i,weight=0 if w<500 and i>=2 else 1,
                                                            uniform='' if w<500 and i>=2 else 'zero')

    def show(self):
        self.active=True
        self.grid(row=0,column=0,sticky='nsew')
        self.tkraise()
        if self.app.status and not self.app.calibration:
            self.app.submit('calibration', self.app.populate_calibration)
        self.telemetry()

    def hide(self):
        self.active=False
        self.grid_remove()

    def reset(self, message):
        self.draft=self.checked=self.live=None
        self.verified=False
        self.result.set(message)
        self.refresh()

    def ready(self):
        s=self.app.status or {}
        return (s.get('zero_calibration') and s.get('servo') and s.get('state')=='released'
                and s.get('torque') is False and bool(self.app.calibration))

    def telemetry(self):
        s=self.app.status or {}
        if not self.ready():
            self.live=None
            self.verified=False
        elif 'servos' in s:
            by_id={r['id']:r['position'] for r in s['servos'] if r['torque']==0 and not r['error']}
            self.live=[by_id.get(self.app.calibration['joints'][n]['id']) for n in NAMES]
        elif self.active and not self.reading and not self.app.working:
            self.reading=True
            def done(values):
                self.reading=False
                self.live=values if self.ready() else None
                self.refresh()
            self.app.submit('joints',done,lambda exc:done(None),
                            ids=[self.app.calibration['joints'][n]['id'] for n in NAMES])
        self.refresh()

    def refresh(self):
        s=self.app.status or {}
        cal=self.app.calibration
        tol=s.get('zero_tolerance',6)
        if not s:
            header='Waiting for the Orange Pi'
        elif not s.get('zero_calibration'):
            header=s.get('zero_problem') or 'The connected service does not support verified zero capture.'
        elif not self.ready():
            header='Waiting for all 12 joints with torque released'
        else:
            state='Draft' if self.draft else 'Saved on Pi' if cal.get('calibrated') else 'No saved zeros'
            header=f'{state}   ·   Torque off   ·   Verify within ±{tol} ticks ({tol*360/4096:.2f}°)'
        self.head.set(header)
        self.footer.set('12개 관절을 영점에 맞추고 새 영점 저장을 누르세요. 읽기·검증·저장이 자동으로 진행됩니다.')
        live_ok=bool(self.live and len(self.live)==12 and all(type(p) is int and 0<=p<=4095 for p in self.live))
        moved=[]
        for i,n in enumerate(NAMES):
            row=cal.get('joints',{}).get(n,{})
            saved=row.get('zero_count') if cal.get('calibrated') else None
            pos=self.live[i] if self.live and len(self.live)==12 else None
            draft=self.draft[i] if self.draft else None
            ref=saved if draft is None else draft
            delta=pos-ref if type(pos) is int and ref is not None else None
            verdict='—'
            if self.checked is not None and ref is not None:
                verdict='Pass' if abs(self.checked[i]-ref)<=tol else 'Fail'
                if delta is not None and abs(delta)>tol:
                    moved.append(row.get('id'))
                    verdict='Moved' if verdict=='Pass' else 'Fail'
            leg,joint=n.split('_',1)
            vals=(leg[0].upper()+'  '+joint.replace('_',' ').title(),row.get('id'),row.get('direction'),
                  saved,pos,draft,f'{delta:+d}' if delta is not None else None,verdict)
            tag='pass' if verdict=='Pass' else 'fail' if verdict!='—' else ('odd' if i%2 else '')
            self.table.item(n,values=['—' if x is None else x for x in vals],tags=(tag,))
        if self.verified and (moved or not live_ok):
            self.verified=False
            self.checked=None
            self.result.set('Readings changed. Realign the joints and verify again.')
        enabled=bool(self.ready() and live_ok and not self.app.working)
        can={'capture':enabled}
        focus='capture'
        for key,b in self.buttons.items():
            b.configure(style='Next.Zero.TButton' if can[key] and key==focus else 'Zero.TButton')
            b.state(['!disabled'] if can[key] else ['disabled'])

        ankle_ready = (enabled and cal.get('calibrated') and self.draft is None
                       and not s.get('read_only'))
        self.ankle_zero.state(['!disabled'] if ankle_ready else ['disabled'])

    def zero_ankles(self):
        if self.ankle_zero.instate(['disabled']):
            return
        if not messagebox.askokcancel(
                'Zero Ankles (Pitch)',
                'Confirm the robot is supported, torque is off, and both ankles are held at mechanical pitch zero.',
                parent=self.app.root, default='cancel'):
            return
        if self.ankle_zero.instate(['disabled']):
            return
        self.app.working = True
        self.app.refresh_controls()

        def done(calibration):
            self.app.working = False
            self.app.populate_calibration(calibration)
            self.reset('Both ankle pitch zeros saved. All other joint zeros were kept.')

        def failed(exc):
            self.app.working = False
            if isinstance(exc, OSError):
                self.app.poll_error(exc)
            self.result.set(str(exc))
            self.app.refresh_controls()

        self.app.submit('zero_ankle_pitch', done, failed)

    def save_new_zero(self):
        if self.buttons['capture'].instate(['disabled']):
            return
        if not messagebox.askokcancel('새 영점 저장',
                '12개 관절을 의도한 기계적 영점에 맞추고 로봇을 지지했나요?\n'
                '현재 위치를 검증한 후 Orange Pi에 저장합니다.',
                parent=self.app.root,default='cancel'):
            return
        self.app.working = True
        self.result.set('새 영점 읽기 · 검증 · 저장 중…')
        self.app.refresh_controls()

        def failed(exc):
            if isinstance(exc, OSError):
                self.app.working = False
                self.app.poll_error(exc)
                return
            def cleaned(cal):
                self.app.working = False
                self.app.populate_calibration(cal)
                self.reset('저장 실패 · '+str(exc))
                self.app.notice.set(str(exc))
                self.app.refresh_controls()
            def cleanup_failed(error):
                self.app.working = False
                self.app.poll_error(error)
            self.app.submit('discard_zeros',cleaned,cleanup_failed)

        def saved(cal):
            self.app.working = False
            self.app.populate_calibration(cal)
            self.reset('새 영점 12개를 Pi에 저장했습니다.')
            self.app.notice.set('새 영점 저장 완료')
            self.app.refresh_controls()

        def captured(reply):
            self.draft = reply['zeros']
            self.live = reply['positions']
            self.app.submit('verify_zeros',verified,failed)

        def verified(reply):
            if not reply['passed']:
                failed(ValueError('검증 중 관절이 움직였습니다. 자세를 고정한 후 다시 눌러주세요.'))
                return
            self.app.submit('save_verified_zeros',saved,failed,zeros=list(reply['zeros']))

        self.app.submit('capture_zeros',captured,failed)

    def request(self, key):
        if key == 'capture':
            self.save_new_zero()
