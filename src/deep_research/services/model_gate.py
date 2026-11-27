"""One provider's model slots and shared start/cooldown clock, independent of agent slots."""
import time
from contextlib import contextmanager
from contextlib import nullcontext
from threading import Condition, local


class ModelGate:
    def __init__(self, parallel: int, interval: float):
        self.parallel=parallel;self.interval=interval
        self.condition=Condition();self.local=local();self.active=0
        self.next_start=0.0;self.blocked_until=0.0
        self.backend=None

    def check(self):
        callback=getattr(self.local,'check',None)
        if callback:callback()
        alive=getattr(self.local,'alive',None)
        if alive and not alive():raise RuntimeError('模型请求槽位续租失败，拒绝提交新的请求')

    @contextmanager
    def slot(self, check=None):
        if getattr(self.local,'entered',False):
            self.check();yield;return
        while True:
            if check:check()
            with self.condition:
                if self.active<self.parallel:
                    self.active+=1;break
                self.condition.wait(.2)
        self.local.entered=True;self.local.check=check;self.local.ready=False
        try:
            shared=self.backend.slot(self.check) if self.backend else nullcontext(None)
            with shared as alive:
                self.local.alive=alive
                self.check();yield
        finally:
            self.local.alive=None
            self.local.entered=False;self.local.check=None;self.local.ready=False
            with self.condition:self.active-=1;self.condition.notify_all()

    def prepare(self):
        while True:
            self.check()
            if self.backend:
                delay=self.backend.prepare()
                if delay<=0:self.local.ready=True;return
                with self.condition:self.condition.wait(min(.2,delay))
                continue
            with self.condition:
                delay=max(self.next_start,self.blocked_until)-time.monotonic()
                if delay<=0:
                    self.next_start=time.monotonic()+self.interval
                    self.local.ready=True;return
                self.condition.wait(min(.2,delay))

    def consume(self):
        if not getattr(self.local,'ready',False):self.prepare()
        self.check();self.local.ready=False

    def defer(self, seconds: float):
        if self.backend:self.backend.defer(seconds);return
        with self.condition:
            self.blocked_until=max(self.blocked_until,time.monotonic()+seconds)
            self.condition.notify_all()
