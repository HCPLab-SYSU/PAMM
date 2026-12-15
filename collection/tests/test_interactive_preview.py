import threading
from pamm.interactive_preview import LatestPreview


def test_slow_renderer_keeps_only_latest_and_does_not_block_submit():
    entered,release,done=threading.Event(),threading.Event(),threading.Event()
    seen=[]
    class Renderer:
        def render(self,value):
            if value==1:entered.set();assert release.wait(3)
            return value
        def close(self):done.set()
    published=threading.Event()
    def publish(value):
        seen.append(value)
        if value==3:published.set()
    worker=LatestPreview(Renderer,publish)
    try:
        worker.submit(1);assert entered.wait(3)
        worker.submit(2);worker.submit(3)
        release.set();assert published.wait(3)
    finally:release.set();worker.close()
    assert seen==[1,3] and done.is_set()


def test_preview_failure_is_reported_without_mutating_control():
    class Broken:
        def render(self,value):raise ValueError('render unavailable')
        def close(self):pass
    worker=LatestPreview(Broken,lambda v:None)
    worker.submit(1);worker.thread.join(3)
    assert worker.error=='ValueError: render unavailable'
    worker.close()
