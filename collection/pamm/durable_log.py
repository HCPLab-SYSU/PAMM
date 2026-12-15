"""Mirror diagnostic output into its persistent job directory."""
import sys
import threading


class DurableLog:
    def __init__(self,path):
        self.path=path
        self.lock=threading.RLock()

    def __enter__(self):
        self.file=self.path.open('x',buffering=1)
        self.original=(sys.stdout,sys.stderr)
        log=self
        class Tee:
            def __init__(self,stream): self.stream=stream
            def write(self,value):
                with log.lock:
                    count=self.stream.write(value)
                    log.file.write(value)
                    log.file.flush()
                    return count
            def flush(self):
                with log.lock:
                    self.stream.flush()
                    log.file.flush()
            def __getattr__(self,name): return getattr(self.stream,name)
        sys.stdout,sys.stderr=(Tee(stream) for stream in self.original)
        return self

    def __exit__(self,*_):
        with self.lock:
            sys.stdout,sys.stderr=self.original
            self.file.close()
