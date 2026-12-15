"""Fail before exhausting a reserved job allowance; durable chunks remain."""
import os
from pathlib import Path
import shutil


class StorageBudget(RuntimeError):
    pass


class BudgetWriter:
    def __init__(self, stream, job):
        self.stream = stream
        self.job = Path(job)
        self.limit = int(os.environ.get('COLLECT_JOB_STORAGE_BYTES', '0'))
        self.existing = sum(p.stat().st_size for p in self.job.rglob('*') if p.is_file())
        self.written = 0
        self.next_check = 0

    def write(self, data):
        size = len(data)
        if self.limit and self.existing+self.written+size > self.limit:
            raise StorageBudget('reserved_job_storage_exceeded; retain partial chunks')
        if self.limit and self.written >= self.next_check:
            if shutil.disk_usage(self.job).free < 1024**3+size:
                raise StorageBudget('local_free_space_floor; retain partial chunks')
            self.next_check = self.written+16*1024**2
        result = self.stream.write(data)
        self.written += result
        return result

    def __getattr__(self, name):
        return getattr(self.stream, name)
