"""Small reusable doubles for workspace and persistent-job tests."""
from copy import copy

from ase2sprkkr_gui.gui.application.persistent_jobs import PersistentJob
from ase2sprkkr_gui.gui.application.run_file_deletion import FileDeletionPlan


class Parameters:
    def __init__(self, value=None, **fields):
        self.value = value
        self.copy_calls = []
        self.__dict__.update(fields)

    def copy(self, *, copy_values):
        assert copy_values
        self.copy_calls.append(copy_values)
        result = copy(self)
        result.copy_calls = []
        return result


class ImmutableParameters:
    def copy(self, *, copy_values):
        assert copy_values
        return self


class JobSource:
    history_warning = None

    def __init__(self, jobs: tuple[PersistentJob, ...]) -> None:
        self._jobs = {job.id: job for job in jobs}
        self.listeners = []
        self.subscribe_calls = 0
        self.job_changed_calls = []

    def subscribe(self, listener):
        self.subscribe_calls += 1
        self.listeners.append(listener)
        return lambda: self.listeners.remove(listener) if listener in self.listeners else None

    def jobs(self):
        return tuple(self._jobs.values())

    def job(self, job_id):
        return self._jobs.get(job_id)

    def referenced_file_deletion(self, job_id):
        return FileDeletionPlan()

    def publish(self, job: PersistentJob) -> None:
        self._jobs[job.id] = job
        for listener in tuple(self.listeners):
            listener((job.id,))

    def job_changed(self, job_id):
        self.job_changed_calls.append(job_id)
        job = self.job(job_id)
        if job is not None:
            for listener in tuple(self.listeners):
                listener((job_id,))
        return job

    def replace_jobs(self, jobs, changed_id):
        self._jobs = {job.id: job for job in jobs}
        for listener in tuple(self.listeners):
            listener((changed_id,))

    def refresh(self):
        return self.jobs()

    def load_result(self, job_id):
        raise OSError(f"No result fixture for {job_id}")


