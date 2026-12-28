import copy
import pickle
from concurrent.futures import ThreadPoolExecutor

import numpy as np

from pyhermes.param.logbase import configure_mpi_logging, setup_logger
from pyhermes.param.parambase import ParamBase
from pyhermes.utils import func_util
from pyhermes.utils.mpi_util import MPI
from pyhermes.utils.runtime import configure


def _local_task_params(params):
    """Take an isolated snapshot without round-tripping through MPI or pickle."""
    from pyhermes.io import SFCField

    # Keep shared inputs shared *within* the snapshot, including two vertices
    # referring to one field. A communicator is a handle, not task data.
    memo = {id(MPI.COMM_WORLD): MPI.COMM_WORLD}
    threads = max(1, int(params.get("threads") or 1))
    if threads > 1:
        for value in params.values():
            array = value.epsilon if isinstance(value, SFCField) else value
            if type(array) is not np.ndarray or id(array) in memo:
                continue
            if not array.flags.c_contiguous or array.dtype.hasobject:
                continue
            # Limit thread startup and memory contention. Small, strided and
            # object arrays use the regular deepcopy implementation below.
            workers = min(threads, 16, array.nbytes // (16 << 20))
            if workers < 2:
                continue
            target = np.empty_like(array)
            src = np.array_split(array.ravel(), workers)
            dst = np.array_split(target.ravel(), workers)
            with ThreadPoolExecutor(max_workers=workers) as pool:
                list(pool.map(np.copyto, dst, src))
            memo[id(array)] = target
    return copy.deepcopy(params, memo)


class TaskBase(object):

    def __init__(self, param_task):
        # Set MPI related
        self.comm       = MPI.COMM_WORLD
        self.rank       = self.comm.Get_rank()
        self.size       = self.comm.Get_size()
        self.comm_local = self.comm.Split_type(MPI.COMM_TYPE_SHARED)
        self.size_local = self.comm_local.Get_size()
        configure_mpi_logging(rank=self.rank, size=self.size)
        # Set new style logging, added by dingding, 20231113
        self.logger = setup_logger(__name__, self.__class__.__name__)
        params = None
        # Merge with the defaults on rank zero.
        if self.rank == 0:
            # Create an instance of ParamBase
            param_base_instance = ParamBase()
            # Read task default paramters
            param_base_instance.read_default(self.__class__)
            _params_task_default=param_base_instance.default_params
            _params_task_user = param_task
            _task_name_user = list(_params_task_user.keys())
            _task_name = self.task_name
            if _task_name not in _task_name_user:
                self.logger.error(f"Mismatch of task name, expected <{_task_name}>, but it was not found in the provided task(s) <{_task_name_user}>")
                func_util.safe_exit(1)
            # Update params to users input
            param_base_instance.recursive_update(
                default_dict=_params_task_default,
                new_dict=_params_task_user,
                section=_task_name
                )
            params = _params_task_default[_task_name]

        if self.size == 1:
            self.task_params = _local_task_params(params)
        else:
            params_serialized = None
            if self.rank == 0:
                param_task[self.task_name] = params
                params_serialized = pickle.dumps(params)
            params_serialized = self.comm.bcast(params_serialized, root=0)
            self.task_params = pickle.loads(params_serialized)
            self.comm.Barrier()
        self.threads = self.task_params.get('threads', None)

    def sync_runtime_options(self, context=None, blank_line=False):
        threads = self.task_params.get('threads', self.threads)
        self.threads = threads
        if threads is not None:
            self.threads = max(1, int(threads))
            self.task_params['threads'] = self.threads
            configure(threads=self.threads)
        if self.rank == 0:
            if blank_line:
                print("")
            prefix = f"{context}: " if context else ""
            if self.threads is None:
                self.logger.info(f"{prefix}running on {self.size} MPI ranks")
            else:
                self.logger.info(
                    f"{prefix}running on {self.size} MPI ranks with {self.threads} threads per rank"
                )

    def run(self):
        try:
            pass
        except Exception as e:
            self.logger.error(f"Error in process {self.rank}: {str(e)}")
            func_util.safe_exit(1)
