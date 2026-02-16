import os
import sys
import typing

# pylint: disable=E0401

import attr
import dask  # type: ignore
import dask_gateway  # type: ignore
from dask.distributed import fire_and_forget  # type: ignore


@attr.s(frozen=True)
class GatewayWrapper:  # pylint: disable=R0902
    """Dask Gateway intefrace to simplify cluster setup."""

    _number_of_workers: int = attr.ib()
    _username: str = attr.ib()
    _worker_cores: int = attr.ib()
    _worker_memory: int = attr.ib()
    _worker_gpu_enabled: bool = attr.ib()
    _gateway: dask_gateway.Gateway = attr.ib(factory=dask_gateway.Gateway)
    _options: dask_gateway.Options = attr.ib(init=False)
    _cluster: dask_gateway.client.GatewayCluster = attr.ib(init=False)
    _client: dask_gateway.client.Client = attr.ib(init=False)

    def __attrs_post_init__(self):
        object.__setattr__(self, '_options', self._gateway.cluster_options())
        self._options.worker_cores = self._worker_cores
        self._options.worker_memory = self._worker_memory
        self._options.username = self._username
        self._options.worker_gpu_enabled = self._worker_gpu_enabled
        object.__setattr__(
            self,
            '_cluster',
            self._gateway.new_cluster(
                cluster_options=self._options,
                shutdown_on_close=False
            )
        )
        self._scale_cluster()
        object.__setattr__(self, '_client', self._cluster.get_client())
        sys.path.append('/home/jovyan')

    def get_client(self):
        return self._client

    def _scale_cluster(self):
        """Scale the Dask cluster.

        Method requests creation or deletion of workers and waits
        until number of workers matches the desired number.
        """
        self._cluster.scale(self._number_of_workers)

    def scale(self, number_of_workers: int):
        """Scale the Dask cluster to received number of workers.

        Method requests creation or deletion of workers and waits
        until number of workers matches the desired number
        passed as an argument.
        """
        object.__setattr__(self, '_number_of_workers', number_of_workers)
        self._scale_cluster()

    def submit(
            self,
            submit_function,
            *args,
            use_fire_and_forget=False
    ) -> typing.Union[dask.distributed.Future, None]:
        """Submit to client a function together with it's arguments directly or
        via `dask.distributed.fire_and_forget`.

        First argument of a function to be submitted should be a placeholder
        to a Dask client, which will be passed by the GatewayWrapper instance
        internally.

        If `use_fire_and_forget` keyword parameter is set to True,
        the `submit_function` call will be passed to `fire_and_forget`
        function from `dask.distributed` module and thus there will be
        no return value. Otherwise the returned value will be as defined
        in the passed `submit_function` wrapped in a Dask Future object.

        Takes following positional arguments:
            - a function to be submitted
            - any number of positional arguments to the passed function

        Example definition of a `submit_function`:

        def my_function_to_be_submitted(client, a_list):
            return sum(a_list)
        """
        if use_fire_and_forget:
            return fire_and_forget(submit_function(self._client, *args))
        return submit_function(self._client, *args)

    @staticmethod
    def delete_daskclusters():
        """Delete daskcluster objects from the Kubernetes namespace.

        Daskcluster is a CRD (Custom Resource Definition) in Kubernetes that
        represents a running Dask cluster (Scheduler and Workers). It is
        created every time a new instance of GatewayWrapper is created and
        has to be cleaned up together with a scheduler and workers when
        deleting the instance of GatewayWrapper.

        Use it explicitly if daskcluster objects were not cleaned up properly
        by GatewayWrapper destructor. It is a static method, which means it
        can be used without an existing instance of GatewayWrapper.

        Existence of daskcluster Kubernetes objects can be checked with command
        `kubectl get daskclusters --output name` in a bash console.
        """
        os.system('kubectl delete $(kubectl get daskclusters --output name)')

    def shutdown(self):
        """Delete Dask Cluster elements - scheduler and workers, as well as
        related daskcluster object."""
        self._cluster.shutdown()
        self.delete_daskclusters()
