import logging
import math
from typing import Dict, Optional, Tuple

from ...driver.exceptions import LocalSSDNotSupportedError

log = logging.getLogger('utils')

GCP_MAX_PERSISTENT_SSD_SIZE_GIB = 64 * 1024

GCP_MACHINE_FAMILY = 'n1'

# The share of autoscaled pool instances created as n4 rather than GCP_MACHINE_FAMILY, while n4 is
# rolled out gradually: n4's CPU and Hyperdisk quotas are too small to move the pools over at once.
# Jobs are still sized for GCP_MACHINE_FAMILY, which never has more memory per core than n4.
GCP_POOL_N4_FRACTION = 0.2

MEMORY_PER_CORE_MIB = {
    ('n1', 'standard'): 3840,
    ('n1', 'highmem'): 6656,
    ('n1', 'highcpu'): 924,
    ('n2', 'standard'): 4096,
    ('n2', 'highmem'): 8192,
    ('n2', 'highcpu'): 1024,
    ('n4', 'standard'): 4096,
    ('n4', 'highmem'): 8192,
    ('n4', 'highcpu'): 2048,
}


def gib_to_bytes(gib):
    return int(gib * 1024**3)


def mib_to_bytes(mib):
    return int(mib * 1024**2)


class GPUConfig:
    def __init__(self, num_gpus: int, gpu_type: str):
        self.num_gpus = num_gpus
        self.gpu_type = gpu_type


class MachineTypeParts:
    def __init__(self, machine_family: str, worker_type: str, cores: int, memory: int, gpu_config: Optional[GPUConfig]):
        self.machine_family = machine_family
        self.worker_type = worker_type
        self.cores = cores
        self.memory = memory
        self.gpu_config = gpu_config


# Standard cores: 1 2 4 8 16 32 64
# Standard mem: 3.75 * cores
n1_standard_t4_machines = {
    f'n1-standard-{cores}+nvidia-tesla-t4+1': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(3.75 * cores),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='t4'),
        machine_family='n1',
        worker_type='standard',
    )
    for cores in [1, 2, 4, 8, 16, 32, 64]
}

# Highmem cores: 2 4 8 16 32 64 96
# Highmem mem: 6.5 * cores
n1_highmem_t4_machines = {
    f'n1-highmem-{cores}+nvidia-tesla-t4+1': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(6.5 * cores),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='t4'),
        machine_family='n1',
        worker_type='highmem',
    )
    for cores in [2, 4, 8, 16, 32, 64, 96]
}

# Highcpu cores: 2 4 8 16 32 64 96
# Highcpu mem: 924 * cores (in MB!!!)
n1_highcpu_t4_machines = {
    f'n1-highcpu-{cores}+nvidia-tesla-t4+1': MachineTypeParts(
        cores=cores,
        memory=mib_to_bytes(924 * cores),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='t4'),
        machine_family='n1',
        worker_type='highcpu',
    )
    for cores in [2, 4, 8, 16, 32, 64, 96]
}

# Standard cores: 1 2 4 8 16 32 64
# Standard mem: 3.75 * cores
n1_standard_machines = {
    f'n1-standard-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(3.75 * cores),
        gpu_config=None,
        machine_family='n1',
        worker_type='standard',
    )
    for cores in [1, 2, 4, 8, 16, 32, 64]
}

# Highmem cores: 2 4 8 16 32 64 96
# Highmem mem: 6.5 * cores
n1_highmem_machines = {
    f'n1-highmem-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(6.5 * cores),
        gpu_config=None,
        machine_family='n1',
        worker_type='highmem',
    )
    for cores in [2, 4, 8, 16, 32, 64, 96]
}

# Highcpu cores: 2 4 8 16 32 64 96
# Highcpu mem: 924 * cores (in MB!!!)
n1_highcpu_machines = {
    f'n1-highcpu-{cores}': MachineTypeParts(
        cores=cores,
        memory=mib_to_bytes(924 * cores),
        gpu_config=None,
        machine_family='n1',
        worker_type='highcpu',
    )
    for cores in [2, 4, 8, 16, 32, 64, 96]
}

# N2 Standard cores: 2 4 8 16 32 48 64 80 96 128
# N2 Standard mem: 4 * cores GiB
n2_standard_machines = {
    f'n2-standard-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(4 * cores),
        gpu_config=None,
        machine_family='n2',
        worker_type='standard',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80, 96, 128]
}

# N2 Highmem cores: 2 4 8 16 32 48 64 80 96
# N2 Highmem mem: 8 * cores GiB
n2_highmem_machines = {
    f'n2-highmem-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(8 * cores),
        gpu_config=None,
        machine_family='n2',
        worker_type='highmem',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80, 96]
}

# N2 Highcpu cores: 2 4 8 16 32 48 64 80 96
# N2 Highcpu mem: 1024 * cores MiB
n2_highcpu_machines = {
    f'n2-highcpu-{cores}': MachineTypeParts(
        cores=cores,
        memory=mib_to_bytes(1024 * cores),
        gpu_config=None,
        machine_family='n2',
        worker_type='highcpu',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80, 96]
}

# N4 machines cores: 2, 4, 8, 16, 32, 48, 64, 80

# N4 Standard mem: 4 * cores GiB
n4_standard_machines = {
    f'n4-standard-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(4 * cores),
        gpu_config=None,
        machine_family='n4',
        worker_type='standard',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80]
}

# N4 Highmem mem: 8 * cores GiB
n4_highmem_machines = {
    f'n4-highmem-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(8 * cores),
        gpu_config=None,
        machine_family='n4',
        worker_type='highmem',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80]
}

# N4 Highcpu mem: 2 * cores GiB
n4_highcpu_machines = {
    f'n4-highcpu-{cores}': MachineTypeParts(
        cores=cores,
        memory=gib_to_bytes(2 * cores),
        gpu_config=None,
        machine_family='n4',
        worker_type='highcpu',
    )
    for cores in [2, 4, 8, 16, 32, 48, 64, 80]
}

MACHINE_TYPE_TO_PARTS = {
    **n1_standard_t4_machines,
    **n1_highmem_t4_machines,
    **n1_highcpu_t4_machines,
    **n1_standard_machines,
    **n1_highmem_machines,
    **n1_highcpu_machines,
    **n2_standard_machines,
    **n2_highmem_machines,
    **n2_highcpu_machines,
    **n4_standard_machines,
    **n4_highmem_machines,
    **n4_highcpu_machines,
    'n2-highmem-128': MachineTypeParts(
        cores=128,
        memory=gib_to_bytes(864),
        gpu_config=None,
        machine_family='n2',
        worker_type='highmem',
    ),
    'g2-standard-4': MachineTypeParts(
        cores=4,
        memory=gib_to_bytes(16),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-8': MachineTypeParts(
        cores=8,
        memory=gib_to_bytes(32),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-12': MachineTypeParts(
        cores=12,
        memory=gib_to_bytes(48),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-16': MachineTypeParts(
        cores=16,
        memory=gib_to_bytes(64),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-24': MachineTypeParts(
        cores=24,
        memory=gib_to_bytes(96),
        gpu_config=GPUConfig(num_gpus=2, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-32': MachineTypeParts(
        cores=32,
        memory=gib_to_bytes(128),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-48': MachineTypeParts(
        cores=48,
        memory=gib_to_bytes(192),
        gpu_config=GPUConfig(num_gpus=4, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'g2-standard-96': MachineTypeParts(
        cores=96,
        memory=gib_to_bytes(384),
        gpu_config=GPUConfig(num_gpus=8, gpu_type='l4'),
        machine_family='g2',
        worker_type='standard',
    ),
    'a2-highgpu-1g': MachineTypeParts(
        cores=12,
        memory=gib_to_bytes(85),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='a100-40gb'),
        machine_family='a2',
        worker_type='highgpu',
    ),
    'a2-highgpu-2g': MachineTypeParts(
        cores=24,
        memory=gib_to_bytes(170),
        gpu_config=GPUConfig(num_gpus=2, gpu_type='a100-40gb'),
        machine_family='a2',
        worker_type='highgpu',
    ),
    'a2-highgpu-4g': MachineTypeParts(
        cores=48,
        memory=gib_to_bytes(340),
        gpu_config=GPUConfig(num_gpus=4, gpu_type='a100-40gb'),
        machine_family='a2',
        worker_type='highgpu',
    ),
    'a2-highgpu-8g': MachineTypeParts(
        cores=96,
        memory=gib_to_bytes(680),
        gpu_config=GPUConfig(num_gpus=8, gpu_type='a100-40gb'),
        machine_family='a2',
        worker_type='highgpu',
    ),
    'a2-megagpu-16g': MachineTypeParts(
        cores=96,
        memory=gib_to_bytes(1360),
        gpu_config=GPUConfig(num_gpus=16, gpu_type='a100-40gb'),
        machine_family='a2',
        worker_type='megagpu',
    ),
    'a2-ultragpu-1g': MachineTypeParts(
        cores=12,
        memory=gib_to_bytes(170),
        gpu_config=GPUConfig(num_gpus=1, gpu_type='a100-80gb'),
        machine_family='a2',
        worker_type='ultragpu',
    ),
    'a2-ultragpu-2g': MachineTypeParts(
        cores=24,
        memory=gib_to_bytes(340),
        gpu_config=GPUConfig(num_gpus=2, gpu_type='a100-80gb'),
        machine_family='a2',
        worker_type='ultragpu',
    ),
    'a2-ultragpu-4g': MachineTypeParts(
        cores=48,
        memory=gib_to_bytes(680),
        gpu_config=GPUConfig(num_gpus=4, gpu_type='a100-80gb'),
        machine_family='a2',
        worker_type='ultragpu',
    ),
    'a2-ultragpu-8g': MachineTypeParts(
        cores=96,
        memory=gib_to_bytes(1360),
        gpu_config=GPUConfig(num_gpus=8, gpu_type='a100-80gb'),
        machine_family='a2',
        worker_type='ultragpu',
    ),
}

# Placeholder for eventual n2 pool worker support
n2_gcp_valid_cores_for_pool_worker_type = {
    'standard': [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
    'highmem': [2, 4, 8, 16, 32, 48, 64, 80, 96, 128],
    'highcpu': [2, 4, 8, 16, 32, 48, 64, 80, 96],
}

gcp_valid_cores_for_pool_worker_type = {
    'highcpu': [2, 4, 8, 16, 32, 64, 96],
    'standard': [1, 2, 4, 8, 16, 32, 64, 96],
    'highmem': [2, 4, 8, 16, 32, 64, 96],
}
gcp_valid_machine_types = list(MACHINE_TYPE_TO_PARTS.keys())

gcp_memory_to_worker_type = {'lowmem': 'highcpu', 'standard': 'standard', 'highmem': 'highmem'}


def gcp_machine_type_to_parts(machine_type: str) -> Optional[MachineTypeParts]:
    return MACHINE_TYPE_TO_PARTS.get(machine_type)


def gcp_machine_type_to_cores_and_memory_bytes(machine_type: str) -> Tuple[int, int]:
    maybe_machine_type_parts = MACHINE_TYPE_TO_PARTS.get(machine_type)
    if maybe_machine_type_parts is None:
        raise ValueError(f'bad machine_type: {machine_type}')
    cores = maybe_machine_type_parts.cores
    memory_bytes = maybe_machine_type_parts.memory
    return cores, memory_bytes


def family_worker_type_cores_to_gcp_machine_type(family: str, worker_type: str, cores: int) -> str:
    return f'{family}-{worker_type}-{cores}'


def gcp_pool_rollout_machine_type(cores: int, worker_type: str, draw: float) -> Optional[str]:
    """The n4 machine type a new autoscaled pool instance is rolled out onto, given a uniform random
    `draw` in [0, 1): an n4 machine type for a GCP_POOL_N4_FRACTION share of draws, and None for the
    rest or when n4 has no machine type with this worker type and core count."""
    n4_machine_type = family_worker_type_cores_to_gcp_machine_type('n4', worker_type, cores)
    if draw < GCP_POOL_N4_FRACTION and n4_machine_type in MACHINE_TYPE_TO_PARTS:
        return n4_machine_type
    return None


def gcp_worker_memory_per_core_mib(machine_family: str, worker_type: str) -> int:
    machine_worker_key = (machine_family, worker_type)
    assert machine_worker_key in MEMORY_PER_CORE_MIB, machine_worker_key
    return MEMORY_PER_CORE_MIB[machine_worker_key]


def gcp_requested_to_actual_storage_bytes(storage_bytes, allow_zero_storage):
    if storage_bytes > GCP_MAX_PERSISTENT_SSD_SIZE_GIB * 1024**3:
        return None
    if allow_zero_storage and storage_bytes == 0:
        return storage_bytes
    # minimum storage for a GCE instance is 10Gi
    return max(10 * 1024**3, storage_bytes)


def gcp_is_valid_storage_request(storage_in_gib: int) -> bool:
    return 10 <= storage_in_gib <= GCP_MAX_PERSISTENT_SSD_SIZE_GIB


GCP_LOCAL_SSD_PARTITION_SIZE_GIB = 375

# N2 machines require local SSDs in specific quantities that vary by vCPU count.
# Source: https://docs.cloud.google.com/compute/docs/general-purpose-machines#n2-standard
N2_MIN_LOCAL_SSD_COUNT_BY_CORES = {
    2: 1,
    4: 1,
    8: 1,
    16: 2,
    32: 4,
    48: 8,
    64: 8,
    80: 8,
    96: 16,
    128: 16,
}


# N4 has no Persistent Disk or Local SSD support at all — it is Hyperdisk-only.
# https://docs.cloud.google.com/compute/docs/general-purpose-machines#n4-standard_1
def gcp_boot_disk_type(machine_family: str) -> str:
    if machine_family == 'n4':
        return 'hyperdisk-balanced'
    return 'pd-ssd'


def gcp_data_disk_type(machine_family: str) -> str:
    if machine_family == 'n4':
        return 'hyperdisk-balanced'
    return 'pd-ssd'


def gcp_external_storage_disk_type(machine_family: str) -> str:
    """The type of the disk a pool worker creates and attaches for a job whose storage request
    doesn't fit on the instance's data disk."""
    if machine_family == 'n4':
        return 'hyperdisk-balanced'
    return 'pd-ssd'


def gcp_data_disk_device_name(machine_family: str, machine_type: str) -> str:
    # Hyperdisk (n4) is NVMe-attached, like g2's local NVMe SSD, rather than the SCSI 'sdb'
    # device used by classic Persistent Disk.
    if machine_family == 'n4' or 'g2' in machine_type:
        return 'nvme0n2'
    return 'sdb'


# Provisioned IOPS and throughput for Hyperdisk Balanced volumes. GCE bills a monthly rate for
# anything provisioned above the free baselines (see gcp_hyperdisk_performance_overrides).
# https://docs.cloud.google.com/compute/docs/disks/hd-types/hyperdisk-balanced (see "Hyperdisk
# Balanced pricing" / "baseline performance").
#
# If we don't specify these values explicitly, GCP scales IOPS and throughput with disk size.
GCP_HYPERDISK_BALANCED_IOPS = 3000
GCP_HYPERDISK_BALANCED_THROUGHPUT_MIB_PER_SEC = 350


def gcp_hyperdisk_performance_overrides(disk_type: str) -> Dict[str, str]:
    """Extra disk fields (in an instance's `disks[].initializeParams`, or in the body of a
    standalone disk insert) to pin a Hyperdisk-family disk's provisioned IOPS and throughput, so
    GCP does not scale them with disk size.

    The first 3,000 provisioned IOPS and 140 MiB/s of provisioned throughput on a Hyperdisk
    Balanced volume are free; anything above these baselines is billed. IOPS is pinned at the
    free baseline (GCP_HYPERDISK_BALANCED_IOPS). Throughput is deliberately pinned above it
    (GCP_HYPERDISK_BALANCED_THROUGHPUT_MIB_PER_SEC), and the excess is billed.

    Returns {} for non-Hyperdisk disk types, since provisionedIops/provisionedThroughput are
    rejected by the API for e.g. pd-ssd."""
    if disk_type == 'hyperdisk-balanced':
        return {
            'provisionedIops': str(GCP_HYPERDISK_BALANCED_IOPS),
            'provisionedThroughput': str(GCP_HYPERDISK_BALANCED_THROUGHPUT_MIB_PER_SEC),
        }
    return {}


def gcp_local_ssd_count(machine_family: str, cores: int) -> int:
    if machine_family == 'n4':
        # n4 supports zero local SSDs; never fall through to the generic non-n2 `return 1`
        raise LocalSSDNotSupportedError(machine_family)
    if machine_family != 'n2':
        return 1
    count = N2_MIN_LOCAL_SSD_COUNT_BY_CORES.get(cores)
    if count is not None:
        return count
    for threshold_cores in sorted(N2_MIN_LOCAL_SSD_COUNT_BY_CORES.keys(), reverse=True):
        if cores >= threshold_cores:
            return N2_MIN_LOCAL_SSD_COUNT_BY_CORES[threshold_cores]
    return 1


def gcp_local_ssd_size(machine_family: str, cores: int) -> int:
    return GCP_LOCAL_SSD_PARTITION_SIZE_GIB * gcp_local_ssd_count(machine_family, cores)


def machine_type_to_gpu(machine_type: str) -> Optional[str]:
    machine_type_parts = MACHINE_TYPE_TO_PARTS.get(machine_type)
    if (machine_type_parts is None) or (machine_type_parts.gpu_config is None):
        return None
    return machine_type_parts.gpu_config.gpu_type


def is_gpu(machine_family: str) -> bool:
    return machine_type_to_gpu(machine_family) is not None


def machine_type_to_gpu_num(machine_type: str) -> int:
    assert machine_type in MACHINE_TYPE_TO_PARTS
    machine_type_parts = MACHINE_TYPE_TO_PARTS[machine_type]
    if machine_type_parts.gpu_config is None:
        return 0
    return machine_type_parts.gpu_config.num_gpus


def gcp_cores_mcpu_to_memory_bytes(mcpu: int, machine_family: str, worker_type: str) -> int:
    memory_mib = gcp_worker_memory_per_core_mib(machine_family, worker_type)
    memory_bytes = int(memory_mib * 1024**2)
    return int((mcpu / 1000) * memory_bytes)


def gcp_adjust_cores_for_memory_request(
    cores_in_mcpu: int, memory_in_bytes: int, machine_family: str, worker_type: str
) -> int:
    memory_per_core_mib = gcp_worker_memory_per_core_mib(machine_family, worker_type)
    memory_per_core_bytes = int(memory_per_core_mib * 1024**2)
    min_cores_mcpu = math.ceil((memory_in_bytes / memory_per_core_bytes) * 1000)
    return max(cores_in_mcpu, min_cores_mcpu)
