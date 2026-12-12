import sys

import tirx_kernels.tirx_lite as txl
from tirx_harness.megaverify import extension

extension.install()

from tirx_harness.megaverify import (
    contracts,
    permission,
)
from tirx_harness.megaverify.api import (
    Link,
    arm,
    give,
    init,
    launch_available,
    link,
    take,
    task,
)

__all__ = [
    "Link",
    "arm",
    "contracts",
    "give",
    "init",
    "launch_available",
    "link",
    "permission",
    "take",
    "task",
]

txl.mk = sys.modules[__name__]
