"""Приёмочные проверки алгоритма."""

from __future__ import annotations

from hsr_proc_conformance import ProcessorConformance
from hsr_proc_path import PathProcessor


class TestАлгоритм(ProcessorConformance):
    """Проверки реализации перед передачей пакета."""

    processor = PathProcessor()
    distribution = "hsr-proc-path"
