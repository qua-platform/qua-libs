"""Keep small superconducting test batches from repeatedly spawning Qiskit worker pools."""

import os

# Qiskit reads its process budget at import. Callers can override this test default.
os.environ.setdefault("QISKIT_NUM_PROCS", "1")
