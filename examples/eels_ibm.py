"""Four-qubit EELS validation. Runs locally unless --submit is explicitly supplied.

--submit sends one job and exits. --job-id analyzes it once it has finished.
"""

import argparse
import json
import logging
from pathlib import Path

import numpy as np

from quscope import get_backend
from quscope.eels import HubbardChain, MomentumEELS


def open_backend():
    """Pin the job to an available Open Plan instance, with no paid fallback."""
    from quscope.quantum_ctem import get_ibm_service

    service = get_ibm_service(use_cloud=False)
    instances = [item["crn"] for item in service.instances() if item["plan"] == "open"]
    if not instances:
        raise RuntimeError("No IBM Open Plan instance available")
    return get_backend("ibm", instance=instances[0])


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--job-id", help="Analyze a previous submission of this example")
    mode.add_argument(
        "--submit",
        action="store_true",
        help="Submit one 22-circuit job to IBM Open Plan and print its ID",
    )
    parser.add_argument(
        "--output", type=Path, help="New file for logical counts and run metadata"
    )
    args = parser.parse_args()
    if args.output is not None and args.output.exists():
        parser.error("Output already exists")
    logging.basicConfig(level=logging.WARNING)
    logging.getLogger("quscope.quantum_ctem.backends.ibm").setLevel(logging.INFO)
    hardware = args.submit or args.job_id
    backend = open_backend() if hardware else get_backend("simulator", seed=17)
    model = HubbardChain(2, hopping=1, U=2)
    exp = MomentumEELS(
        model, backend=backend, shots=1024, dt_fs=0.25, energy_resolution=2
    )
    if args.submit:
        print(exp.resource_summary(), flush=True)
        job_id = exp.submit()
        print("Submitted IBM job", job_id, "on", backend.name)
        print("Retrieve it with: python examples/eels_ibm.py --job-id", job_id)
        return
    if args.job_id:
        status = backend.job_status(args.job_id)
        print("IBM job", args.job_id, status)
        if status != "DONE":
            return
        result = exp.retrieve(args.job_id)
    else:
        print(backend.name, exp.resource_summary(), flush=True)
        result = exp.run()
    if args.output:
        with args.output.open("x") as handle:
            json.dump(
                {
                    "resources": result.resource_summary(),
                    "labels": list(result.records),
                    "counts": list(result.records.values()),
                    "times_fs": result.times_fs.tolist(),
                    "model": vars(model),
                    "energy_resolution": exp.energy_resolution,
                },
                handle,
            )
    exact = exp.reference()
    print("Accepted shots", result.resources["accepted_shots"])
    print(
        "Relative charge map error",
        np.linalg.norm(result.charge - exact.charge) / np.linalg.norm(exact.charge),
    )
    for name, response in [("Measured", result), ("Exact", exact)]:
        print(
            name,
            "zone-edge peak (eV)",
            response.energy_ev[response.charge[-1].argmax()],
        )


if __name__ == "__main__":
    main()
