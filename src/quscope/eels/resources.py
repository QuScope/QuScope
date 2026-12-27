"""Logical resource estimates before hardware routing or gate cancellation."""


def estimate(plan, shots):
    step = plan.step()
    repeats = (len(plan.times_fs) - 1) * plan.substeps
    prep = plan.prepare(0, 1)
    return {
        "qubits": prep.num_qubits,
        "circuits": len(plan.labels),
        "shots": len(plan.labels) * shots,
        "sources": tuple(plan.sources),
        "time_samples": len(plan.times_fs),
        "max_time_fs": float(plan.times_fs[-1]),
        "max_trotter_steps": repeats,
        "depth_upper_bound": prep.depth() + repeats * step.depth() + 1,
        "max_cx": prep.count_ops().get("cx", 0)
        + repeats * step.count_ops().get("cx", 0),
    }
