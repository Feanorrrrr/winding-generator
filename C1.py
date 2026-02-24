import numpy as np


def _generate_distributed_c1(n_slot: int, coil_span: int) -> np.ndarray:
    C1 = np.zeros((n_slot, n_slot), dtype=int)
    idx = np.arange(n_slot)
    C1[idx, idx] = 1
    C1[(idx + coil_span) % n_slot, idx] = -1
    return C1


def generate_C1(winding_type: str, n_slot: int, n_phase: int) -> np.ndarray:

    if n_slot <= 0 or n_phase <= 0:
        raise ValueError("n_slot and n_phase must be positive integers.")

    match winding_type:
        case "fractional_slot_concentrated":
            I = np.eye(n_slot, dtype=int)
            return I - np.roll(I, shift=1, axis=0)

        case "full_pitch_distributed":
            if n_slot % 2 != 0:
                raise ValueError("full_pitch_distributed requires an even n_slot.")
            if n_slot % n_phase != 0:
                raise ValueError("n_slot must be divisible by n_phase for distributed windings.")
            return _generate_distributed_c1(n_slot=n_slot, coil_span=n_slot // 2)

        case "short_pitch_distributed":
            if n_slot % 2 != 0:
                raise ValueError("short_pitch_distributed requires an even n_slot.")
            if n_slot % n_phase != 0:
                raise ValueError("n_slot must be divisible by n_phase for distributed windings.")
            coil_span = (n_slot // 2) - 1
            if coil_span <= 0:
                raise ValueError("short_pitch_distributed requires n_slot >= 4.")
            return _generate_distributed_c1(n_slot=n_slot, coil_span=coil_span)

        case "concentric":
            # TODO: implement (paper Example 4)
            raise NotImplementedError("C1 for 'concentric' is not implemented yet.")

        case "hairpin":
            # TODO: hairpin is rank-3 tensor C1
            raise NotImplementedError("C1 for 'hairpin' is not implemented yet.")

        case _:
            raise ValueError(f"Unknown winding_type: {winding_type!r}")
