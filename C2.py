import numpy as np


def _generate_distributed_c2(n_slot: int, n_phase: int, winding_type: str) -> np.ndarray:
    """
    Build C2 using the paper-style connection rule for distributed windings.

    - Rows: electrical order of coils.
    - Cols: phase order.
    - Values: +1 (counterclockwise), -1 (clockwise), 0 (not connected).
    """
    # q: number of coils mapped to each phase column in C2.
    q = n_slot // n_phase
    C2 = np.zeros((n_slot, n_phase), dtype=int)

    if winding_type == "full_pitch_distributed":
        n_cw = q - 2
        row_offset = 0
    elif winding_type == "short_pitch_distributed":
        n_cw = q - 3
        row_offset = 1
    else:
        raise ValueError(f"Unsupported distributed type: {winding_type!r}")

    if n_cw <= 0:
        raise ValueError("Distributed C2 pattern requires n_slot/n_phase >= 4.")

    shift = n_slot // n_phase
    n_ccw = q - n_cw
    base_rows = np.concatenate(
        [
            np.arange(row_offset, row_offset + n_cw, dtype=int),
            np.arange(row_offset + shift + n_cw, row_offset + shift + q, dtype=int),
        ]
    ) % n_slot
    base_sign = np.concatenate(
        [
            -np.ones(n_cw, dtype=int),
            np.ones(n_ccw, dtype=int),
        ]
    )

    # Phase placement order around the machine uses symmetric +/- shift from A:
    # [A, +1 shift, -1 shift, +2 shift, -2 shift, ...].
    # For n_phase=3, this yields [A, B, C] with B=+shift and C=-shift.
    step_order = [0]
    step = 1
    while len(step_order) < n_phase:
        step_order.append(step)
        if len(step_order) < n_phase:
            step_order.append(-step)
        step += 1

    for ph, step_mul in enumerate(step_order):
        rows = (base_rows + step_mul * shift) % n_slot
        C2[rows, ph] = base_sign

    return C2


def generate_C2(winding_type: str, n_slot: int, n_phase: int) -> np.ndarray:

    if n_slot <= 0 or n_phase <= 0:
        raise ValueError("n_slot and n_phase must be positive integers.")

    match winding_type:
        case "fractional_slot_concentrated":
            if n_slot % (2 * n_phase) == 0:
                belt = n_slot // (2 * n_phase)
                phase_seq = np.repeat(np.arange(n_phase), belt)
                phase_seq = np.tile(phase_seq, 2)
                phase_seq = np.roll(phase_seq, -1)

                sign = np.zeros(n_slot, dtype=int)
                sign[0] = 1
                half = n_slot // 2
                for i in range(1, n_slot):
                    if i % half == (half - 1):
                        sign[i] = sign[i - 1]
                    else:
                        sign[i] = -sign[i - 1]

                C2 = np.zeros((n_slot, n_phase), dtype=int)
                C2[np.arange(n_slot), phase_seq] = sign
                return C2

            i = np.arange(n_slot)
            theta_coil = 2.0 * np.pi * i / n_slot
            theta_k = (2.0 * np.pi / n_phase) * np.arange(n_phase)
            diff = theta_coil[:, None] - theta_k[None, :]
            diff = (diff + np.pi) % (2.0 * np.pi) - np.pi
            proj = np.cos(diff)
            k_idx = np.argmax(np.abs(proj), axis=1)
            rel = diff[np.arange(n_slot), k_idx]
            sgn = np.where(np.cos(rel) >= 0.0, 1, -1)

            C2 = np.zeros((n_slot, n_phase), dtype=int)
            C2[np.arange(n_slot), k_idx] = sgn
            return C2

        case "full_pitch_distributed":
            if n_slot % 2 != 0:
                raise ValueError("full_pitch_distributed requires an even n_slot.")
            if n_slot % n_phase != 0:
                raise ValueError("n_slot must be divisible by n_phase for distributed windings.")
            return _generate_distributed_c2(
                n_slot=n_slot,
                n_phase=n_phase,
                winding_type="full_pitch_distributed",
            )

        case "short_pitch_distributed":
            if n_slot % 2 != 0:
                raise ValueError("short_pitch_distributed requires an even n_slot.")
            if n_slot % n_phase != 0:
                raise ValueError("n_slot must be divisible by n_phase for distributed windings.")
            return _generate_distributed_c2(
                n_slot=n_slot,
                n_phase=n_phase,
                winding_type="short_pitch_distributed",
            )

        case "concentric":
            raise NotImplementedError("C2 for 'concentric' is not implemented yet.")

        case "hairpin":
            raise NotImplementedError("C2 for 'hairpin' is not implemented yet.")

        case _:
            raise ValueError(f"Unknown winding_type: {winding_type!r}")
