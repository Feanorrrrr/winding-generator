# This file generates the C1 winding connection matrix.
# It provides implementations for supported winding types.

import numpy as np


def _generate_distributed_c1(nSlot: int, nPhase: int, coilSpan: int) -> np.ndarray:
    if nSlot % nPhase != 0:
        raise ValueError("nSlot must be divisible by nPhase for distributed windings.")
    c1Matrix = np.zeros((nSlot, nSlot), dtype=int)
    slotIndex = np.arange(nSlot)
    c1Matrix[slotIndex, slotIndex] = 1
    c1Matrix[(slotIndex + coilSpan) % nSlot, slotIndex] = -1
    return c1Matrix


def _generate_concentric_c1(nSlot: int, nPhase: int) -> np.ndarray:
    """
    Build C1 for concentric winding using a generalized Example-4 pattern.

    Construction (0-based electrical order by columns):
    - For columns where col % nPhase == 0, use an outer section with span = nSlot / nPhase.
    - For the remaining columns in each nPhase-sized block, map them to the same
      inner section endpoint pair of that block.

    This reproduces the paper's 18-slot/3-phase concentric C1 exactly and extends
    the same geometric pattern to other (nSlot, nPhase) combinations.
    """
    shiftValue = nSlot // nPhase
    c1Matrix = np.zeros((nSlot, nSlot), dtype=int)

    for colIndex in range(nSlot):
        if colIndex % nPhase == 0:
            startSlot = colIndex
            endSlot = colIndex + shiftValue
        else:
            blockEnd = ((colIndex // nPhase) + 1) * nPhase - 1
            startSlot = blockEnd
            endSlot = blockEnd + shiftValue + (nPhase - 1)

        startSlot %= nSlot
        endSlot %= nSlot
        if startSlot == endSlot:
            raise ValueError(
                "Invalid concentric geometry for given nSlot/nPhase: "
                "coil sides collapse to the same slot."
            )

        c1Matrix[startSlot, colIndex] = 1
        c1Matrix[endSlot, colIndex] = -1

    return c1Matrix


def generate_C1(windingType: str, nSlot: int, nPhase: int) -> np.ndarray:

    if nSlot <= 0 or nPhase <= 0:
        raise ValueError("nSlot and nPhase must be positive integers.")

    match windingType:
        case "fractional_slot_concentrated":
            identityMatrix = np.eye(nSlot, dtype=int)
            return identityMatrix - np.roll(identityMatrix, shift=1, axis=0)

        case "full_pitch_distributed":
            if nSlot % 2 != 0:
                raise ValueError("full_pitch_distributed requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for distributed windings.")
            return _generate_distributed_c1(nSlot=nSlot, nPhase=nPhase, coilSpan=nSlot // 2)

        case "short_pitch_distributed":
            if nSlot % 2 != 0:
                raise ValueError("short_pitch_distributed requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for distributed windings.")
            coilSpan = (nSlot // 2) - 1
            if coilSpan <= 0:
                raise ValueError("short_pitch_distributed requires nSlot >= 4.")
            return _generate_distributed_c1(nSlot=nSlot, nPhase=nPhase, coilSpan=coilSpan)

        case "concentric":
            if nSlot % 2 != 0:
                raise ValueError("concentric requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for concentric winding.")
            return _generate_concentric_c1(nSlot=nSlot, nPhase=nPhase)

        case "hairpin":
            # TODO: hairpin is rank-3 tensor C1
            raise NotImplementedError("C1 for 'hairpin' is not implemented yet.")

        case _:
            raise ValueError(f"Unknown windingType: {windingType!r}")
