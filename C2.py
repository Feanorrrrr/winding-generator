# This file generates the C2 phase assignment matrix.
# It provides implementations for supported winding types.

import numpy as np


def _generate_distributed_c2(nSlot: int, nPhase: int, windingType: str) -> np.ndarray:
    """
    Build C2 using the paper-style connection rule for distributed windings.

    - Rows: electrical order of coils.
    - Cols: phase order.
    - Values: +1 (counterclockwise), -1 (clockwise), 0 (not connected).
    """
    # q: number of coils mapped to each phase column in C2.
    phaseCoilCount = nSlot // nPhase
    c2Matrix = np.zeros((nSlot, nPhase), dtype=int)

    if windingType == "full_pitch_distributed":
        cwCount = phaseCoilCount - 2
        rowOffset = 0
    elif windingType == "short_pitch_distributed":
        cwCount = phaseCoilCount - 3
        rowOffset = 1
    else:
        raise ValueError(f"Unsupported distributed type: {windingType!r}")

    if cwCount <= 0:
        raise ValueError("Distributed C2 pattern requires nSlot/nPhase >= 4.")

    shiftValue = nSlot // nPhase
    ccwCount = phaseCoilCount - cwCount
    baseRows = np.concatenate(
        [
            np.arange(rowOffset, rowOffset + cwCount, dtype=int),
            np.arange(rowOffset + shiftValue + cwCount, rowOffset + shiftValue + phaseCoilCount, dtype=int),
        ]
    ) % nSlot
    baseSign = np.concatenate(
        [
            -np.ones(cwCount, dtype=int),
            np.ones(ccwCount, dtype=int),
        ]
    )

    # Phase placement order around the machine uses symmetric +/- shift from A:
    # [A, +1 shift, -1 shift, +2 shift, -2 shift, ...].
    # For nPhase=3, this yields [A, B, C] with B=+shift and C=-shift.
    stepOrder = [0]
    stepValue = 1
    while len(stepOrder) < nPhase:
        stepOrder.append(stepValue)
        if len(stepOrder) < nPhase:
            stepOrder.append(-stepValue)
        stepValue += 1

    for phaseIdx, stepMul in enumerate(stepOrder):
        rowIndex = (baseRows + stepMul * shiftValue) % nSlot
        c2Matrix[rowIndex, phaseIdx] = baseSign

    return c2Matrix


def generate_C2(windingType: str, nSlot: int, nPhase: int) -> np.ndarray:

    if nSlot <= 0 or nPhase <= 0:
        raise ValueError("nSlot and nPhase must be positive integers.")

    match windingType:
        case "fractional_slot_concentrated":
            if nSlot % (2 * nPhase) == 0:
                beltCount = nSlot // (2 * nPhase)
                phaseSequence = np.repeat(np.arange(nPhase), beltCount)
                phaseSequence = np.tile(phaseSequence, 2)
                phaseSequence = np.roll(phaseSequence, -1)

                signArray = np.zeros(nSlot, dtype=int)
                signArray[0] = 1
                halfCycle = nSlot // 2
                for idx in range(1, nSlot):
                    if idx % halfCycle == (halfCycle - 1):
                        signArray[idx] = signArray[idx - 1]
                    else:
                        signArray[idx] = -signArray[idx - 1]

                c2Matrix = np.zeros((nSlot, nPhase), dtype=int)
                c2Matrix[np.arange(nSlot), phaseSequence] = signArray
                return c2Matrix

            slotIndex = np.arange(nSlot)
            thetaCoil = 2.0 * np.pi * slotIndex / nSlot
            thetaPhase = (2.0 * np.pi / nPhase) * np.arange(nPhase)
            thetaDiff = thetaCoil[:, None] - thetaPhase[None, :]
            thetaDiff = (thetaDiff + np.pi) % (2.0 * np.pi) - np.pi
            projection = np.cos(thetaDiff)
            phaseIndex = np.argmax(np.abs(projection), axis=1)
            relativeTheta = thetaDiff[np.arange(nSlot), phaseIndex]
            signArray = np.where(np.cos(relativeTheta) >= 0.0, 1, -1)

            c2Matrix = np.zeros((nSlot, nPhase), dtype=int)
            c2Matrix[np.arange(nSlot), phaseIndex] = signArray
            return c2Matrix

        case "full_pitch_distributed":
            if nSlot % 2 != 0:
                raise ValueError("full_pitch_distributed requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for distributed windings.")
            return _generate_distributed_c2(
                nSlot=nSlot,
                nPhase=nPhase,
                windingType="full_pitch_distributed",
            )

        case "short_pitch_distributed":
            if nSlot % 2 != 0:
                raise ValueError("short_pitch_distributed requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for distributed windings.")
            return _generate_distributed_c2(
                nSlot=nSlot,
                nPhase=nPhase,
                windingType="short_pitch_distributed",
            )

        case "concentric":
            if nSlot % 2 != 0:
                raise ValueError("concentric requires an even nSlot.")
            if nSlot % nPhase != 0:
                raise ValueError("nSlot must be divisible by nPhase for concentric winding.")
            # Per paper Example 4, concentric winding uses the same C2 as short-pitch.
            return _generate_distributed_c2(
                nSlot=nSlot,
                nPhase=nPhase,
                windingType="short_pitch_distributed",
            )

        case "hairpin":
            raise NotImplementedError("C2 for 'hairpin' is not implemented yet.")

        case _:
            raise ValueError(f"Unknown windingType: {windingType!r}")
