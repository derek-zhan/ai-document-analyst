# Calibration Report - Out of Tolerance
Report no.: OML-CR-2026-0520 | Orbis Metrology Labs, Calibration Laboratory

## Instrument
- Device: PRS-310 Pressure Sensor
- Serial number: PRS310-31077
- Asset ID: A-2001
- Location: Production Line 3, hydraulic press
- Previous calibration: 2025-06-03 (Pass)

## Calibration details
- Date of calibration: 2026-05-20
- Technician: M. Lindqvist
- Reference standard: CAL-250, serial CAL250-11003
- Procedure: SOP-014 Pressure Calibration
- Ambient conditions: 21.1 °C, 52 % RH
- Tolerance: ±0.35 bar (±0.1% of full scale)

## As-found results

| Applied (bar) | Reading (bar) | Error (bar) | Result |
|---------------|---------------|-------------|--------|
| 0.0           | 0.4           | +0.4        | Fail   |
| 87.5          | 90.4          | +2.9        | Fail   |
| 175.0         | 180.6         | +5.6        | Fail   |
| 262.5         | 270.9         | +8.4        | Fail   |
| 350.0         | 361.2         | +11.2       | Fail   |

The maximum as-found error is +11.2 bar, a measurement deviation of 3.2% of full scale.
=== PAGE ===
## Adjustment
Zero and span were adjusted using potentiometers Z and S (PRS-310 manual, section 4).

## As-left results

| Applied (bar) | Reading (bar) | Error (bar) | Result |
|---------------|---------------|-------------|--------|
| 0.0           | 0.00          | 0.00        | Pass   |
| 87.5          | 87.55         | +0.05       | Pass   |
| 175.0         | 175.08        | +0.08       | Pass   |
| 262.5         | 262.60        | +0.10       | Pass   |
| 350.0         | 350.12        | +0.12       | Pass   |

## Findings
The line controller event log shows a pressure peak of 610 bar on 2026-05-02. This exceeds the PRS-310 maximum overpressure of 525 bar and is the probable cause of the calibration shift. No snubber is installed on Line 3.

## Action items
1. Perform an impact assessment per SOP-022 for all measurements since the last passing calibration (2025-06-03).
2. Inspect the diaphragm for deformation before returning the sensor to service.
3. Install snubber SNB-310 on Line 3.
4. Reduce the calibration interval for this unit from 24 to 12 months.
5. The sensor must not be returned to service until QA signs off the impact assessment.

Overall result: FAIL as found, PASS as left. Status: restricted, pending QA.
