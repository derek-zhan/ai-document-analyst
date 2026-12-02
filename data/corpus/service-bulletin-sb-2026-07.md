# Service Bulletin SB-2026-07: CAL-200 Temperature Compensation Firmware Fix
Orbis Metrology Labs | Issued 2026-07-15 | Priority: High
*SYNTHETIC DEMO DOCUMENT - fictional company and data*

## Affected products
CAL-200 Pressure Calibrators with serial numbers **CAL200-20000 to CAL200-20999** running firmware **earlier than 3.2.1**.

## Problem
A fault in the temperature compensation algorithm can cause reading drift of up to **0.04% of full scale (0.08 bar)** when the ambient temperature changes by more than 5 °C within one hour. The instrument may show E-106, but in some cases the drift occurs without any error code.

Because 0.08 bar is larger than the instrument's ±0.05 bar accuracy, affected units may give readings outside specification without warning.

## Required action
1. Update the firmware to **3.2.1** using Orbis Calibration Manager (Tools > Firmware Update).
2. Until the update is installed, use affected units only where the ambient temperature is stable (within ±2 °C).
3. Review calibrations performed with affected units in environments where the temperature was not controlled.

## Note
This bulletin supersedes the E-106 guidance in CAL-200 manual Revision B.
