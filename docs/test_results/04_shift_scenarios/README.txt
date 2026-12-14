The 5 scripted "live shift" scenarios run interactively on the hosted app and do not
produce a downloadable result file -- they are a step-by-step walkthrough for a reviewer
to click through, not a benchmark.

See them live at:
  https://nexus-she-cnbkpjp2p2rhosqbgbtsh9.streamlit.app/  ->  Shift Simulation tab

Each one runs on its own isolated warehouse database (separate from the main app, and
separate from the 30-day replays in ../02_30_day_replays/), so stepping through one never
disturbs the live warehouse or any other evidence in this folder.

The 5 scenarios:
  1. Quiet Morning Shift              (10 steps) - one vacancy opens in Zone B
  2. Morning Rush (Back-to-Back Zone D) (10 steps) - two vacancies open in Zone D
  3. Multi-Zone Afternoon             (12 steps) - vacancies across Zones C, B, D
  4. December Peak Surge              (10 steps) - four vacancies across Zones D and C
  5. Zone A Pressure Test             (8 steps)  - vacancies including Zone A

Full explanation of each: see Section 5 of ShellSwap_Tests_and_Replays_Guide.docx
(in the parent docs/ folder).
