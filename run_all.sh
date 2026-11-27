#!/usr/bin/env bash
# Full reproduction, after the aggregates exist under agg/ (see README.md, Step 2).
set -e
mkdir -p results figures
python run_law.py            > results/log_law.txt
python run_null.py           > results/log_null.txt
python run_facts.py          > results/log_facts.txt
python run_ladder.py 2020    > results/log_ladder2020.txt
python run_ladder.py 2019    > results/log_ladder2019.txt
python run_controls.py 2018  > results/log_controls_2018.txt
python run_controls.py 2019  > results/log_controls_2019.txt
python run_controls.py 2020  > results/log_controls_2020.txt
python run_controls.py 2021  > results/log_controls_2021.txt
python run_interleave.py     > results/log_interleave.txt
python run_sens.py           > results/log_sens.txt
python run_neg.py            > results/log_neg.txt
python run_boot.py           > results/log_boot.txt
python run_robust.py         > results/log_robust.txt
python run_volume.py         > results/log_volume.txt
python run_rev2.py A         > results/log_rev2_ABC.txt
python run_rev2.py E         > results/log_rev2_E.txt
python run_rev2.py G         > results/log_rev2_G.txt
python run_rev2.py H         > results/log_rev2_H.txt
python run_rev2.py I         > results/log_rev2_I.txt
CQR_YEARS=2018,2019,2020,2021 python run_rev2.py J > results/log_rev2_J.txt
python run_rev2.py J disc logmeff > results/log_rev2_J_noNstar.txt
python run_rev2.py J rec trend    > results/log_rev2_J_noRecency.txt
python run_diag.py           > results/log_diag.txt
python run_rev3.py K         > results/log_rev3_K.txt
python run_rev3.py M         > results/log_rev3_M.txt
python run_rev3.py Q         > results/log_rev3_Q.txt
python run_rev3.py R         > results/log_rev3_R.txt
python run_rev3.py S         > results/log_rev3_S.txt
python run_rev4.py T         > results/log_rev4_T.txt
python run_rev4.py U         > results/log_rev4_U.txt
python run_rev4.py V         > results/log_rev4_V.txt
python run_rev4.py W         > results/log_rev4_W.txt
python run_rev4.py X         > results/log_rev4_X.txt
python run_rev4.py Y         > results/log_rev4_Y.txt
python run_rev4.py Z         > results/log_rev4_Z.txt
python run_rev4.py A         > results/log_rev4_A.txt
python run_rev4.py F         > results/log_rev4_F.txt
python run_rev4.py L         > results/log_rev4_L.txt
python run_rev4.py G         > results/log_rev4_G.txt
python run_rev4.py P         > results/log_rev4_P.txt
python run_rev4.py I         > results/log_rev4_I.txt
python figs.py               > results/log_figs.txt
