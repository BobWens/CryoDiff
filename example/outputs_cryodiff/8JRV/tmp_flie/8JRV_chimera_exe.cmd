volume showPlane false
open /home/wenbocheng/cryodiff-main/example/inputs/8JRV.mrc
vop new 0.mrc size 275,275,275 gridSpacing 1. origin 0.0,0.0,0.0
vop resample #0 onGrid #1
volume #2 save /home/wenbocheng/cryodiff-main/example/outputs_cryodiff/8JRV/tmp_flie/8JRV_resample.mrc
close all