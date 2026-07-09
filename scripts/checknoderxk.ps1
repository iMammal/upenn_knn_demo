$case = "UPENN-GBM-00002_11"
$case = "UPENN-GBM-00006_11"
$case = "UPENN-GBM-00009_11"
$case = "UPENN-GBM-00013_11"
$case = "UPENN-GBM-00016_11"

$k20 = "outputs\$($case)_n64000_s0_k20_cuda\$case\nodes.csv"
$k40 = "outputs\$($case)_n64000_s0_k40_cuda\$case\nodes.csv"
$k80 = "outputs\$($case)_n64000_s0_k80_cuda\$case\nodes.csv"

Get-FileHash $k20
Get-FileHash $k40
Get-FileHash $k80
