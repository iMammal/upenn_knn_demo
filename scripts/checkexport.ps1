foreach ($case in @(
  "UPENN-GBM-00002_11",
  "UPENN-GBM-00006_11",
  "UPENN-GBM-00009_11",
  "UPENN-GBM-00013_11",
  "UPENN-GBM-00016_11"
)) {
  $subject = "$($case)__n64000_s0_k20_c16"
  $topo = "deepcytocave_exports\UPENN_GBM_C16_COMPARE\data\UPENN_GBM_C16_COMPARE\$($subject)_topology.csv"
  $lutRows = Import-Csv deepcytocave_exports\UPENN_GBM_C16_COMPARE\data\LookupTable_upenn_gbm_c16_compare.csv -Delimiter ';' |
    Where-Object { $_.case_id -eq $case }

  [PSCustomObject]@{
    case_id = $case
    topology_lines = (Get-Content $topo).Count
    topology_nodes = (Get-Content $topo).Count - 1
    lut_rows_for_case = $lutRows.Count
  }
}