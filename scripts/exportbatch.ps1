$dataset = "UPENN_GBM_C16_COMPARE"
$lut = "upenn_gbm_c16_compare"
$out = "deepcytocave_exports\UPENN_GBM_C16_COMPARE"

$cases = @(
  "UPENN-GBM-00002_11",
  "UPENN-GBM-00006_11",
  "UPENN-GBM-00009_11",
  "UPENN-GBM-00013_11",
  "UPENN-GBM-00016_11"
)

foreach ($case in $cases) {
  $runDir = "outputs\$($case)_n64000_s0_k20_cuda\$case"
  $subjectId = "$($case)__n64000_s0_k20_c16"

  python exporters/deepcytocave/export_deepcytocave_case.py `
    --run-dir $runDir `
    --cluster-file modules_kmeans_c16_s0.csv `
    --edge-file edges_k20.csv `
    --edge-mode top_per_node `
    --top-edges 5 `
    --dataset-name $dataset `
    --subject-id $subjectId `
    --run-id n64000_s0_k20_c16 `
    --lut-name $lut `
    --out-dir $out `
    --label-mode global `
    --append-dataset
}