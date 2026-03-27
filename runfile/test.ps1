# PowerShell script to train SIT on three different asset pools
# Equivalent to test.sh for Windows

$PYTHON = "C:/Users/boxer/AppData/Local/Programs/Python/Python310/python.exe"

# Configuration 1: 30 assets
$dp = 30
$dm = 8
$nh = 8
$nl = 1
$hc = 64
$ff = 64
$model_name = "Signature"
$model_id = "dp${dp}"

Write-Host "Running with model_id: $model_id" -ForegroundColor Green

& $PYTHON run.py `
  --is_training 1 `
  --root_path ./asset_data/ `
  --data_path full_dataset.csv `
  --model_id $model_id `
  --model $model_name `
  --data FULL `
  --data_pool $dp `
  --window_size 60 `
  --horizon 20 `
  --d_model $dm `
  --n_heads $nh `
  --num_layers $nl `
  --hidden_c $hc `
  --ff_dim $ff `
  --sig_input_dim 2 `
  --cross_sig_dim 1 `
  --des 'Exp' `
  --itr 3

# Configuration 2: 40 assets
$dp = 40
$dm = 8
$nh = 4
$nl = 2
$hc = 8
$ff = 32
$model_name = "Signature"
$model_id = "dp${dp}"

Write-Host "Running with model_id: $model_id" -ForegroundColor Green

& $PYTHON run.py `
  --is_training 1 `
  --root_path ./asset_data/ `
  --data_path full_dataset.csv `
  --model_id $model_id `
  --model $model_name `
  --data FULL `
  --data_pool $dp `
  --window_size 60 `
  --horizon 20 `
  --d_model $dm `
  --n_heads $nh `
  --num_layers $nl `
  --hidden_c $hc `
  --ff_dim $ff `
  --sig_input_dim 2 `
  --cross_sig_dim 1 `
  --des 'Exp' `
  --itr 3

# Configuration 3: 50 assets
$dp = 50
$dm = 8
$nh = 8
$nl = 2
$hc = 64
$ff = 8
$model_name = "Signature"
$model_id = "dp${dp}"

Write-Host "Running with model_id: $model_id" -ForegroundColor Green

& $PYTHON run.py `
  --is_training 1 `
  --root_path ./asset_data/ `
  --data_path full_dataset.csv `
  --model_id $model_id `
  --model $model_name `
  --data FULL `
  --data_pool $dp `
  --window_size 60 `
  --horizon 20 `
  --d_model $dm `
  --n_heads $nh `
  --num_layers $nl `
  --hidden_c $hc `
  --ff_dim $ff `
  --sig_input_dim 2 `
  --cross_sig_dim 1 `
  --des 'Exp' `
  --itr 3

Write-Host "`nAll training runs completed!" -ForegroundColor Green
Write-Host "Results saved in ./results/ directory" -ForegroundColor Cyan
