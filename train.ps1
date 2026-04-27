param(
  [int]$BatchSize = 2,
  [int]$NumWorkers = 1,
  [int]$MaxEpochs = 500,
  [string]$LearningRate = "2e-4"
)

# 1) 切到脚本所在目录（不受当前终端位置影响）
$Root = $PSScriptRoot; 
if (-not $Root) { $Root = Split-Path -Parent $MyInvocation.MyCommand.Path }
Set-Location $Root

# 2) 激活 venv（PowerShell 用 Activate.ps1 更稳）
#& "$Root\.venv\Scripts\Activate.ps1"

# 3) 准备训练库
New-Item -ItemType Directory -Force -Path "$Root\dataset" | Out-Null
Copy-Item "$Root\db.sqlite3" "$Root\dataset\db_for_train.sqlite3" -Force

# 4) 进入脚本目录并开训
$PyDir = Join-Path $Root "api\deeplearning"
$DB    = Join-Path $Root "dataset\db_for_train.sqlite3"
Set-Location $PyDir

python .\CNNTrain.py `
  --db_path "$DB" `
  --batch_size $BatchSize `
  --num_workers $NumWorkers `
  --max_epochs $MaxEpochs `
  --learning_rate $LearningRate
