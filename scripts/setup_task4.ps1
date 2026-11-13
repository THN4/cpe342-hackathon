$ErrorActionPreference = 'Stop'
$repoRoot = Split-Path -Parent $PSScriptRoot
$venvRoot = Join-Path $repoRoot '.venv-task4'
$venvPython = Join-Path $venvRoot 'Scripts\python.exe'
$requirementsPath = Join-Path $repoRoot 'notebooks\task4\requirements.txt'

if (-not (Test-Path -LiteralPath $venvPython)) {
    python -m venv $venvRoot
    if ($LASTEXITCODE -ne 0) { throw 'Cannot create Task 4 environment.' }
}

& $venvPython -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu126
if ($LASTEXITCODE -ne 0) { throw 'PyTorch installation failed.' }
& $venvPython -m pip install -r $requirementsPath
if ($LASTEXITCODE -ne 0) { throw 'Notebook dependencies installation failed.' }
& $venvPython -c "import torch, torchvision; from torchvision.models import efficientnet_b0; print('torch:', torch.__version__, 'torchvision:', torchvision.__version__); print('CUDA:', torch.cuda.is_available()); device = 'cuda' if torch.cuda.is_available() else 'cpu'; model = efficientnet_b0(weights=None).to(device).eval(); x = torch.randn(1, 3, 128, 256, device=device); y = model(x); assert y.shape == (1, 1000); print('EfficientNet forward passed on', device)"
if ($LASTEXITCODE -ne 0) { throw 'PyTorch verification failed.' }
Write-Host "Select the notebook kernel: $venvPython"
Write-Host 'Then Restart Kernel and Run All.'
