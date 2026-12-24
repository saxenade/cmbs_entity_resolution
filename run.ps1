param([switch]$SkipLlm,[switch]$Redownload)
$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$pythonExe = ".\.venv\Scripts\python.exe"
if (!(Test-Path $pythonExe)) {
    py -3.12 -m venv .venv
    if ($LASTEXITCODE -ne 0) { throw "Python 3.12 is required; install it and retry." }
}
& $pythonExe -m pip install -r requirements.txt
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }
if ($Redownload -or !(Test-Path data\filings_manifest.csv)) {
    if (!$env:SEC_USER_AGENT) { throw "Set SEC_USER_AGENT to your project name and contact email before downloading from EDGAR." }
    & $pythonExe download_data.py
    if ($LASTEXITCODE -ne 0) { throw "SEC download failed." }
}
& $pythonExe parse_data.py
if ($LASTEXITCODE -ne 0) { throw "XML parsing failed." }
& $pythonExe build_labels.py
if ($LASTEXITCODE -ne 0) { throw "Benchmark label construction failed." }
& $pythonExe download_model.py
if ($LASTEXITCODE -ne 0) { throw "Embedding model download failed." }
if ($SkipLlm) {
    & $pythonExe benchmark.py --skip-llm
} else {
    & $pythonExe -m pip install --only-binary=llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu -r requirements-llm.txt
    if ($LASTEXITCODE -ne 0) { throw "Local LLM installation failed. Try -SkipLlm or use a compatible CPU wheel." }
    & $pythonExe download_llm.py
    if ($LASTEXITCODE -ne 0) { throw "LLM model download failed." }
    & $pythonExe benchmark.py
}
if ($LASTEXITCODE -ne 0) { throw "Benchmark failed." }
if (!$SkipLlm) {
    & $pythonExe ablation_no_embeddings.py
    if ($LASTEXITCODE -ne 0) { throw "Ablation failed." }
    & $pythonExe check_llm_reasons.py
    if ($LASTEXITCODE -ne 0) { throw "LLM reason check failed." }
}
& $pythonExe -m unittest discover -s tests -v
if ($LASTEXITCODE -ne 0) { throw "Unit tests failed." }
