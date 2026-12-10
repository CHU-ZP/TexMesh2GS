# Compile the CUDA DLLs on a Windows x64 runner with NVIDIA's redistributable toolkit.
$ErrorActionPreference = 'Stop'
$base = 'https://developer.download.nvidia.com/compute/cuda/redist'
$release = Invoke-RestMethod "$base/redistrib_12.9.1.json"
$toolkit = Join-Path $env:RUNNER_TEMP 'cuda-12.9'
New-Item -ItemType Directory -Path $toolkit -Force | Out-Null
foreach ($component in 'cuda_nvcc','cuda_cudart','cuda_cccl') {
    $archive = $release.$component.'windows-x86_64'
    $zip = Join-Path $env:RUNNER_TEMP "$component.zip"
    Invoke-WebRequest "$base/$($archive.relative_path)" -OutFile $zip
    if ((Get-FileHash $zip -Algorithm SHA256).Hash -ne $archive.sha256) {
        throw "Checksum mismatch for $component"
    }
    $extract = Join-Path $env:RUNNER_TEMP $component
    Expand-Archive $zip $extract
    $root = (Get-ChildItem -Directory $extract).FullName
    Copy-Item "$root/*" $toolkit -Recurse -Force
}
$env:PATH = "$toolkit/bin;$env:PATH"
$env:CUDA_PATH = $toolkit
$env:MESH2GS_CUDA_ARCH = 'sm_80'
& nvcc --version
if ($LASTEXITCODE -ne 0) { exit $LASTEXITCODE }
# Loading the code and binding every ctypes entry point requires no GPU.
python -c "from mesh2gaussian import texture_cuda as g, texture_pack_cuda as p, texture_query_cuda as q; g.library(); p.library(); q.library()"
exit $LASTEXITCODE
