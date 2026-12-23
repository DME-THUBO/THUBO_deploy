# Orange Pi로 THUBO 실행 파일을 보냅니다 (PC와 Orange Pi가 같은 핫스팟/공유기에 있어야 함).
#   powershell -ExecutionPolicy Bypass -File send_to_pi.ps1 -Ip 192.168.43.57
# 비밀번호는 scp가 물을 때 직접 입력합니다. Orange Pi의 ~/thubo 폴더에 놓입니다.
param([Parameter(Mandatory = $true)][string]$Ip, [string]$User = 'orangepi', [switch]$NoSend)
$ErrorActionPreference = 'Stop'
$here = Split-Path -Parent $MyInvocation.MyCommand.Path
$stage = Join-Path $env:TEMP ("thubo_pi_" + (Get-Date -Format 'yyyyMMdd_HHmmss'))
$dst = Join-Path $stage 'thubo'
New-Item -ItemType Directory -Force (Join-Path $dst 'HARDWARE') | Out-Null
Copy-Item -LiteralPath (Join-Path $here 'thubo_pi.py') -Destination $dst
foreach ($name in 'servo_bus.py', 'robot_core.py', 'bno085.py', 'bno085_uart.py', 'rl_policy.py', 'calibration.json') {
    Copy-Item -LiteralPath (Join-Path $here "HARDWARE\$name") -Destination (Join-Path $dst 'HARDWARE')
}
New-Item -ItemType Directory -Force (Join-Path $dst 'HZW') | Out-Null
foreach ($name in '__init__.py', 'controller.py', 'guard.py', 'parameters.py', 'clearance.py', 'robot.py', 'profile.py') {
    Copy-Item -LiteralPath (Join-Path $here "HZW\$name") -Destination (Join-Path $dst 'HZW')
}
New-Item -ItemType Directory -Force (Join-Path $dst 'POLICY') | Out-Null
Copy-Item -LiteralPath (Join-Path $here 'POLICY\hzw_i35_cem.npz') -Destination (Join-Path $dst 'POLICY')
# 동작표(.npz)만: thubo_pi.py --keys (Orange Pi 키보드 조작)에서 씁니다. PC의 logikTHubo로 조작할 때는 PC가 보내 줍니다.
foreach ($folder in 'MOTION_I35_FOOT88') {
    $src = Join-Path $here $folder
    Get-ChildItem -LiteralPath $src -Recurse -File -Filter '*.npz' | Where-Object { $_.Name -notlike '*simulated*' } | ForEach-Object {
        $rel = $_.FullName.Substring($src.Length + 1)
        $to = Join-Path (Join-Path $dst $folder) $rel
        New-Item -ItemType Directory -Force (Split-Path -Parent $to) | Out-Null
        Copy-Item -LiteralPath $_.FullName -Destination $to
    }
}
$n = (Get-ChildItem -LiteralPath $dst -Recurse -File | Measure-Object Length -Sum)
Write-Host ("보낼 파일 {0}개, {1:N1} MB  ({2})" -f $n.Count, ($n.Sum / 1MB), $dst)
if ($NoSend) { return }
scp -r $dst "${User}@${Ip}:~/"
if ($LASTEXITCODE -ne 0) { throw "전송 실패 (scp 종료 코드 $LASTEXITCODE). IP와 같은 네트워크인지 확인하세요." }
Write-Host "완료. Orange Pi에서:  cd ~/thubo; python3 thubo_pi.py"
