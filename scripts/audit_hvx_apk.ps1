param(
    [Parameter(Mandatory = $true)][string]$ApkPath,
    [Parameter(Mandatory = $true)][string]$TestApkPath,
    [Parameter(Mandatory = $true)][string]$HexagonSdkRoot,
    [Parameter(Mandatory = $true)][string]$QairtSdkRoot,
    [Parameter(Mandatory = $true)][string]$ExpectedBuildId,
    [string]$ExpectedQaicSha256 = "8ff2f9bf7c706a9826e951ca59225cb24931c3fa6ea2ec55c1e776f951407f6d",
    [string]$ReportPath = "build/reports/hvx-apk-audit.txt"
)

# Offline HVX-enabled QNN debug APK audit.  Verifies the packaged HVX DSP skel
# asset and metadata (pinned QAIC hash, skel hash), the skel ELF identity, the
# native library HVX stub link and libcdsprpc dependency, the debug-only
# loss-1c headless route, the QNN assets, and the androidTest APK class.
$ErrorActionPreference = "Stop"
. (Join-Path $PSScriptRoot "qairt_version.ps1")
Assert-PhoneLmQairtPinnedArguments -SdkRoot $QairtSdkRoot `
    -ExpectedBuildId $ExpectedBuildId
Add-Type -AssemblyName System.IO.Compression
Add-Type -AssemblyName System.IO.Compression.FileSystem

function Get-Sha256([byte[]]$Bytes) {
    $sha = [Security.Cryptography.SHA256]::Create()
    try { return ([BitConverter]::ToString($sha.ComputeHash($Bytes))).Replace("-", "").ToLowerInvariant() }
    finally { $sha.Dispose() }
}
function Get-EntryBytes($Entry) {
    $input = $Entry.Open()
    $memory = [IO.MemoryStream]::new()
    try { $input.CopyTo($memory); return ,$memory.ToArray() }
    finally { $memory.Dispose(); $input.Dispose() }
}
function Get-ElfNeeded([byte[]]$Bytes) {
    $is64 = $Bytes[4] -eq 2
    $ePhoff = if ($is64) { [BitConverter]::ToUInt64($Bytes, 32) } else { [BitConverter]::ToUInt32($Bytes, 28) }
    $ePhentsize = if ($is64) { [BitConverter]::ToUInt16($Bytes, 54) } else { [BitConverter]::ToUInt16($Bytes, 42) }
    $ePhnum = if ($is64) { [BitConverter]::ToUInt16($Bytes, 56) } else { [BitConverter]::ToUInt16($Bytes, 44) }
    $loads = @(); $dyn = $null
    for ($i = 0; $i -lt $ePhnum; $i++) {
        $o = [int]$ePhoff + $i * $ePhentsize
        $pType = [BitConverter]::ToUInt32($Bytes, $o)
        if ($is64) {
            $pOffset = [BitConverter]::ToUInt64($Bytes, $o + 8); $pVaddr = [BitConverter]::ToUInt64($Bytes, $o + 16)
            $pFilesz = [BitConverter]::ToUInt64($Bytes, $o + 32)
        } else {
            $pOffset = [BitConverter]::ToUInt32($Bytes, $o + 4); $pVaddr = [BitConverter]::ToUInt32($Bytes, $o + 8)
            $pFilesz = [BitConverter]::ToUInt32($Bytes, $o + 16)
        }
        if ($pType -eq 1) { $loads += @{ Offset = $pOffset; Vaddr = $pVaddr; Filesz = $pFilesz } }
        if ($pType -eq 2) { $dyn = @{ Offset = $pOffset; Size = $pFilesz } }
    }
    if ($null -eq $dyn) { return @() }
    $entries = @()
    for ($k = 0; $k -lt $dyn.Size; $k += 16) {
        $tag = [BitConverter]::ToInt64($Bytes, [int]$dyn.Offset + $k)
        $val = if ($is64) { [BitConverter]::ToUInt64($Bytes, [int]$dyn.Offset + $k + 8) } else { [BitConverter]::ToUInt32($Bytes, [int]$dyn.Offset + $k + 4) }
        if ($tag -eq 0) { break }
        $entries += @{ Tag = $tag; Val = $val }
    }
    $strtab = -1; $strsz = 0
    foreach ($e in $entries) {
        if ($e.Tag -eq 5) {
            foreach ($l in $loads) {
                if ($e.Val -ge $l.Vaddr -and $e.Val -lt ($l.Vaddr + $l.Filesz)) { $strtab = [int]($l.Offset + ($e.Val - $l.Vaddr)) }
            }
        }
        if ($e.Tag -eq 10) { $strsz = $e.Val }
    }
    $out = @()
    if ($strtab -ge 0) {
        foreach ($e in $entries) {
            if ($e.Tag -eq 1) {
                $s = $strtab + [int]$e.Val; $end = $s
                while ($Bytes[$end] -ne 0) { $end++ }
                $out += [Text.Encoding]::ASCII.GetString($Bytes, $s, $end - $s)
            }
        }
    }
    return $out
}

$apk = (Resolve-Path -LiteralPath $ApkPath).Path
$testApk = (Resolve-Path -LiteralPath $TestApkPath).Path
$sdk = (Resolve-Path -LiteralPath $QairtSdkRoot).Path
$failures = [Collections.Generic.List[string]]::new()
$report = [Collections.Generic.List[string]]::new()
$report.Add("audit=PHONELM_HVX_QNN_APK")
$report.Add("qairt_build_id=$ExpectedBuildId")
$report.Add("apk_sha256=$((Get-FileHash -LiteralPath $apk -Algorithm SHA256).Hash.ToLowerInvariant())")
$report.Add("test_apk_sha256=$((Get-FileHash -LiteralPath $testApk -Algorithm SHA256).Hash.ToLowerInvariant())")

$zip = [IO.Compression.ZipFile]::OpenRead($apk)
try {
    $entries = @{}; foreach ($entry in $zip.Entries) { $entries[$entry.FullName] = $entry }
    foreach ($required in @('assets/hvx/libhexatrain_hvx_probe_skel.so', 'assets/hvx/hvx.properties',
                            'assets/qnn/libQnnHtpV81Skel.so', 'assets/qnn/qairt.properties',
                            'lib/arm64-v8a/libphonelm_native.so',
                            'lib/arm64-v8a/libQnnHtpV81Stub.so', 'lib/arm64-v8a/libQnnHtp.so')) {
        if (-not $entries.ContainsKey($required)) { $failures.Add("missing=$required") }
    }
    if ($entries.ContainsKey('assets/hvx/hvx.properties')) {
        $props = @{}
        foreach ($line in ([Text.Encoding]::UTF8.GetString((Get-EntryBytes $entries['assets/hvx/hvx.properties'])) -split "`n")) {
            $idx = $line.IndexOf('='); if ($idx -gt 0) { $props[$line.Substring(0, $idx)] = $line.Substring($idx + 1).Trim() }
        }
        $report.Add("hvx_architecture=$($props['architecture']) workers=$($props['workers']) algorithm=$($props['algorithm'])")
        $report.Add("hvx_qaic_layout=$($props['qaicLayout']) hvx_qaic_sha256=$($props['qaicSha256']) hvx_clang_sha256=$($props['clangSha256'])")
        if ($props['architecture'] -ne 'v81' -or $props['workers'] -ne '8' -or
            $props['algorithm'] -ne 'keller_original_64560829_fp32') { $failures.Add("hvx_identity_mismatch") }
        if ($props['qaicLayout'] -ne 'bin') { $failures.Add("hvx_qaic_layout=$($props['qaicLayout'])") }
        if ($props['qaicSha256'] -ne $ExpectedQaicSha256) { $failures.Add("hvx_qaic_sha256_mismatch=$($props['qaicSha256'])") }
        $skelBytes = Get-EntryBytes $entries['assets/hvx/libhexatrain_hvx_probe_skel.so']
        $skelHash = Get-Sha256 $skelBytes
        $report.Add("hvx_skel_sha256=$skelHash")
        if ($skelHash -ne $props['skelSha256']) { $failures.Add("hvx_skel_sha256_mismatch") }
        $magic = [Text.Encoding]::ASCII.GetString($skelBytes, 0, 4)
        $eType = [BitConverter]::ToUInt16($skelBytes, 16)
        $eMachine = [BitConverter]::ToUInt16($skelBytes, 18)
        $report.Add("hvx_skel_elf magic=$($magic -replace '[^ -~]','?') class=$($skelBytes[4]) e_type=$eType e_machine=0x$($eMachine.ToString('x2'))")
        if ($magic -ne [string][char]0x7f + 'ELF' -or $skelBytes[4] -ne 1 -or $eType -ne 3 -or $eMachine -ne 0xa4) {
            $failures.Add("hvx_skel_elf_identity")
        }
        $skelNeeded = @(Get-ElfNeeded $skelBytes)
        $report.Add("hvx_skel_needed=$($skelNeeded -join ',')")
        if ($skelNeeded.Count -ne 0) { $failures.Add("hvx_skel_unexpected_needed") }
    }
    if ($entries.ContainsKey('lib/arm64-v8a/libphonelm_native.so')) {
        $native = Get-EntryBytes $entries['lib/arm64-v8a/libphonelm_native.so']
        $needed = @(Get-ElfNeeded $native)
        $report.Add("native_needed=$($needed -join ',')")
        if (-not ($needed -contains 'libcdsprpc.so')) { $failures.Add("native_missing_libcdsprpc") }
        $text = [Text.Encoding]::Latin1.GetString($native)
        $hasStub = $text.Contains('hexatrain_hvx_probe_open') -and $text.Contains('hexatrain_hvx_probe_run')
        $hasLoss1cJni = $text.Contains('nativeRunLoss1cHeadlessCapture')
        $debugOnlyGuard = $text.Contains('LOSS1C_HEADLESS_DEBUG_ONLY')
        $hasQnnStub = $text.Contains('QnnInterface_getProviders')
        $report.Add("native_hvx_stub_link=$hasStub native_loss1c_jni=$hasLoss1cJni native_qnn_stub_link=$hasQnnStub native_debug_only_guard_present=$debugOnlyGuard")
        if (-not $hasStub) { $failures.Add("native_hvx_stub_link_missing") }
        if (-not $hasLoss1cJni) { $failures.Add("native_loss1c_jni_missing") }
        if ($debugOnlyGuard) { $failures.Add("native_loss1c_guard_present_in_debug_build") }
        if (-not $hasQnnStub) { $failures.Add("native_qnn_stub_link_missing") }
        foreach ($hostPath in @($sdk, $sdk.Replace('\', '/'), (Resolve-Path -LiteralPath $HexagonSdkRoot).Path)) {
            if ($text.Contains($hostPath)) { $failures.Add("host_sdk_path_found=$hostPath") }
        }
    }
} finally { $zip.Dispose() }

$testZip = [IO.Compression.ZipFile]::OpenRead($testApk)
try {
    $found = $false
    foreach ($entry in $testZip.Entries) {
        if ($entry.FullName.EndsWith('.dex')) {
            $bytes = Get-EntryBytes $entry
            if ([Text.Encoding]::Latin1.GetString($bytes).Contains('Loss1cHeadlessCaptureTest')) { $found = $true }
        }
    }
    $report.Add("test_apk_contains_loss1c_test=$found")
    if (-not $found) { $failures.Add("test_apk_missing_loss1c_test") }
} finally { $testZip.Dispose() }

$report.Add("status=$(if ($failures.Count -eq 0) { 'SUCCESS' } else { 'FAILED' })")
foreach ($failure in $failures) { $report.Add("error=$failure") }
$destination = if ([IO.Path]::IsPathFullyQualified($ReportPath)) {
    [IO.Path]::GetFullPath($ReportPath)
} else {
    [IO.Path]::GetFullPath((Join-Path (Get-Location) $ReportPath))
}
[IO.Directory]::CreateDirectory([IO.Path]::GetDirectoryName($destination)) | Out-Null
$report | Set-Content -LiteralPath $destination -Encoding utf8
$report
if ($failures.Count -ne 0) { throw "HVX APK audit failed; see $destination" }
