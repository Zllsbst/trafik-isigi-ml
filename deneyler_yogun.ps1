# Ek deney (opsiyonel, gece): GA ve DQN'i YOĞUN talepte (ölçek 1,00) eğit, yoğun talepte test et.
#     Start-Process powershell -ArgumentList "-NoExit","-ExecutionPolicy","Bypass","-Command",".\deneyler_yogun.ps1 | Tee-Object -FilePath results\logs\kosu_yogun.log -Append"
# Yarıda kesilirse aynı komutla yeniden başlat (--resume). Normal talep modellerine dokunulmaz (çıktılar "_yogun").
# Önceden hesaplandı: results\models\webster_yogun.json (Y = 0,82 < 1, formül uygulanabilir, çevrim 40,9 sn),
#                    results\kalibrasyon\dqn_odul_olcegi_yogun.json (kural tabanlı, eğitim tohumları 1–3, yoğun talep).
# Aşamalar: 1/3 GA (20 x 30, uygunluk tohumları 1–3, yoğun)  2/3 DQN 3 ödül x tohum 1–3, 100 bölüm, yoğun
#           3/3 test: yoğunda eğitilmiş GA/Webster/DQN, S0_yogun, test tohumları 101–110; tablolar ve grafikler
$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$env:EGITIM_TALEBI = "yogun"
$py = ".\.venv\Scripts\python.exe"
$goster = "İŞ BAŞLADI|İŞ BİTTİ|BİTTİ:|DEĞERLENDİRME bölüm +[0-9]*0:|nesil +[0-9]+/|test bitti|koşu \(|RL eğitimi:|HATA|UYARI|Traceback|Error|checkpoint yüklendi|summary_all|ATLANDI|mod (tam|hızlı)|GA en iyisi"

function Invoke-Asama($no, $ad, [string[]]$argumanlar) {
    $basla = Get-Date
    Write-Output "[$($basla.ToString('HH:mm:ss'))] ===== AŞAMA $no BAŞLADI: $ad ====="
    & $py @argumanlar 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match $goster }
    $kod = $LASTEXITCODE
    $dk = [math]::Round(((Get-Date) - $basla).TotalMinutes, 1)
    if ($kod -ne 0) { Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] ===== AŞAMA $no HATA VERDİ (çıkış kodu $kod, $dk dk): $ad =====" }
    else { Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] ===== AŞAMA $no BİTTİ ($dk dk): $ad =====" }
}

$t0 = Get-Date
Write-Output "[$($t0.ToString('HH:mm:ss'))] Yoğun talep ek koşusu başladı. git commit: $(git rev-parse --short HEAD)"
Invoke-Asama "1/3" "GA eğitimi, yoğun talep" @("src\ga_train.py", "--resume")
Invoke-Asama "2/3" "DQN eğitimi, yoğun talep (9 model x 100 bölüm)" @("src\train_rl.py", "--algo", "dqn", "--reward", "all", "--tohum", "1,2,3", "--resume")
Invoke-Asama "3/3a" "Test, yoğunda eğitilmişler, S0_yogun" @("src\test_all.py", "--yogun-egitimli", "--resume")
$env:EGITIM_TALEBI = "normal"
Invoke-Asama "3/3b" "Tablolar" @("src\analysis\make_tables.py")
Invoke-Asama "3/3c" "Grafikler" @("src\analysis\make_figures.py")
$sa = [math]::Round(((Get-Date) - $t0).TotalHours, 2)
Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] Toplam süre: $sa saat."
Write-Output "TUM ISLER BITTI"
