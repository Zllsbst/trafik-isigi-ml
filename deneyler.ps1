# Bütün deneyleri sırayla koşturur. Proje kökünden çalıştır:
#     powershell -ExecutionPolicy Bypass -File .\deneyler.ps1
# Yarıda kesilirse aynı komutla yeniden başlat: eğitimler checkpoint'ten devam eder (--resume).
# Tahmini toplam süre ~3–3,5 saat (GA ~1,5–2 sa, Q-Learning+DQN ~1 sa, test ~25 dk).
# Bilgisayar uykuya geçmesin ve şarjda olsun. Log: results\logs\deneyler.log

$ErrorActionPreference = "Stop"
Set-Location $PSScriptRoot
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\logs | Out-Null
$log = "results\logs\deneyler.log"

function Invoke-Adim($ad, [string[]]$argumanlar) {
    $basla = Get-Date
    "[$($basla.ToString('HH:mm:ss'))] BAŞLADI: $ad" | Tee-Object -FilePath $log -Append
    & $py @argumanlar 2>&1 | Where-Object { $_ -notmatch "Retrying|^Step #" } | Tee-Object -FilePath $log -Append
    if ($LASTEXITCODE -ne 0) {
        "HATA: $ad (çıkış kodu $LASTEXITCODE). Log: $log" | Tee-Object -FilePath $log -Append
        exit 1
    }
    $dk = [math]::Round(((Get-Date) - $basla).TotalMinutes, 1)
    "[$((Get-Date).ToString('HH:mm:ss'))] BİTTİ: $ad ($dk dk)" | Tee-Object -FilePath $log -Append
}

Invoke-Adim "1/5 GA eğitimi" @("src\ga_train.py", "--resume")
Invoke-Adim "2/5 Q-Learning ve DQN eğitimi (6 model)" @("src\train_rl.py", "--algo", "all", "--reward", "all", "--resume")
Invoke-Adim "3/5 Test: bütün yöntemler x senaryolar x test tohumları" @("src\test_all.py")
Invoke-Adim "4/5 Tablolar" @("src\analysis\make_tables.py")
Invoke-Adim "5/5 Grafikler" @("src\analysis\make_figures.py")
"Bütün deneyler bitti. Sonuçlar: results\summary_all.csv, paper\tables, paper\figures" | Tee-Object -FilePath $log -Append
