# Akşam koşusu: şartname bölüm 8 deney matrisi. Proje kökünden çalıştır:
#     Start-Process powershell -ArgumentList "-NoExit","-ExecutionPolicy","Bypass","-Command",".\deneyler.ps1 | Tee-Object -FilePath results\logs\kosu.log"
# Yarıda kesilirse aynı komutla yeniden başlat: her aşama --resume ile kaldığı yerden devam eder
# (RL her bölümde, GA her nesilde checkpoint alır; test, sonucu olan koşuları atlar).
# Bir aşama hata verirse loglanır ve sonraki aşamaya geçilir. Koşu hataları: results\logs\kosu_hatalari.log
#
# Aşamalar:
#   1/4 GA (tam mod: popülasyon 20, nesil 30, uygunluk tohumları 1–3). Seçenek A GA'yı değiştirmedi
#       (sınırları zaten 5–60 sn); checkpoint ilk koşudan kopyalandı, --resume tamamlandığını görüp geçer.
#   2/4 Q-Learning ve DQN eğitimi: 2 algoritma × 3 ödül × 5 eğitim tohumu = 30 model, 100 bölüm, en uzun yeşil 60 sn
#   3/4 Test: S0 normal/az/yoğun, S1, S2 (bütün yöntemler) + S3 k=1,2,3,4,6,8 ve kol karartması (sensörlü
#       yöntemler; sabit/Webster/GA S0'dan kopyalanır), test tohumları 101–110
#   4/4 Tablolar ve grafikler, ardından doğrulama testleri (10 test)
# Bilgisayar uykuya geçmesin ve şarjda olsun.

$ErrorActionPreference = "Continue"
Set-Location $PSScriptRoot
[Console]::OutputEncoding = [System.Text.Encoding]::UTF8
$OutputEncoding = [System.Text.Encoding]::UTF8
$env:PYTHONUNBUFFERED = "1"
$env:PYTHONIOENCODING = "utf-8"
$py = ".\.venv\Scripts\python.exe"
New-Item -ItemType Directory -Force results\logs | Out-Null

# Ekrana yalnızca iş başı / iş sonu / değerlendirme / nesil / hata satırları gelir.
# Bölüm bölüm ayrıntı: results\logs\<model>_train.log, GA: results\logs\ga_train.log
$goster = "İŞ BAŞLADI|İŞ BİTTİ|BİTTİ:|DEĞERLENDİRME|nesil +[0-9]+/|test bitti|koşu \(|RL eğitimi:|HATA|UYARI|Traceback|Error|checkpoint yüklendi|summary_all|ATLANDI|mod (tam|hızlı)|GA en iyisi|GEÇTİ\]|KALDI\]|test geçti"

function Invoke-Asama($no, $ad, [string[]]$argumanlar) {
    $basla = Get-Date
    Write-Output "[$($basla.ToString('HH:mm:ss'))] ===== AŞAMA $no BAŞLADI: $ad ====="
    & $py @argumanlar 2>&1 | ForEach-Object { "$_" } | Where-Object { $_ -match $goster }
    $kod = $LASTEXITCODE
    $dk = [math]::Round(((Get-Date) - $basla).TotalMinutes, 1)
    if ($kod -ne 0) {
        Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] ===== AŞAMA $no HATA VERDİ (çıkış kodu $kod, $dk dk): $ad. Sonraki aşamaya geçiliyor. ====="
    } else {
        Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] ===== AŞAMA $no BİTTİ ($dk dk): $ad ====="
    }
}

$t0 = Get-Date
Write-Output "[$($t0.ToString('HH:mm:ss'))] Koşu başladı. git commit: $(git rev-parse --short HEAD)"
Invoke-Asama "1/4" "GA eğitimi (20 birey x 30 nesil)" @("src\ga_train.py", "--resume")
Invoke-Asama "2/4" "Q-Learning ve DQN eğitimi (30 model x 100 bölüm)" @("src\train_rl.py", "--algo", "all", "--reward", "all", "--tohum", "all", "--resume")
Invoke-Asama "3/4" "Test (bütün yapılandırmalar x senaryolar x test tohumları 101-110)" @("src\test_all.py", "--resume")
Invoke-Asama "4/4a" "Tablolar" @("src\analysis\make_tables.py")
Invoke-Asama "4/4b" "Grafikler" @("src\analysis\make_figures.py")
Invoke-Asama "4/4c" "Doğrulama testleri (10)" @("src\validate.py")

$satir = 0
if (Test-Path results\summary_all.csv) { $satir = (Import-Csv results\summary_all.csv | Measure-Object).Count }
$sa = [math]::Round(((Get-Date) - $t0).TotalHours, 2)
Write-Output "[$((Get-Date).ToString('HH:mm:ss'))] results\summary_all.csv: $satir satır. Toplam süre: $sa saat."
Write-Output "TUM ISLER BITTI"
